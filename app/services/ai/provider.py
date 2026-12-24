"""One interface for every model provider.

Everything else calls `InsightsProvider.complete`, so switching provider is a
config change (`AI_PROVIDER`). All calls go out over HTTP: no local models
(the server is an e2-micro).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Optional, Protocol

import httpx

from app.core.settings import settings

WORKERS_AI = "workers_ai"
ANTHROPIC = "anthropic"
SELF_HOSTED = "self_hosted"
CLAUDE_CLI = "claude_cli"   # the owner's Claude subscription via `claude -p`: local testing only

# Neurons per million tokens for @cf/meta/llama-3.1-8b-instruct, from the
# Workers AI pricing table. Workers AI reports tokens, not neurons, so usage
# is converted here. Update together with AI_WORKERS_MODEL.
NEURONS_PER_M_INPUT = 25_608
NEURONS_PER_M_OUTPUT = 75_147


@dataclass(frozen=True)
class Usage:
    provider: str
    units: float  # neurons (Workers AI) or tokens (paid providers)
    usd: float = 0.0


class ProviderError(RuntimeError):
    """The model call failed or returned something that isn't the JSON asked for."""


class InvalidOutput(ProviderError):
    """The model answered, but not with the JSON asked for. `usage`: what the
    answer cost all the same, if known."""

    usage: Optional[Usage] = None


class ProviderDisabled(ProviderError):
    """The provider can't be used with the current config."""


class RateLimited(ProviderError):
    """The model refused because of too many requests. `daily`: the day's
    allowance is used up. `retry_after`: seconds it asked us to wait, if said."""

    def __init__(self, message: str, daily: bool = False, retry_after: Optional[float] = None):
        super().__init__(message)
        self.daily, self.retry_after = daily, retry_after


_RETRY_IN = re.compile(r'"retryDelay":\s*"([\d.]+)s"|retry in ([\d.]+)s', re.I)


def rate_limited(resp: httpx.Response) -> RateLimited:
    """Reads Gemini's refusal (quotaId "...PerDay..." / "...PerMinute...",
    retryDelay "12s") and the standard Retry-After header. Without details it
    counts as a short overload."""
    m = _RETRY_IN.search(resp.text)
    wait = (m.group(1) or m.group(2)) if m else resp.headers.get("retry-after")
    try:
        seconds = float(wait) if wait else None
    except ValueError:   # Retry-After may be a date
        seconds = None
    return RateLimited(f"chat model HTTP {resp.status_code}: {resp.text[:200]}",
                       daily="PerDay" in resp.text, retry_after=seconds)


class InsightsProvider(Protocol):
    name: str
    model: str

    async def complete(
        self, system: str, user: str, schema: dict, max_tokens: int
    ) -> tuple[dict, Usage]: ...


def _parse_json(value: Any) -> dict:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        text = value.strip()
        # Small models sometimes wrap JSON in a code fence.
        if text.startswith("```"):
            text = text.strip("`")
            text = text[text.find("\n") + 1 :] if "\n" in text else text
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as e:
            raise InvalidOutput(f"model returned invalid JSON: {e}") from e
        if isinstance(parsed, dict):
            return parsed
    raise InvalidOutput(f"model returned {type(value).__name__}, expected a JSON object")


def workers_ai_neurons(prompt_tokens: int, completion_tokens: int) -> float:
    return (
        prompt_tokens * NEURONS_PER_M_INPUT + completion_tokens * NEURONS_PER_M_OUTPUT
    ) / 1_000_000


class WorkersAIProvider:
    """Cloudflare Workers AI over the account REST API (same token as D1)."""

    name = WORKERS_AI

    def __init__(self, http: Optional[httpx.AsyncClient] = None, model: Optional[str] = None):
        self.model = model or settings.AI_WORKERS_MODEL
        self._http = http or httpx.AsyncClient(timeout=60)

    def _url(self) -> str:
        return (
            f"https://api.cloudflare.com/client/v4/accounts/{settings.CF_ACCOUNT_ID}"
            f"/ai/run/{self.model}"
        )

    async def complete(self, system: str, user: str, schema: dict, max_tokens: int):
        payload = {
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "max_tokens": max_tokens,
            "response_format": {"type": "json_schema", "json_schema": schema},
        }
        try:
            resp = await self._http.post(
                self._url(),
                headers={"Authorization": f"Bearer {settings.CF_API_TOKEN}"},
                json=payload,
            )
        except httpx.HTTPError as e:
            raise ProviderError(f"Workers AI request failed: {type(e).__name__}") from e
        if resp.status_code != 200:
            raise ProviderError(f"Workers AI HTTP {resp.status_code}")
        data = resp.json()
        if not data.get("success", True):
            raise ProviderError(f"Workers AI error: {data.get('errors')}")
        result = data.get("result") or {}
        tokens = result.get("usage") or {}
        neurons = float(tokens.get("neurons") or 0) or workers_ai_neurons(
            int(tokens.get("prompt_tokens", 0)), int(tokens.get("completion_tokens", 0))
        )
        # usd stays 0: the daily neuron cap keeps us inside the free allowance.
        usage = Usage(WORKERS_AI, neurons)
        try:
            return _parse_json(result.get("response")), usage
        except InvalidOutput as e:
            e.usage = usage
            raise


class AnthropicProvider:
    """Claude Haiku 5.5 via the official SDK. Enabled only in step 6."""

    name = ANTHROPIC
    model = "claude-haiku-5-5"

    async def complete(self, system: str, user: str, schema: dict, max_tokens: int):
        raise ProviderDisabled("Anthropic provider is not enabled yet (plan step 6)")


def get_provider() -> InsightsProvider:
    if settings.AI_PROVIDER == ANTHROPIC:
        return AnthropicProvider()
    return WorkersAIProvider()


# ── Chat (Ask the book) ───────────────────────────────────────────────────────

class ChatProvider(Protocol):
    name: str
    model: str

    async def chat(
        self, system: str, messages: list[dict], max_tokens: int
    ) -> tuple[str, Usage]: ...


_THINK = re.compile(r"<think>.*?</think>", re.S)


class OpenAICompatChat:
    """A self-hosted model behind an OpenAI-compatible /chat/completions
    (Ollama, llama.cpp server, vLLM, MLX). No per-call cost: usage is tokens."""

    name = SELF_HOSTED

    def __init__(self, base_url: str, model: str, http: Optional[httpx.AsyncClient] = None,
                 api_key: str = "", no_think: bool = False,
                 reasoning_effort: Optional[str] = None):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._http = http
        # Hosted OpenAI-compatible APIs (Workers AI /ai/v1) need a key.
        self._headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        # Workers AI bills in neurons and counts against the AI budget.
        self.name = WORKERS_AI if "api.cloudflare.com" in self.base_url else SELF_HOSTED
        # Hybrid Qwen3 models (Workers AI's 30B) think unless told not to:
        # thinking spends the token budget and adds seconds.
        self.no_think = no_think
        self.reasoning_effort = reasoning_effort

    async def chat(self, system: str, messages: list[dict], max_tokens: int):
        # Use a non-reasoning (instruct) model: a reasoning model spends the
        # token budget thinking and returns an empty or cut-off answer.
        msgs = [{"role": "system", "content": system}, *messages]
        payload = {"model": self.model, "messages": msgs, "max_tokens": max_tokens,
                   "temperature": 0.1, "stream": False}
        if self.no_think:   # "/no_think" in the prompt did not stop qwen3.8 reasoning
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        if self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort
        http = self._http or httpx.AsyncClient(timeout=120)
        try:
            resp = await http.post(f"{self.base_url}/chat/completions", json=payload,
                                   headers=self._headers)
        except httpx.HTTPError as e:
            raise ProviderError(f"chat model unreachable: {type(e).__name__}") from e
        finally:
            if self._http is None:
                await http.aclose()
        if resp.status_code in (429, 503):
            raise rate_limited(resp)
        if resp.status_code != 200:
            raise ProviderError(f"chat model HTTP {resp.status_code}: {resp.text[:200]}")
        data = resp.json()
        choice = (data.get("choices") or [{}])[0]
        text = _THINK.sub("", choice.get("message", {}).get("content") or "").strip()
        if not text:
            raise InvalidOutput("chat model returned an empty answer"
                                + (" (is it a reasoning model?)" if choice.get("finish_reason") == "length" else ""))
        if choice.get("finish_reason") == "length":
            # Cut off mid-sentence: end at the last full sentence.
            cut = max(text.rfind(". "), text.rfind("! "), text.rfind("? "))
            text = text[:cut + 1] if cut > 0 else text + "…"
        tokens = data.get("usage") or {}
        if self.name == WORKERS_AI:   # Cloudflare reports the neurons it charges
            return text, Usage(WORKERS_AI, float(tokens.get("neurons") or 0)
                               or workers_ai_neurons(int(tokens.get("prompt_tokens", 0)),
                                                     int(tokens.get("completion_tokens", 0))))
        units = float(tokens.get("prompt_tokens", 0)) + float(tokens.get("completion_tokens", 0))
        return text, Usage(SELF_HOSTED, units)


# Claude Haiku 5.5 list prices, prompts up to 100K tokens (ours are ~4K).
HAIKU_USD_PER_M_IN = 0.10
HAIKU_USD_PER_M_OUT = 0.50


class AnthropicChat:
    """Ask answers from Claude via the official Anthropic SDK. Answers are 1-4
    sentences grounded in the prompt, so thinking is off and effort low: the
    cost per question stays one prompt + a short reply. Haiku 5.5 counts ~0.8
    tokens per character: measured 2026-12-15, a lean prompt is ~9-13K input
    tokens plus ~700 output tokens (~$0.0016 a question)."""

    name = ANTHROPIC

    def __init__(self, model: str = "claude-haiku-5-5", effort: str = "low", client=None):
        self.model = model
        self.effort = effort
        self._client = client

    async def chat(self, system: str, messages: list[dict], max_tokens: int):
        import anthropic
        # The key from settings (.env); otherwise the SDK's own lookup
        # (ANTHROPIC_API_KEY in the environment or an `ant auth login` profile).
        client = self._client or (anthropic.AsyncAnthropic(api_key=settings.ANTHROPIC_API_KEY)
                                  if settings.ANTHROPIC_API_KEY else anthropic.AsyncAnthropic())
        try:
            resp = await client.messages.create(
                model=self.model, max_tokens=max_tokens, system=system, messages=messages,
                thinking={"type": "disabled"}, output_config={"effort": self.effort},
            )
        except anthropic.APIConnectionError as e:
            raise ProviderError(f"Claude unreachable: {type(e).__name__}") from e
        except anthropic.APIStatusError as e:
            if e.status_code in (429, 529):   # too many requests; overloaded
                raise rate_limited(e.response) from e
            raise ProviderError(f"Claude HTTP {e.status_code}: {e.message[:200]}") from e
        if resp.stop_reason == "refusal":
            raise ProviderError("Claude declined the request")
        text = "".join(b.text for b in resp.content if b.type == "text").strip()
        if not text:
            raise InvalidOutput("Claude returned an empty answer")
        if resp.stop_reason == "max_tokens":   # cut off: end at the last full sentence
            cut = max(text.rfind(". "), text.rfind("! "), text.rfind("? "))
            text = text[:cut + 1] if cut > 0 else text + "…"
        i, o = resp.usage.input_tokens, resp.usage.output_tokens
        usd = i * HAIKU_USD_PER_M_IN / 1e6 + o * HAIKU_USD_PER_M_OUT / 1e6
        return text, Usage(ANTHROPIC, float(i + o), usd)


class ClaudeCLIChat:
    """Ask answers from Claude through the `claude` CLI on this Mac, billed to the
    owner's Claude subscription, not the API. For the owner's local testing only:
    production uses AnthropicChat. No tools, no saved session, thinking off; the
    API key is removed from the CLI's environment so it can't bill the API."""

    name = CLAUDE_CLI

    def __init__(self, model: str = "haiku", timeout: float = 180):
        self.model = model
        self.timeout = timeout

    @staticmethod
    def prompt(messages: list[dict]) -> str:
        """The CLI takes one prompt: earlier turns become a transcript before the last message."""
        *earlier, last = messages
        if not earlier:
            return last["content"]
        talk = "\n\n".join(f"{'Reader' if m['role'] == 'user' else 'You'}: {m['content']}"
                            for m in earlier)
        return f"Earlier in this conversation:\n\n{talk}\n\n---\n\n{last['content']}"

    async def chat(self, system: str, messages: list[dict], max_tokens: int):
        import asyncio
        import os
        import tempfile
        env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
        env["CLAUDE_CODE_DISABLE_THINKING"] = "1"
        cmd = ["claude", "-p", "--model", self.model, "--system-prompt", system, "--tools", "",
               "--strict-mcp-config", "--no-session-persistence", "--setting-sources", "",
               "--output-format", "json"]
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd, cwd=tempfile.gettempdir(), env=env, stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        except FileNotFoundError as e:
            raise ProviderError("claude CLI is not installed") from e
        try:
            out, err = await asyncio.wait_for(
                proc.communicate(self.prompt(messages).encode()), timeout=self.timeout)
        except asyncio.TimeoutError as e:
            proc.kill()
            raise ProviderError("claude CLI timed out") from e
        try:
            data = json.loads(out)
        except ValueError as e:
            raise ProviderError(f"claude CLI: {(err.decode() or out.decode())[:200]}") from e
        if data.get("is_error"):
            raise ProviderError(f"claude CLI: {str(data.get('result'))[:200]}")
        text = str(data.get("result") or "").strip()
        if not text:
            raise InvalidOutput("claude CLI returned an empty answer")
        tokens = sum(int(m.get(k, 0)) for m in (data.get("modelUsage") or {}).values()
                     for k in ("inputTokens", "cacheReadInputTokens",
                               "cacheCreationInputTokens", "outputTokens"))
        return text, Usage(CLAUDE_CLI, float(tokens))


def get_chat_provider() -> Optional[ChatProvider]:
    """None when no chat model is configured."""
    if settings.AI_CHAT_PROVIDER == ANTHROPIC:
        return AnthropicChat(settings.AI_CHAT_CLAUDE_MODEL)
    if settings.AI_CHAT_PROVIDER == CLAUDE_CLI:
        return ClaudeCLIChat(settings.AI_CHAT_CLI_MODEL)
    if not settings.AI_CHAT_URL:
        return None
    return OpenAICompatChat(settings.AI_CHAT_URL, settings.AI_CHAT_MODEL,
                            api_key=settings.AI_CHAT_API_KEY or "",
                            reasoning_effort=settings.AI_CHAT_REASONING_EFFORT)


class OpenAICompatEmbed:
    """Embeddings from the same OpenAI-compatible server (Ollama /v1/embeddings).
    Vectors are cut to `dims` (Matryoshka-trained models keep quality) and
    normalised, so a dot product is the cosine similarity."""

    def __init__(self, base_url: str, model: str, dims: int = 256,
                 http: Optional[httpx.AsyncClient] = None, api_key: str = ""):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.dims = dims
        self._http = http
        self._headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

    async def embed(self, texts: list[str]) -> list[list[float]]:
        http = self._http or httpx.AsyncClient(timeout=120)
        try:
            resp = await http.post(f"{self.base_url}/embeddings",
                                   json={"model": self.model, "input": texts},
                                   headers=self._headers)
        except httpx.HTTPError as e:
            raise ProviderError(f"embedding model unreachable: {type(e).__name__}") from e
        finally:
            if self._http is None:
                await http.aclose()
        if resp.status_code != 200:
            raise ProviderError(f"embedding model HTTP {resp.status_code}: {resp.text[:200]}")
        out = []
        for item in sorted(resp.json()["data"], key=lambda d: d["index"]):
            v = item["embedding"][: self.dims]
            norm = sum(x * x for x in v) ** 0.5 or 1.0
            out.append([x / norm for x in v])
        return out


def get_embed_provider() -> Optional[OpenAICompatEmbed]:
    url = settings.AI_EMBED_URL or settings.AI_CHAT_URL
    if not (url and settings.AI_EMBED_MODEL):
        return None
    # A key goes only to the server it belongs to.
    key = settings.AI_CHAT_API_KEY if url == settings.AI_CHAT_URL else None
    return OpenAICompatEmbed(url, settings.AI_EMBED_MODEL, api_key=key or "")
