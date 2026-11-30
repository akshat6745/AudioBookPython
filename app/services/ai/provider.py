"""One interface for every model provider.

Everything else calls `InsightsProvider.complete`, so switching provider is a
config change (`AI_PROVIDER`). All calls go out over HTTP: no local models
(the server is an e2-micro).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Optional, Protocol

import httpx

from app.core.settings import settings

WORKERS_AI = "workers_ai"
ANTHROPIC = "anthropic"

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
    """The model answered, but not with the JSON asked for."""


class ProviderDisabled(ProviderError):
    """The provider can't be used with the current config."""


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
        neurons = workers_ai_neurons(
            int(tokens.get("prompt_tokens", 0)), int(tokens.get("completion_tokens", 0))
        )
        # usd stays 0: the daily neuron cap keeps us inside the free allowance.
        usage = Usage(WORKERS_AI, neurons)
        return _parse_json(result.get("response")), usage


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
