"""Ask-the-book evaluation: hard questions at fixed positions, checked for
required facts and forbidden claims (spoilers, known false statements).

    AI_DB_PATH=local/ai.sqlite PYTHONPATH=. python scripts/ai_eval/ask_eval.py LABEL \
        [--model qwen3:4b-instruct] [--repeat 2] [--only id,id]

Reads books from Cloudflare (read-only) like the local backend; writes only the
local AI database (search index) and the report:
downloads/ai_eval/ask_eval_<LABEL>.md (+ .json). The answer cache is bypassed.
A case passes only if every repeat passes. Read the answers too: the checks
are keyword rules and catch the common failures, not every one.
"""
import argparse
import asyncio
import json
import os
import re
import sys
import tempfile
import time

CASES = os.path.join(os.path.dirname(__file__), "ask_cases.json")
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "downloads", "ai_eval")


def check(case: dict, answer: str) -> list[str]:
    text = answer.lower()
    problems = []
    for group in case.get("expect", []):
        if not any(alt.lower() in text for alt in group):
            problems.append(f"missing one of {group}")
    for pattern in case.get("forbid", []):
        for m in re.finditer(pattern, text, re.I | re.M):
            if not _negated(text, m.start()):
                problems.append(f"forbidden /{pattern}/")
                break
    return problems


_NEGATION = re.compile(r"\b(no|not|nothing|never|hasn't|hasn’t|doesn't|doesn’t|isn't|isn’t|"
                       r"didn't|didn’t|neither|nor|without|unknown|unclear)\b")


def _negated(text: str, at: int) -> bool:
    """A forbidden claim inside a negated sentence ("nothing indicates that
    Kelsier dies") is a correct refusal, not a leak."""
    start = max(text.rfind(".", 0, at), text.rfind("\n", 0, at)) + 1
    return bool(_NEGATION.search(text[start:at]))


class ClaudeCLIChat:
    """Test-only: answers from the `claude` CLI in print mode on the user's own
    subscription (no API key): no tools, no MCP, no saved sessions, run from an
    empty folder so no project instructions mix in. Not for production: a
    subscription covers the owner's own use, not an app's readers."""

    name = "self_hosted"   # no per-call spend against the app budget

    def __init__(self, model: str = "haiku"):
        self.model = model
        self.cwd = tempfile.mkdtemp(prefix="ask_eval_claude_")

    async def chat(self, system, messages, max_tokens):
        from app.services.ai.provider import InvalidOutput, ProviderError, Usage
        turns = [f"{'Listener' if m['role'] == 'user' else 'You'}: {m['content']}" for m in messages[:-1]]
        prompt = (("Earlier in this conversation:\n" + "\n\n".join(turns) + "\n\n") if turns else "") \
            + messages[-1]["content"]
        env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
        proc = await asyncio.create_subprocess_exec(
            "claude", "-p", "--model", self.model, "--system-prompt", system, "--tools", "",
            "--strict-mcp-config", "--no-session-persistence", "--setting-sources", "",
            "--output-format", "json", cwd=self.cwd, env=env,
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        out, err = await asyncio.wait_for(proc.communicate(prompt.encode()), timeout=180)
        try:
            data = json.loads(out)
        except ValueError as e:
            raise ProviderError(f"claude CLI: {err.decode()[:200] or out[:200]}") from e
        if data.get("is_error"):
            raise ProviderError(f"claude CLI: {str(data.get('result'))[:200]}")
        text = (data.get("result") or "").strip()
        if not text:
            raise InvalidOutput("claude CLI returned an empty answer")
        u = data.get("usage") or {}
        tokens = sum(float(u.get(k) or 0) for k in ("input_tokens", "cache_read_input_tokens",
                                                    "cache_creation_input_tokens", "output_tokens"))
        return text, Usage("self_hosted", tokens)


class Recorder:
    """Wraps the chat provider to keep prompt sizes."""

    def __init__(self, inner):
        self.inner, self.name, self.model = inner, inner.name, inner.model
        self.last_usage = None
        self.last_prompt = ""

    async def chat(self, system, messages, max_tokens):
        self.last_prompt = messages[-1]["content"]
        text, usage = await self.inner.chat(system, messages, max_tokens)
        self.last_usage = usage
        return text, usage


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("label")
    ap.add_argument("--model", default=os.environ.get("AI_CHAT_MODEL", "qwen3:4b-instruct"))
    ap.add_argument("--url", default=os.environ.get("AI_CHAT_URL", "http://127.0.0.1:11434/v1"))
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--only", default="")
    ap.add_argument("--cases", default=CASES, help="case file (default: ask_cases.json)")
    # Same default as scripts/local/run_local.sh: an eval without embeddings
    # tests a different app (three rounds once ran keyword-only by mistake).
    ap.add_argument("--embed", default=os.environ.get("AI_EMBED_MODEL", "qwen3-embedding:0.6b"),
                    help="embedding model for search by meaning ('' = keyword only)")
    ap.add_argument("--embed-url", default="http://127.0.0.1:11434/v1",
                    help="where the embedding model runs (stays local when the chat is hosted)")
    ap.add_argument("--key-env", default="",
                    help="name of a .env variable holding the chat API key (hosted chat)")
    ap.add_argument("--no-think", action="store_true", help="hybrid Qwen3: answer without thinking")
    a = ap.parse_args()

    from app.core.d1_client import get_ai_db, get_d1_client
    from app.services.ai import ask
    from app.services.ai.provider import OpenAICompatChat, OpenAICompatEmbed
    from app.services.cloudflare_service import get_chapter_paragraphs

    cases = json.load(open(a.cases))["cases"]
    if a.only:
        keep = set(a.only.split(","))
        cases = [c for c in cases if c["id"] in keep]
    key = ""
    if a.key_env:
        from dotenv import dotenv_values
        key = dotenv_values(".env").get(a.key_env) or ""
        if not key:
            sys.exit(f"{a.key_env} is not set in .env")
    if a.model.startswith("cli:"):       # e.g. cli:haiku, the user's own Claude subscription
        chat = Recorder(ClaudeCLIChat(a.model[4:]))
    elif a.model.startswith("claude-"):   # Anthropic API via the official SDK
        from app.services.ai.provider import AnthropicChat
        chat = Recorder(AnthropicChat(a.model))
    else:
        chat = Recorder(OpenAICompatChat(a.url, a.model, api_key=key, no_think=a.no_think))
    embed = OpenAICompatEmbed(a.embed_url, a.embed) if a.embed else None
    ai_db, d1 = get_ai_db(), get_d1_client()
    results = []
    for c in cases:
        pos = ask.Position(c["chapter"], c["paragraph"])
        runs = []
        for _ in range(a.repeat):
            t = time.time()
            try:
                r = await ask.ask(ai_db=ai_db, d1=d1, chat=chat, novel_id=c["novel"], user_id="eval",
                                  pos=pos, question=c["question"], history=c.get("history", []),
                                  read_paragraphs=get_chapter_paragraphs, daily_limit=10**9,
                                  use_cache=False, embed=embed)
                answer, source = r.answer, r.source
            except Exception as e:  # noqa: BLE001
                answer, source = f"ERROR {type(e).__name__}: {e}", "error"
            problems = check(c, answer) if source != "error" else ["error"]
            runs.append({"answer": answer, "source": source, "problems": problems,
                         "seconds": round(time.time() - t, 1),
                         "prompt_units": getattr(chat.last_usage, "units", None) if source == "model" else None})
        ok = all(not r["problems"] for r in runs)
        results.append({**{k: c[k] for k in ("id", "kind", "question")}, "ok": ok, "runs": runs})
        print(f"{'PASS' if ok else 'FAIL'} {c['id']:15} " + " | ".join(
            (r['problems'][0] if r['problems'] else 'ok') for r in runs), flush=True)

    passed = sum(r["ok"] for r in results)
    os.makedirs(OUT_DIR, exist_ok=True)
    base = os.path.join(OUT_DIR, f"ask_eval_{a.label}")
    json.dump({"label": a.label, "model": a.model, "results": results}, open(base + ".json", "w"), indent=1)
    lines = [f"# Ask eval: {a.label}", "",
             f"Model `{a.model}`, embeddings `{a.embed or 'none'}`, {a.repeat} runs per question. **{passed}/{len(results)} passed** "
             "(a question passes only if every run passes).", "",
             "| id | kind | result | median s |", "|---|---|---|---|"]
    for r in results:
        secs = sorted(x["seconds"] for x in r["runs"])
        lines.append(f"| {r['id']} | {r['kind']} | {'pass' if r['ok'] else '**FAIL**'} | {secs[len(secs)//2]} |")
    lines.append("")
    for r in results:
        lines.append(f"## {r['id']} ({'pass' if r['ok'] else 'FAIL'}): {r['question']}")
        for i, x in enumerate(r["runs"], 1):
            note = "; ".join(x["problems"]) or "ok"
            lines.append(f"- run {i} [{x['source']}, {x['seconds']}s] ({note}): {x['answer']}")
        lines.append("")
    open(base + ".md", "w").write("\n".join(lines))
    print(f"\n{passed}/{len(results)} passed. Report: {os.path.abspath(base)}.md")


if __name__ == "__main__":
    asyncio.run(main())
