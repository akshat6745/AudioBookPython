"""Build the summary pyramid and character timelines (app/services/ai/arcs.py)
for books already analysed, with a real local model: the real-model check for
the arcs prompts and schemas, and the way to backfill books analysed in batch
runs (Kaggle/Modal) whose chapters were imported without them.

    LOCAL_DATA_DIR=local/snapshot AI_DB_PATH=local/ai.sqlite PYTHONPATH=. \\
        python scripts/ai_eval/build_story_arcs.py BOOK_SLUG [BOOK_SLUG ...] \\
        [--model qwen3:4b-instruct] [--rebuild]

Calls arcs.build_ready after every analysed chapter, in order, as the job
loop does. Prints what was built, model calls, tokens and seconds per book,
and the number of requests that went to cloudflare.com (must be 0: books are
read from the local snapshot only).
"""
import argparse
import asyncio
import logging
import os
import sys
import time

import httpx

from app.services.ai.provider import InvalidOutput, Usage

CF_REQUESTS = []


class _CountCloudflare(logging.Handler):
    def emit(self, record):
        msg = record.getMessage()
        if "cloudflare.com" in msg or "r2.cloudflarestorage" in msg:
            CF_REQUESTS.append(msg[:120])


class OllamaProvider:
    """InsightsProvider over Ollama's OpenAI-compatible API, same JSON schemas."""

    name = "self_hosted"

    def __init__(self, url: str, model: str):
        self.url, self.model = url.rstrip("/"), model
        self.calls = self.prompt_tokens = self.completion_tokens = 0

    async def complete(self, system, user, schema, max_tokens):
        import json
        self.calls += 1
        async with httpx.AsyncClient(timeout=900) as http:
            r = await http.post(f"{self.url}/chat/completions", json={
                "model": self.model, "temperature": 0.2, "max_tokens": max_tokens,
                "messages": [{"role": "system", "content": system},
                             {"role": "user", "content": user}],
                "response_format": {"type": "json_schema",
                                    "json_schema": {"name": "out", "schema": schema}}})
        r.raise_for_status()
        data = r.json()
        u = data.get("usage") or {}
        self.prompt_tokens += u.get("prompt_tokens", 0)
        self.completion_tokens += u.get("completion_tokens", 0)
        try:
            out = json.loads(data["choices"][0]["message"]["content"])
        except (ValueError, KeyError, TypeError) as e:
            raise InvalidOutput(str(e)) from e
        return out, Usage(self.name, u.get("total_tokens", 0))


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("books", nargs="+")
    ap.add_argument("--model", default="qwen3:4b-instruct")
    ap.add_argument("--url", default="http://127.0.0.1:11434/v1")
    ap.add_argument("--rebuild", action="store_true", help="delete the books' nodes first")
    a = ap.parse_args()
    if not os.environ.get("LOCAL_DATA_DIR") or not os.environ.get("AI_DB_PATH"):
        sys.exit("set LOCAL_DATA_DIR (snapshot) and AI_DB_PATH: never run this against production")
    handler = _CountCloudflare()
    for name in ("httpx", "botocore", "urllib3"):
        lg = logging.getLogger(name)
        lg.setLevel(logging.DEBUG)
        lg.addHandler(handler)

    from app.core.d1_client import get_ai_db, get_d1_client
    from app.services.ai import arcs, jobs

    d1, ai_db = get_d1_client(), get_ai_db()
    for book in a.books:
        if a.rebuild:
            for t in ("story_nodes", "character_timeline"):
                await ai_db.execute(f"DELETE FROM {t} WHERE novel_id = ?", [book])
        provider = OllamaProvider(a.url, a.model)
        rt = jobs.AIRuntime(d1, provider, ai_db)
        done = [int(r["chapter_number"]) for r in await ai_db.query(
            "SELECT chapter_number FROM chapter_insights WHERE novel_id = ? ORDER BY chapter_number",
            [book])]
        t = time.time()
        built = []
        for n in done:
            built += await arcs.build_ready(rt, book, n)
        secs = time.time() - t
        nodes = await ai_db.query(
            "SELECT level, first_chapter, last_chapter, summary FROM story_nodes WHERE novel_id = ? "
            "ORDER BY level, first_chapter", [book])
        lines = await ai_db.query(
            "SELECT level, first_chapter, last_chapter, character, text FROM character_timeline "
            "WHERE novel_id = ? ORDER BY first_chapter, character", [book])
        print(f"\n== {book}: {len(done)} analysed chapters; built {built}")
        print(f"   calls {provider.calls}, prompt tokens {provider.prompt_tokens}, "
              f"completion tokens {provider.completion_tokens}, {secs:.0f} s")
        for nd in nodes:
            print(f"   L{nd['level']} {nd['first_chapter']}-{nd['last_chapter']}: {nd['summary']}")
        for ln in lines:
            print(f"   T{ln['level']} {ln['first_chapter']}-{ln['last_chapter']} {ln['character']}: {ln['text']}")
    print(f"\ncloudflare.com requests: {len(CF_REQUESTS)}")
    if CF_REQUESTS:
        print("\n".join(CF_REQUESTS[:5]))
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
