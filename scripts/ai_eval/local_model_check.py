"""Run the real analysis code on a few real chapters with a real local model
(Ollama, same JSON schemas) before any GPU run. The Kaggle dry run uses a fake
model and can't catch model behaviour (a strict check the fake always met
failed 23/39 chapters on the GPU).

    PYTHONPATH=. python scripts/ai_eval/local_model_check.py CHAPTERS.jsonl \
        [--model qwen3:4b-instruct] [--n 6]

Picks the longest chapters (most sections, most parts) first. Prints, per
chapter: ok or the error, parts, sections stored vs expected, characters with
facts, seconds. Exit 1 if any chapter fails.
"""
import argparse
import asyncio
import json
import sys
import time

import httpx

from app.services.ai import insights
from app.services.ai.provider import InvalidOutput, Usage


class OllamaRuntime:
    """What analyse() needs from AIRuntime: complete() with a JSON schema."""

    def __init__(self, url: str, model: str):
        self.url, self.model = url.rstrip("/"), model
        self.calls = 0

    async def complete(self, system, user, schema, max_tokens):
        self.calls += 1
        async with httpx.AsyncClient(timeout=600) as http:
            r = await http.post(f"{self.url}/chat/completions", json={
                "model": self.model, "temperature": 0.2, "max_tokens": max_tokens,
                "messages": [{"role": "system", "content": system},
                             {"role": "user", "content": user}],
                "response_format": {"type": "json_schema",
                                    "json_schema": {"name": "out", "schema": schema}},
            })
        r.raise_for_status()
        text = r.json()["choices"][0]["message"]["content"] or ""
        try:
            out = json.loads(text)
        except json.JSONDecodeError as e:
            self.last_bad = text   # kept for diagnosis (--show-bad)
            raise InvalidOutput(f"invalid JSON: {e}") from e
        if not isinstance(out, dict):
            raise InvalidOutput("not an object")
        return out


class Rt:
    def __init__(self, inner):
        self.inner = inner

    async def complete(self, system, user, schema, max_tokens):
        return await self.inner.complete(system, user, schema, max_tokens)


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("chapters")
    ap.add_argument("--model", default="qwen3:4b-instruct")
    ap.add_argument("--url", default="http://127.0.0.1:11434/v1")
    ap.add_argument("--n", type=int, default=6)
    a = ap.parse_args()
    rows = [json.loads(line) for line in open(a.chapters)]
    rows.sort(key=lambda r: -sum(len(p.split()) for p in r["paragraphs"]))
    # Longest chapters of different books first.
    picked, seen = [], set()
    for r in rows:
        if r["book"] not in seen or len(picked) >= len({x["book"] for x in rows}):
            picked.append(r)
            seen.add(r["book"])
        if len(picked) >= a.n:
            break
    rt = Rt(OllamaRuntime(a.url, a.model))
    failed = 0
    for r in picked:
        t = time.time()
        paras = insights.with_italic_marks(r["paragraphs"], r.get("italic"))
        sections = insights.split_sections(paras)
        parts = insights.split_parts(["\n\n".join(paras[x:y + 1]) for x, y in sections],
                                     insights.PART_CHARS)
        try:
            out = await insights.analyse(rt, paras, [])
            facts = sum(bool(c.get("facts")) for c in out["characters"])
            print(f"ok   {r['book'][:22]:22} ch{r['chapter']:<3} parts {len(parts)} "
                  f"sections {len(out['sections'])}/{len(sections)} chars {len(out['characters'])} "
                  f"with facts {facts}  {time.time() - t:.0f}s", flush=True)
            for c in out["characters"][:3]:
                print(f"       {c['name']}: {c.get('role')} | {c.get('facts')}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {r['book'][:22]:22} ch{r['chapter']:<3} {type(e).__name__}: {str(e)[:200]}")
            bad = getattr(rt.inner, "last_bad", "")
            if bad:
                print("       last bad output (tail):", bad[-600:].replace("\n", " "))
    print(f"\n{len(picked) - failed}/{len(picked)} chapters ok, {rt.inner.calls} calls")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
