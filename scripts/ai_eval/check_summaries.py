"""Second-model check of chapter summaries (Sonnet reads the chapter and the summary).

    python3 scripts/ai_eval/check_summaries.py RESULTS.jsonl CHAPTERS.jsonl OUT.jsonl
        [--only 2,4,9] [--model claude-sonnet-5-6] [--effort low] [--report-only]

RESULTS holds analysed chapters ({"book", "chapter", "summary", ...}). Every story
chapter's summary is checked against its text. A summary with a serious problem is
rewritten by the checker, and the rewrite is checked again in a fresh conversation.
OUT gets every record: `summary` replaced where the rewrite passed, `summary_check` =
{"status": "ok" | "fixed" | "flagged", "problems": [...], "was": "<old>"}. "flagged"
means a person should look: the rewrite failed too, or the check itself failed.
Runs on the Claude subscription through `claude -p`; nothing is written to a database.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
MAX_WORDS = 80
PACK_WORDS = 12000   # chapters per call, by words
KINDS = ("wrong", "order", "missing", "ending", "cut")

SYSTEM = f"""You check chapter summaries of novels for an audiobook app. For each chapter you get its text, with numbered paragraphs, and a summary somebody else wrote. The summary may be right: many are.

Work only from the chapter text given, never from what you know of the book. For each chapter first note the events that matter most, in order, and how it ends. Then test every statement of the summary against the text.

Report a problem only when a listener would be misled or would miss something essential:
- wrong: a statement the text contradicts or does not support (who, what, where, to whom).
- order: events told in an order that changes what happened or why.
- missing: the chapter's biggest event is absent or so vague that a reader would not learn it (a death, crime, reveal, decision, parting).
- ending: the summary stops before something important at the chapter's end.
- cut: the summary breaks off mid-sentence.
Do not report style, wording, small omissions, or harmless compression. A summary is short: leaving out minor scenes is right.

When there is a problem, write a corrected summary: 50 to 70 words, never above {MAX_WORDS}, same tense as the given one, plain sentences, events in order, with the biggest event and the ending, using only what the text says and only names the text uses.

Reply with JSON only: {{"chapters": [{{"k": 1, "problems": [{{"kind": "wrong", "p": <paragraph number that shows it>, "why": "<short>"}}], "summary": "<corrected summary, or empty when there is no problem>"}}]}}"""


def pack(chapters: list[dict]) -> list[list[dict]]:
    out, size = [], 0
    for c in chapters:
        w = sum(len(p.split()) for p in c["paragraphs"])
        if not out or size + w > PACK_WORDS:
            out.append([])
            size = 0
        out[-1].append(c)
        size += w
    return out


def prompt(group: list[dict]) -> str:
    blocks = []
    for k, c in enumerate(group, 1):
        text = "\n\n".join(f"[{i}] {p}" for i, p in enumerate(c["paragraphs"]))
        blocks.append(f"=== Chapter {k} ===\n\n{text}\n\n--- Summary of chapter {k} to check ---\n{c['summary']}")
    return "\n\n".join(blocks) + "\n\nCheck every summary."


def parse(out: dict, group: list[dict]) -> dict[int, dict]:
    """{index in group: {"problems", "summary"}}; raises ValueError when unusable."""
    got = {}
    for e in out.get("chapters") or []:
        if not isinstance(e, dict) or not isinstance(e.get("problems"), list):
            continue
        k = e.get("k")
        if not isinstance(k, int) or not 1 <= k <= len(group):
            continue
        problems = [{"kind": p.get("kind"), "p": p.get("p"), "why": str(p.get("why") or "")[:300]}
                    for p in e["problems"] if isinstance(p, dict) and p.get("kind") in KINDS]
        got[k - 1] = {"problems": problems, "summary": str(e.get("summary") or "").strip()}
    if set(got) != set(range(len(group))):
        raise ValueError(f"{len(got)} of {len(group)} chapters answered")
    return got


async def review(rt, group: list[dict], effort: str) -> dict[int, dict] | None:
    for _ in range(2):
        try:
            return parse(await rt.turn(SYSTEM, prompt(group), effort=effort, tag="check"), group)
        except (ValueError, RuntimeError, rt.invalid_exc) as e:
            print("  check failed:", str(e)[:150], file=sys.stderr)
    return None


async def check(rt, chapters: list[dict], effort: str, report_only: bool = False) -> dict:
    """{(book, chapter): {"status", "problems", "was", "summary"}}"""
    result, again = {}, []

    async def first(group):
        got = await review(rt, group, effort)
        for i, c in enumerate(group):
            key = (c["book"], c["chapter"])
            r = got[i] if got else None
            base = {"problems": r["problems"] if r else [], "was": c["summary"], "summary": c["summary"]}
            if r is None:
                result[key] = {**base, "status": "flagged", "note": "the check failed"}
            elif not r["problems"]:
                result[key] = {**base, "status": "ok"}
            elif report_only or not 0 < len(r["summary"].split()) <= MAX_WORDS:
                result[key] = {**base, "status": "flagged", "proposed": r["summary"]}
            else:
                again.append({**c, "summary": r["summary"], "_base": base})

    await asyncio.gather(*(first(g) for g in pack(chapters)))

    async def second(group):
        got = await review(rt, group, effort)
        for i, c in enumerate(group):
            ok = got is not None and not got[i]["problems"]
            result[(c["book"], c["chapter"])] = (
                {**c["_base"], "status": "fixed", "summary": c["summary"]} if ok else
                {**c["_base"], "status": "flagged", "proposed": c["summary"],
                 "recheck": got[i]["problems"] if got else "the check failed"})

    await asyncio.gather(*(second(g) for g in pack(again)))
    return result


async def amain(a) -> None:
    from haiku_cli_eval import LeanCLI
    texts = {(r["book"], r["chapter"]): r["paragraphs"]
             for r in map(json.loads, open(a.chapters, encoding="utf-8"))}
    recs = [json.loads(line) for line in open(a.results, encoding="utf-8")]
    only = {int(x) for x in a.only.split(",")} if a.only else None
    todo = [{"book": r["book"], "chapter": r["chapter"], "summary": r["summary"],
             "paragraphs": texts[(r["book"], r["chapter"])]}
            for r in recs if r.get("ok", True) and r.get("story") is not False and r.get("summary")
            and (only is None or r["chapter"] in only)]
    rt = LeanCLI(a.model, a.concurrency, ValueError)
    done = await check(rt, todo, a.effort, a.report_only)
    with open(a.out, "w", encoding="utf-8") as f:
        for r in recs:
            c = done.get((r["book"], r["chapter"]))
            if c:
                r = {**r, "summary": c["summary"],
                     "summary_check": {k: v for k, v in c.items() if k != "summary"}}
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    json.dump(rt.log, open(a.out + ".calls.json", "w"), indent=0)
    words = sum(len(p.split()) for c in todo for p in c["paragraphs"])
    tally = {s: sum(c["status"] == s for c in done.values()) for s in ("ok", "fixed", "flagged")}
    print(json.dumps({"checked": len(todo), "words": words, **tally, "calls": rt.calls,
                      "output_tokens": rt.completion_tokens, "list_cost_usd": round(rt.cost, 4)}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("chapters")
    ap.add_argument("out")
    ap.add_argument("--only", default="")
    ap.add_argument("--model", default="claude-sonnet-5-6")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--concurrency", type=int, default=3)
    ap.add_argument("--report-only", action="store_true")
    asyncio.run(amain(ap.parse_args()))
