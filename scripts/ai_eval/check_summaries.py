"""Check and repair chapter summaries, with Haiku alone by default.

    python3 scripts/ai_eval/check_summaries.py RESULTS.jsonl CHAPTERS.jsonl OUT.jsonl
        [--only 2,4,9] [--model claude-haiku-5-5] [--effort medium] [--report-only]

RESULTS holds analysed chapters ({"book", "chapter", "summary", ...}). Every story
chapter's summary is checked against its text and a changed one is checked again in a
fresh conversation. Haiku gets small questions: test each statement of the summary
against the words of the text; then, seeing only the objections and the paragraphs they
point to, uphold or drop them and replace the faulty sentences. With a Sonnet --model
one call per chapter finds the problems and rewrites the whole summary (5 times the cost).
OUT gets every record: `summary` replaced where the rewrite passed, `summary_check` =
{"status": "ok" | "fixed" | "flagged", "problems": [...], "was": "<old>"}. "flagged"
means a person should look: the rewrite failed too, or the check itself failed.
Runs on the Claude subscription through `claude -p`; nothing is written to a database.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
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


# ── Haiku-only check: small, narrow questions instead of one big judgement ──

CLAIMS = """You fact-check a summary of one novel chapter against the chapter's text (numbered paragraphs). Work only from the text, never from what you know of the book. The summary was written by a careless assistant.

Step 1, "events": before looking at the summary again, list the 4 to 8 events that matter most, in text order, each [paragraph, "who did what"]. Read the last fifth of the chapter with special care: the last event is how the chapter ends.
Step 2, "claims": split the summary into its separate statements (who did what to whom, where, when, why, in what order). For each one find the paragraph that settles it and copy 4 to 12 consecutive words from it exactly. Verdict: "ok", "wrong" (the text says otherwise, or does not say it), or "order" (told out of sequence so that cause or time changes). Test the small words: who acted, who was only told, supposed or planned, before or after, inside or outside, one or several. A name, first name, title or job the book gave a character in another chapter is not an error.
Step 3, "missing": from your events, those a listener must know that the summary leaves out or hides in vague words: the biggest event, a death, a reveal, or what happens at the end. Leave out minor scenes. Usually this is empty.

Reply with JSON only: {"events": [[12, "..."]], "claims": [["<statement>", <paragraph>, "<exact words>", "ok"]], "missing": [["<event>", <paragraph>]]}"""

EDITOR = f"""You are the editor of chapter summaries for an audiobook app. A checker raised objections to a summary. You get the chapter's main events, the summary as numbered sentences, and each objection with the paragraphs of the book it points to. Judge each objection yourself from the paragraphs shown.

Verdict for a "wrong" or "order" objection: "fix" when the sentence, read plainly, says something the paragraphs contradict or do not say (who did it, who was there, supposed but not real, promised but not done, how many, when, where). "drop" when the sentence is true, or is a fair short way to put what the paragraphs show: a figure of speech, a rounder word for the same act, or something the paragraphs make plain without saying it outright.

Verdict for a "missing" objection (here the checker is often too strict):
- "fix": without it a listener would not learn the chapter's biggest event, a death, a reveal, a decision that changes the story, or where the main character stands at the end.
- "drop": the summary already says it; or it is a detail, a mood, a gesture, a closing remark or a passing thought that a short summary may leave out; or the paragraphs do not settle it.

For the "fix" objections, repair the summary by replacing whole sentences: "edits" lists [sentence number, "its new text"]. The new text may be one or two sentences; an empty text removes the sentence. Touch no other sentence. An event goes into the sentence next to it in time. Say deaths and reveals plainly. Write flowing sentences with names, in the summary's own tense, that read well after the sentence before. Use only facts from the events, the summary and the paragraphs shown. The whole summary must stay under {MAX_WORDS} words: to make room, shorten or remove the least important sentence, never the ending or a main event. No edits when every verdict is "drop".

Reply with JSON only: {{"verdicts": [[1, "fix", "<why, short>"]], "edits": [[2, "..."]]}}"""


LANGUAGE = """\n\nThe book and the summary are in {0}. Write events and new sentences in {0} too, plain modern {0} that reads aloud well. JSON keys and verdict words stay in English."""


def sentences(text: str) -> list[str]:
    """Split after . ! ? before a capital, not after a title or an initial."""
    parts = re.split(r"(?<=[.!?…])\s+(?=[A-Z“‘])|(?<=[।॥])\s+|(?<=[!?])\s+(?=[\u0900-\u097f])", text.strip())
    out: list[str] = []
    for x in parts:
        if out and re.search(r"(?:\b(?:Mrs?|Ms|Dr|St|Rev|Capt|Col|Prof)|\b[A-Z])\.$", out[-1]):
            out[-1] += " " + x
        else:
            out.append(x)
    return out


def _near(paragraphs: list[str], p, around: int = 1) -> str:
    if not isinstance(p, int) or not 0 <= p < len(paragraphs):
        return "(no paragraph given)"
    return "\n".join(f"[{i}] {paragraphs[i][:1200]}"
                     for i in range(max(0, p - around), min(len(paragraphs), p + around + 1)))


async def _ask(rt, system: str, user: str, effort: str, tag: str, read):
    """One reply through `read` (which raises on an unusable one), one retry, else None."""
    for _ in range(2):
        try:
            return read(await rt.turn(system, user, effort=effort, tag=tag))
        except (ValueError, TypeError, KeyError, IndexError, AttributeError, RuntimeError,
                rt.invalid_exc) as e:
            print(f"  {tag} failed:", str(e)[:150], file=sys.stderr)
    return None


async def objections(rt, c: dict, effort: str) -> tuple[list, list[dict]] | None:
    """(events, objections) for one chapter's summary."""
    text = "\n\n".join(f"[{i}] {p}" for i, p in enumerate(c["paragraphs"]))

    def read(o):
        out = [{"kind": x[3], "p": x[1], "why": f"The summary says: {x[0]}. The text: {x[2]}"}
               for x in o["claims"] if x[3] in ("wrong", "order")]
        out += [{"kind": "missing", "p": x[1], "why": f"Not in the summary: {x[0]}"} for x in o["missing"]]
        return o["events"], out
    got = await _ask(rt, CLAIMS, f"{text}\n\n--- Summary to check ---\n{c['summary']}", effort, "claims", read)
    if got is not None and len(c["summary"].split()) and c["summary"].rstrip().endswith("…"):
        got[1].append({"kind": "cut", "p": len(c["paragraphs"]) - 1, "why": "The summary breaks off mid-sentence."})
    return got


async def edit(rt, c: dict, events: list, found: list[dict], effort: str) -> tuple[list[dict], str] | None:
    """(objections upheld, new summary or '')."""
    ev = "\n".join(f"- [{e[0]}] {e[1]}" for e in events if isinstance(e, list) and len(e) > 1)
    obj = "\n\n".join(f"Objection {n} ({o['kind']}): {o['why']}\nParagraphs:\n{_near(c['paragraphs'], o['p'])}"
                      for n, o in enumerate(found, 1))
    sents = sentences(c["summary"])
    told = "\n".join(f"{n}. {x}" for n, x in enumerate(sents, 1))
    user = (f"Main events:\n{ev}\n\nSummary ({len(c['summary'].split())} words):\n{told}\n\n{obj}")

    def read(o):
        keep = [{**found[v[0] - 1], "verdict": str(v[2]) if len(v) > 2 else ""}
                for v in o["verdicts"] if v[1] == "fix" and 1 <= v[0] <= len(found)]
        new = dict(enumerate(sents, 1))
        for n, text in o.get("edits") or []:
            if n not in new:
                raise ValueError(f"no sentence {n}")
            new[n] = str(text).strip()
        text = " ".join(x for x in new.values() if x)
        if keep and (text == c["summary"] or not 0 < len(text.split()) <= MAX_WORDS):
            raise ValueError(f"unusable edit, {len(text.split())} words")
        return keep, text if keep else ""
    return await _ask(rt, EDITOR, user, effort, "edit", read)


async def check_small(rt, chapters: list[dict], effort: str, rounds: int = 3) -> dict:
    """Same result shape as `check`, for a small model: claims are tested one
    by one, a second call sees only the objections and their paragraphs, and a
    rewritten summary goes through the same test again."""
    result = {}

    async def one(c):
        c, base, first = dict(c), {"was": c["summary"]}, []
        left: object = "the check failed"
        for n in range(rounds):
            got = await objections(rt, c, effort)
            if got is None:
                break
            events, found = got
            if n:   # a rewrite is tested for errors only, or every round adds another detail
                found = [o for o in found if o["kind"] != "missing"]
            ed = await edit(rt, c, events, found, effort) if found else ([], "")
            if ed is None:
                break
            kept, new = ed
            if not kept:
                result[(c["book"], c["chapter"])] = {
                    **base, "problems": first, "summary": c["summary"], "status": "fixed" if n else "ok",
                    "rounds": n + 1}
                return
            first, left = first or kept, kept
            c["summary"] = new
        result[(c["book"], c["chapter"])] = {**base, "problems": first, "summary": c["summary"] if first else base["was"],
                                             "status": "flagged", "recheck": left}

    await asyncio.gather(*(one(c) for c in chapters))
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
    if a.language:
        global CLAIMS, EDITOR
        CLAIMS, EDITOR = (x + LANGUAGE.format(a.language) for x in (CLAIMS, EDITOR))
    rt = LeanCLI(a.model, a.concurrency, ValueError)
    if "haiku" in a.model and not a.report_only:
        done = await check_small(rt, todo, a.effort or "medium")
    else:
        done = await check(rt, todo, a.effort or "low", a.report_only)
    with open(a.out, "w", encoding="utf-8") as f:
        for r in recs:
            c = done.get((r["book"], r["chapter"]))
            if c:
                if [x.get("summary") for x in r.get("sections") or []] == [r["summary"]]:
                    r = {**r, "sections": [{**r["sections"][0], "summary": c["summary"]}]}   # one section: same words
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
    ap.add_argument("--model", default="claude-haiku-5-5")
    ap.add_argument("--effort", default="", help="default: medium for Haiku, low for others")
    ap.add_argument("--concurrency", type=int, default=3)
    ap.add_argument("--language", default="", help="language of the book and its summaries (default: English)")
    ap.add_argument("--report-only", action="store_true")
    asyncio.run(amain(ap.parse_args()))
