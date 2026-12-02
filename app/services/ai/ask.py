"""Ask the book: answer a listener's question from the story so far only.

Spoiler safety is enforced here, not by the model: every piece of context is
from before the asker's saved position (chapters before theirs, and their
current chapter up to the paragraph they're on). Steps, first answer wins:

1. Glossary: "who/what is X?" answered from stored character data (no model).
2. Cache: the same question at the same position.
3. Quota: questions that reach the model are limited per user per day.
4. Retrieve + model: full-text search over the story so far, recent chapter
   summaries, the paragraphs just before the asker's position; one call to
   the self-hosted chat model.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from app.services.ai import budget
from app.services.ai.insights import merge_characters
from app.services.ai.provider import ChatProvider

# Only the most recent chapters are indexed for search; older ones are still
# covered by their summaries. Keeps the first question on a long web novel fast.
INDEX_CHAPTERS = 80
FTS_ROWS_PER_INSERT = 25  # 4 params each: D1 allows 100 bound params per query
RETRIEVE = 6
EXCERPT_CHARS = 600
RECENT_PARAGRAPHS = 6
PASSAGE_CONTEXT = 1  # paragraphs either side of a search hit
CAST_IN_PROMPT = 20
SUMMARY_CHAPTERS = 5
HISTORY_TURNS = 3
ANSWER_MAX_TOKENS = 350
MAX_QUESTION_CHARS = 300

_STOP = set("""
a an the and or but if then so of to in on at by for with from about into over after
before is are was were be been being am do does did done have has had having i me my
we our you your he him his she her it its they them their this that these those what
which who whom whose why how when where there here not no yes can could would should
will shall may might must just also very really tell know think happen happened
happening story book chapter chapters going go goes went get got say said says
""".split())

_GLOSSARY = re.compile(
    r"^\s*(?:who|what)(?:'s|\s+(?:is|are|was|were))\s+(?:the\s+|a\s+|an\s+)?(.+?)\s*[?.!]*\s*$",
    re.I)


@dataclass
class Position:
    chapter: int
    paragraph: int  # the paragraph being heard; context goes up to and including it


@dataclass
class Answer:
    answer: str
    source: str  # glossary | cache | model
    chapters: list[int] = field(default_factory=list)


class QuotaExceeded(Exception):
    pass


class ModelUnavailable(Exception):
    pass


def keywords(question: str) -> list[str]:
    words = re.findall(r"[A-Za-z][A-Za-z'’-]+", question)
    out: list[str] = []
    for w in words:
        k = w.lower().strip("'’-")
        if len(k) > 2 and k not in _STOP and k not in out:
            out.append(k)
    return out[:12]


def fts_query(question: str) -> Optional[str]:
    words = keywords(question)
    return " OR ".join(f'"{w}"' for w in words) if words else None


def normalise(question: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", question.lower()))


def cache_key(novel_id: str, pos: Position, question: str) -> str:
    raw = f"{novel_id}|{pos.chapter}|{pos.paragraph}|{normalise(question)}"
    return hashlib.sha256(raw.encode()).hexdigest()


# ── Index ─────────────────────────────────────────────────────────────────────

async def ensure_index(ai_db, d1, novel_id: str, upto_chapter: int,
                       read_paragraphs: Callable[[str], Any]) -> None:
    """Index chapters (upto - INDEX_CHAPTERS, upto] that aren't yet."""
    lo = max(1, upto_chapter - INDEX_CHAPTERS + 1)
    done = {r["chapter_number"] for r in await ai_db.query(
        "SELECT chapter_number FROM chapter_fts_done WHERE novel_id = ? "
        "AND chapter_number BETWEEN ? AND ?", [novel_id, lo, upto_chapter])}
    missing = [n for n in range(lo, upto_chapter + 1) if n not in done]
    if not missing:
        return
    rows = await d1.query(
        "SELECT chapter_number, r2_content_path FROM chapters WHERE novel_id = ? "
        "AND chapter_number BETWEEN ? AND ?", [novel_id, lo, upto_chapter])
    paths = {r["chapter_number"]: r["r2_content_path"] for r in rows if r.get("r2_content_path")}
    gate = asyncio.Semaphore(8)

    async def load(n: int):
        async with gate:
            return n, list(await asyncio.to_thread(read_paragraphs, paths[n]))

    for n, paragraphs in await asyncio.gather(*(load(n) for n in missing if n in paths)):
        await ai_db.execute("DELETE FROM chapter_fts WHERE novel_id = ? AND chapter_number = ?",
                            [novel_id, n])
        items = [(i, p) for i, p in enumerate(paragraphs) if p and p.strip()]
        for k in range(0, len(items), FTS_ROWS_PER_INSERT):
            chunk = items[k:k + FTS_ROWS_PER_INSERT]
            await ai_db.execute(
                "INSERT INTO chapter_fts (novel_id, chapter_number, paragraph_index, text) VALUES "
                + ", ".join(["(?, ?, ?, ?)"] * len(chunk)),
                [v for i, p in chunk for v in (novel_id, n, i, p)])
        await ai_db.execute(
            "INSERT OR REPLACE INTO chapter_fts_done (novel_id, chapter_number) VALUES (?, ?)",
            [novel_id, n])


async def retrieve(ai_db, novel_id: str, question: str, pos: Position) -> list[dict]:
    """Best-matching paragraphs strictly before the asker's position."""
    q = fts_query(question)
    if not q:
        return []
    try:
        return await ai_db.query(
            "SELECT chapter_number, paragraph_index, text FROM chapter_fts "
            "WHERE chapter_fts MATCH ? AND novel_id = ? AND (chapter_number < ? OR "
            "(chapter_number = ? AND paragraph_index <= ?)) "
            "ORDER BY bm25(chapter_fts) LIMIT ?",
            [q, novel_id, pos.chapter, pos.chapter, pos.paragraph, RETRIEVE])
    except Exception:  # noqa: BLE001 - a malformed MATCH must not fail the ask
        return []


async def recent_paragraphs(d1, novel_id: str, pos: Position,
                            read_paragraphs: Callable[[str], Any]) -> list[str]:
    """The few paragraphs up to and including the one being heard."""
    rows = await d1.query(
        "SELECT r2_content_path FROM chapters WHERE novel_id = ? AND chapter_number = ?",
        [novel_id, pos.chapter])
    if not rows or not rows[0].get("r2_content_path"):
        return []
    paragraphs = list(await asyncio.to_thread(read_paragraphs, rows[0]["r2_content_path"]))
    end = min(len(paragraphs), pos.paragraph + 1)
    return [p for p in paragraphs[max(0, end - RECENT_PARAGRAPHS):end] if p.strip()]


def chapter_label(number: int, title: str | None) -> str:
    """How the book names a chapter. Position numbers count front matter
    ("Chapter 6" of the book can be position 10), so prefer the title."""
    t = (title or "").strip()
    if not t:
        return f"Chapter {number}"
    if t.isdigit():
        return f"Chapter {t}"
    return t


async def chapter_labels(d1, novel_id: str, numbers) -> dict[int, str]:
    numbers = sorted(set(numbers))
    if not numbers:
        return {}
    rows = await d1.query(
        "SELECT chapter_number, title FROM chapters WHERE novel_id = ? AND chapter_number IN ("
        + ", ".join(["?"] * len(numbers)) + ")", [novel_id, *numbers])
    titles = {r["chapter_number"]: r.get("title") for r in rows}
    return {n: chapter_label(n, titles.get(n)) for n in numbers}


async def passages(ai_db, d1, novel_id: str, hits: list[dict], pos: Position,
                   read_paragraphs: Callable[[str], Any]) -> list[dict]:
    """Each hit with the paragraph before and after it (never past the
    asker's position), merged when they touch, in story order. Quoted lines
    carry who says them (stored speaker analysis), so "my brother" in a
    passage is attributed to the right person."""
    if not hits:
        return []
    chapters = sorted({h["chapter_number"] for h in hits})
    rows = await d1.query(
        "SELECT chapter_number, r2_content_path FROM chapters WHERE novel_id = ? "
        "AND chapter_number IN (" + ", ".join(["?"] * len(chapters)) + ")", [novel_id, *chapters])
    paths = {r["chapter_number"]: r["r2_content_path"] for r in rows}
    speakers: dict[int, dict] = {}
    for r in await ai_db.query(
            "SELECT chapter_number, speakers FROM chapter_insights WHERE novel_id = ? "
            "AND chapter_number IN (" + ", ".join(["?"] * len(chapters)) + ")",
            [novel_id, *chapters]):
        try:
            speakers[r["chapter_number"]] = json.loads(r["speakers"] or "{}")
        except ValueError:
            pass
    out: list[dict] = []
    for ch in chapters:
        if ch not in paths:
            continue
        paras = list(await asyncio.to_thread(read_paragraphs, paths[ch]))
        last = len(paras) - 1 if ch < pos.chapter else min(len(paras) - 1, pos.paragraph)
        spans: list[list[int]] = []
        for i in sorted({int(h["paragraph_index"]) for h in hits if h["chapter_number"] == ch}):
            lo, hi = max(0, i - PASSAGE_CONTEXT), min(last, i + PASSAGE_CONTEXT)
            if spans and lo <= spans[-1][1] + 1:
                spans[-1][1] = max(spans[-1][1], hi)
            else:
                spans.append([lo, hi])
        who = speakers.get(ch, {})
        for lo, hi in spans:
            lines = []
            for i in range(lo, hi + 1):
                text = paras[i].strip()[:EXCERPT_CHARS]
                if not text:
                    continue
                name = who.get(str(i))
                lines.append(f"({name} says) {text}" if name else text)
            out.append({"chapter_number": ch, "text": "\n".join(lines)})
    return out


# ── Stored data ───────────────────────────────────────────────────────────────

async def story_so_far(ai_db, novel_id: str, pos: Position) -> tuple[list[dict], list[str], list[dict]]:
    """(recent chapter summaries, current-chapter section summaries heard,
    characters known before this chapter)."""
    rows = await ai_db.query(
        "SELECT chapter_number, summary, sections, characters, is_story FROM chapter_insights "
        "WHERE novel_id = ? AND chapter_number <= ? ORDER BY chapter_number",
        [novel_id, pos.chapter])
    summaries, sections, groups = [], [], []
    first_seen: dict[str, int] = {}
    for r in rows:
        if r["chapter_number"] < pos.chapter:
            try:
                group = [{"aliases": [], "role": "", "voice_hint": "", **c}
                         for c in json.loads(r["characters"] or "[]")
                         if isinstance(c, dict) and c.get("name")]
            except ValueError:
                group = []
            groups.append(group)
            for c in group:
                first_seen.setdefault(str(c.get("name", "")).lower(), r["chapter_number"])
            if r["is_story"]:
                summaries.append({"chapter": r["chapter_number"], "summary": r["summary"]})
        else:
            try:
                sections = [s["summary"] for s in json.loads(r.get("sections") or "[]")
                            if int(s["end"]) < pos.paragraph]
            except (TypeError, ValueError, KeyError):
                sections = []
    cast = merge_characters(groups)
    for c in cast:
        c["first_chapter"] = first_seen.get(c["name"].lower())
    return summaries[-SUMMARY_CHAPTERS:], sections, cast


def _find(cast: list[dict], name: str) -> Optional[dict]:
    target = name.lower().strip()
    for c in cast:
        if target in [c["name"].lower(), *[a.lower() for a in c.get("aliases", [])]]:
            return c
    for c in cast:  # "Kelsier" for "Kelsier the Survivor"
        if target and target in c["name"].lower().split():
            return c
    return None


def glossary(question: str, cast: list[dict]) -> Optional[Answer]:
    m = _GLOSSARY.match(question)
    if not m:
        return None
    c = _find(cast, m.group(1))
    if not c or not c.get("role"):
        return None
    text = f"{c['name']}: {c['role'].rstrip('.')}."
    seen, others = {c["name"].lower()}, []
    for a in c.get("aliases", []):
        if a.lower() not in seen:
            seen.add(a.lower())
            others.append(a)
    if others:
        text += f" Also called {', '.join(others[:3])}."
    if c.get("first_chapter"):
        text += f" First appears in chapter {c['first_chapter']}."
    return Answer(text, "glossary", [c["first_chapter"]] if c.get("first_chapter") else [])


# ── The model call ────────────────────────────────────────────────────────────

SYSTEM = (
    "You answer a listener's question about a novel they are partway through. "
    "Use ONLY the notes and excerpts given: they cover the story up to the listener's "
    "current position and nothing after it. Do not use anything else you may know "
    "about this book, its author or its sequels, and never hint at what happens later. "
    "Passages are separate extracts: never combine facts from different passages "
    "into one claim. In a passage, words like 'my brother' or 'his' refer to the "
    "person speaking or being described there, shown as (Name says). "
    "Describe characters only as the character list and passages do. "
    "If the notes don't answer the question, say the story hasn't said so yet. "
    "Answer in at most 4 sentences of plain prose, no lists, no headings."
)


def build_prompt(question: str, pos: Position, summaries: list[dict], sections: list[str],
                 cast: list[dict], excerpts: list[dict], recent: list[str],
                 labels: dict[int, str] | None = None) -> str:
    labels = labels or {}
    name = lambda n: labels.get(n) or f"Chapter {n}"  # noqa: E731
    here = name(pos.chapter)
    parts = [f"The listener is in {here}."]
    if summaries:
        parts.append("Earlier chapters:\n" + "\n".join(
            f"- {name(s['chapter'])}: {s['summary']}" for s in summaries))
    if sections:
        parts.append(f"So far in {here}:\n" + "\n".join(f"- {s}" for s in sections))
    words = set(keywords(question))
    named = [c for c in cast if words & {w.lower() for n in [c["name"], *c.get("aliases", [])]
                                         for w in n.split()}]
    # Everyone known so far, named ones first: grounds "who's who" answers in
    # the stored analysis instead of the model's guesses.
    listed = named + [c for c in cast if c not in named and c.get("role")]
    if listed:
        parts.append("Characters so far (from the chapters already heard):\n" + "\n".join(
            f"- {c['name']}"
            + (f" (also {', '.join(c['aliases'][:2])})" if c.get("aliases") else "")
            + f": {c.get('role') or 'no description yet'}" for c in listed[:CAST_IN_PROMPT]))
    if excerpts:
        parts.append("Passages:\n" + "\n\n".join(
            f"[{name(e['chapter_number'])}]\n{e['text']}" for e in excerpts))
    if recent:
        parts.append("What the listener just heard:\n" + "\n".join(
            p[:EXCERPT_CHARS] for p in recent))
    parts.append(f"Question: {question}")
    return "\n\n".join(parts)


async def ask(*, ai_db, d1, chat: Optional[ChatProvider], novel_id: str, user_id: str,
              pos: Position, question: str, history: list[dict],
              read_paragraphs: Callable[[str], Any], daily_limit: int) -> Answer:
    summaries, sections, cast = await story_so_far(ai_db, novel_id, pos)
    if not history:
        hit = glossary(question, cast)
        if hit:
            if hit.chapters:  # the book's name for the chapter, not the position
                n = hit.chapters[0]
                label = (await chapter_labels(d1, novel_id, [n]))[n]
                hit.answer = hit.answer.replace(f"First appears in chapter {n}.",
                                                f"First appears in {label}.")
            return hit
        key = cache_key(novel_id, pos, question)
        cached = await ai_db.query("SELECT answer FROM ai_answers WHERE key = ?", [key])
        if cached:
            data = json.loads(cached[0]["answer"])
            return Answer(data["answer"], "cache", data.get("chapters", []))
    if chat is None:
        raise ModelUnavailable("no chat model configured")

    day = budget.utc_day()
    used = await ai_db.query("SELECT asks FROM ai_quota WHERE user_id = ? AND day = ?",
                             [user_id, day])
    if used and int(used[0]["asks"]) >= daily_limit:
        raise QuotaExceeded()

    await ensure_index(ai_db, d1, novel_id, pos.chapter, read_paragraphs)
    hits = await retrieve(ai_db, novel_id, question, pos)
    excerpts = await passages(ai_db, d1, novel_id, hits, pos, read_paragraphs)
    recent = await recent_paragraphs(d1, novel_id, pos, read_paragraphs)
    labels = await chapter_labels(
        d1, novel_id, [pos.chapter, *(s["chapter"] for s in summaries),
                       *(e["chapter_number"] for e in excerpts)])
    messages: list[dict] = []
    for turn in history[-HISTORY_TURNS:]:
        messages += [{"role": "user", "content": turn["question"][:MAX_QUESTION_CHARS]},
                     {"role": "assistant", "content": turn["answer"][:1500]}]
    messages.append({"role": "user", "content": build_prompt(
        question, pos, summaries, sections, cast, excerpts, recent, labels)})
    try:
        text, usage = await chat.chat(SYSTEM, messages, ANSWER_MAX_TOKENS)
    except Exception as e:  # noqa: BLE001
        raise ModelUnavailable(str(e)) from e

    await budget.record(ai_db, usage)
    await ai_db.execute(
        "INSERT INTO ai_quota (user_id, day, asks) VALUES (?, ?, 1) "
        "ON CONFLICT(user_id, day) DO UPDATE SET asks = ai_quota.asks + 1", [user_id, day])
    chapters = sorted({e["chapter_number"] for e in excerpts}
                      | {s["chapter"] for s in summaries[-2:]}
                      | ({pos.chapter} if sections or recent else set()))
    answer = Answer(text, "model", chapters)
    if not history:
        await ai_db.execute(
            "INSERT OR REPLACE INTO ai_answers (key, answer) VALUES (?, ?)",
            [cache_key(novel_id, pos, question),
             json.dumps({"answer": text, "chapters": chapters}, ensure_ascii=False)])
    return answer
