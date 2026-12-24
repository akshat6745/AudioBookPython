"""Big-picture memory for long books: a summary pyramid and character
timelines, built during analysis (never at chat time) and read by Ask.

Levels, each a `story_nodes` row with the chapter range it covers:
  1 block  10 chapters, written from their chapter summaries
  2 arc    a part/volume of the book (it starts at a part-title chapter such as
           "PART TWO"), closed early at ~80,000 words and at most 50 chapters;
           written from its blocks' summaries
  3 saga   500 chapters, written from its arcs' summaries: the "story so far"
           layer of a very long web novel
Character timelines (`character_timeline`): per arc, one or two sentences on
how each of the arc's main characters changed in it, from the arc's summaries
and their facts; condensed per saga.

Boundaries depend only on the chapters themselves (numbers, part titles, word
counts): arcs start at 1, 51, 101, ..., at a part-title chapter, or after the
chapter that takes the arc past ARC_WORDS; blocks every 10 chapters from their arc's
start; sagas at 1, 501, 1001, ... (multiples of 50, so arcs never cross them).
A node is built once every chapter in it is analysed. The trailing node of a
book is never complete, which costs nothing: Ask only uses nodes that end
before the listener's chapter.

Spoiler safety: `cover()` and `timeline()` use only rows whose last chapter is
before the listener's chapter. The arc the listener is inside is covered by
its finished blocks (whole chapters, all before them) and chapter summaries,
never by its arc summary.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Optional

import structlog

from app.services.ai.insights import (
    _call_validated, _trim_words, known_cast)
from app.services.ai.jobs import PermanentJobError
from app.services.ai.provider import InvalidOutput

logger = structlog.get_logger()

ARCS_PROMPT_VERSION = 1
BLOCK, ARC, SAGA = 1, 2, 3
BLOCK_CHAPTERS = 10
ARC_CHAPTERS = 50
ARC_WORDS = 80_000        # a classic novel's arc is then ~16-25 chapters, a web novel's ~40-50
SAGA_CHAPTERS = 500
SUMMARY_WORDS = {BLOCK: 60, ARC: 80, SAGA: 120}
TIMELINE_CHARACTERS = 8   # main characters per arc / saga
TIMELINE_WORDS = 45
FACTS_PER_CHARACTER = 12  # facts sent per character when writing an arc's timeline

# "PART TWO", "Part I: Slave", "Book Three", "Volume 4 - The Gate". A title
# that also says "chapter" ("Volume 3, Chapter 12") is a chapter, not a part.
_NUM = r"(?:[ivxlcdm]+|\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
PART_TITLE = re.compile(rf"^\s*(?:part|book|volume|vol\.|act)\s+{_NUM}\b", re.I)


def is_part_title(title: Optional[str]) -> bool:
    return bool(title) and bool(PART_TITLE.match(title)) and not re.search(r"\bchapter\b", title, re.I)


# ── Boundaries ───────────────────────────────────────────────────────────────

def cell(chapter: int) -> tuple[int, int]:
    """The 50-chapter grid cell holding `chapter`; arcs never cross it."""
    start = ARC_CHAPTERS * ((chapter - 1) // ARC_CHAPTERS) + 1
    return start, start + ARC_CHAPTERS - 1


def arc_starts(rows: list[dict]) -> list[int]:
    """Where arcs start inside one 50-chapter cell (`rows`: its chapters, in
    order, with title and word_count): part-title chapters, and the chapter
    after one that takes the running arc past ARC_WORDS."""
    starts: list[int] = []
    words = 0
    for r in rows:
        n = int(r["chapter_number"])
        if is_part_title(r.get("title")):
            starts.append(n)
            words = 0
        elif words >= ARC_WORDS:
            starts.append(n)
            words = 0
        words += int(r.get("word_count") or 0)
    return starts


def arc_range(chapter: int, part_starts: list[int]) -> tuple[int, int]:
    """`part_starts`: arc starts inside the chapter's grid cell (`arc_starts`)."""
    a, b = cell(chapter)
    start = max([a] + [p for p in part_starts if a <= p <= chapter])
    end = min([b] + [p - 1 for p in part_starts if chapter < p <= b])
    return start, end


def block_range(chapter: int, arc: tuple[int, int]) -> tuple[int, int]:
    start = arc[0] + BLOCK_CHAPTERS * ((chapter - arc[0]) // BLOCK_CHAPTERS)
    return start, min(start + BLOCK_CHAPTERS - 1, arc[1])


def saga_range(chapter: int) -> tuple[int, int]:
    start = SAGA_CHAPTERS * ((chapter - 1) // SAGA_CHAPTERS) + 1
    return start, start + SAGA_CHAPTERS - 1


# ── Prompts and schemas ──────────────────────────────────────────────────────

def _summary_schema(level: int) -> dict:
    return {"type": "object",
            "properties": {"summary": {"type": "string", "maxLength": SUMMARY_WORDS[level] * 7}},
            "required": ["summary"]}


_SPAN = {BLOCK: "a stretch of chapters", ARC: "one part of the book", SAGA: "a long stretch of the book"}


def _summary_system(level: int) -> str:
    return (
        f"You write the summary of {_SPAN[level]} of a novel for an audiobook app, from the "
        "consecutive summaries given (oldest first). Reply with JSON only.\n"
        f"- summary: at most {SUMMARY_WORDS[level]} words, past tense: the main events and "
        "how the situation changed, naming the characters involved. Use only what the "
        "summaries say: never add events, names or explanations, and never hint at what "
        "comes later."
    )


def _timeline_schema(names: list[str]) -> dict:
    return {"type": "object", "properties": {"characters": {
        "type": "array", "maxItems": len(names), "items": {
            "type": "object",
            "properties": {"name": {"type": "string", "enum": names},
                           "change": {"type": "string", "maxLength": TIMELINE_WORDS * 7}},
            "required": ["name", "change"]}}},
        "required": ["characters"]}


TIMELINE_SYSTEM = (
    "You track how characters in a novel change, for an audiobook app. You get notes on "
    "one stretch of the story (oldest first) and facts about its main characters. "
    "Reply with JSON only.\n"
    f"- characters: for each listed character, change = one or two sentences, at most "
    f"{TIMELINE_WORDS} words, past tense: how they changed in THIS stretch (abilities, goals, "
    "beliefs, relationships, status) and what caused it, as prose, not a list of events. "
    "Use only the notes "
    "and facts given: never add events, names or explanations, and never hint at what "
    "comes later. Skip a character the notes say nothing about."
)

SAGA_TIMELINE_SYSTEM = (
    "You condense a character's changes over several consecutive parts of a novel "
    "(oldest first) for an audiobook app. Reply with JSON only.\n"
    f"- characters: for each listed character, change = one or two sentences, at most "
    f"{TIMELINE_WORDS} words, past tense, covering the whole stretch in order. Use only "
    "the lines given: never add events or names, and never hint at what comes later."
)


def trim_sentences(text: str, n: int) -> str:
    """At most about n words, cut after a whole sentence: a little over n is
    kept rather than ending mid-sentence ("... Yerin recovers, learns of…")."""
    words = text.split()
    if len(words) <= n:
        return text
    head = " ".join(words[:n])
    end = max(head.rfind(". "), head.rfind("! "), head.rfind("? "))
    if head.endswith((".", "!", "?")):
        return head
    if end > len(head) // 2:
        return head[:end + 1]
    return _trim_words(text, n)


def _validate_summary(level: int):
    def check(out: dict) -> str:
        s = out.get("summary")
        if not isinstance(s, str) or not s.strip():
            raise InvalidOutput("empty summary")
        return trim_sentences(s.strip(), SUMMARY_WORDS[level])
    return check


def _validate_timeline(names: list[str]):
    allowed = {n.lower(): n for n in names}

    def check(out: dict) -> dict[str, str]:
        rows = out.get("characters")
        if not isinstance(rows, list):
            raise InvalidOutput("no characters list")
        result: dict[str, str] = {}
        for r in rows:
            if not isinstance(r, dict):
                continue
            name = allowed.get(str(r.get("name", "")).strip().lower())
            text = r.get("change")
            if name and isinstance(text, str) and text.strip() and name not in result:
                result[name] = trim_sentences(text.strip(), TIMELINE_WORDS)
        return result
    return check


# ── Storage ──────────────────────────────────────────────────────────────────

@dataclass
class Node:
    level: int
    first: int
    last: int
    summary: str


async def _node(ai_db, novel_id: str, level: int, first: int) -> Optional[Node]:
    rows = await ai_db.query(
        "SELECT level, first_chapter, last_chapter, summary FROM story_nodes "
        "WHERE novel_id = ? AND level = ? AND first_chapter = ?", [novel_id, level, first])
    if not rows:
        return None
    r = rows[0]
    return Node(r["level"], r["first_chapter"], r["last_chapter"], r["summary"])


async def _store_node(rt, novel_id: str, level: int, rng: tuple[int, int], summary: str) -> None:
    await rt.ai_db.execute(
        "INSERT OR REPLACE INTO story_nodes (novel_id, level, first_chapter, last_chapter, "
        "summary, model, prompt_version) VALUES (?, ?, ?, ?, ?, ?, ?)",
        [novel_id, level, rng[0], rng[1], summary, _model(rt), ARCS_PROMPT_VERSION])


async def _store_timeline(rt, novel_id: str, level: int, rng: tuple[int, int],
                          lines: dict[str, str]) -> None:
    for name, text in lines.items():
        await rt.ai_db.execute(
            "INSERT OR REPLACE INTO character_timeline (novel_id, level, first_chapter, "
            "last_chapter, character, text, model, prompt_version) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [novel_id, level, rng[0], rng[1], name, text, _model(rt), ARCS_PROMPT_VERSION])


def _model(rt) -> str:
    return getattr(getattr(rt, "provider", None), "model", "") or ""


async def _chapter_rows(ai_db, novel_id: str, rng: tuple[int, int]) -> list[dict]:
    return await ai_db.query(
        "SELECT chapter_number, summary, characters, is_story FROM chapter_insights "
        "WHERE novel_id = ? AND chapter_number BETWEEN ? AND ? ORDER BY chapter_number",
        [novel_id, rng[0], rng[1]])


# ── Building (analysis side) ─────────────────────────────────────────────────

async def _cell_chapters(d1, novel_id: str, chapter: int) -> list[dict]:
    """Chapter numbers and titles in the chapter's 50-chapter cell (one small
    query: never the whole book)."""
    a, b = cell(chapter)
    return await d1.query(
        "SELECT chapter_number, title, word_count FROM chapters WHERE novel_id = ? "
        "AND chapter_number BETWEEN ? AND ? ORDER BY chapter_number", [novel_id, a, b])


async def _analysed(ai_db, novel_id: str, rng: tuple[int, int]) -> set[int]:
    """Chapters of the range that are done: analysed, or failed for good (a
    chapter the model can't analyse must not block its block and arc forever;
    the node is told without it, like a front-matter page)."""
    rows = await ai_db.query(
        "SELECT chapter_number FROM chapter_insights WHERE novel_id = ? "
        "AND chapter_number BETWEEN ? AND ?", [novel_id, rng[0], rng[1]])
    failed = await ai_db.query(
        "SELECT chapter_number FROM ai_jobs WHERE novel_id = ? AND status = 'failed' "
        "AND chapter_number BETWEEN ? AND ?", [novel_id, rng[0], rng[1]])
    return {int(r["chapter_number"]) for r in rows + failed}


def _complete(rng: tuple[int, int], existing: set[int], analysed: set[int]) -> bool:
    """Every chapter of the range that exists is analysed, and its last chapter exists
    (so a book's trailing, still-growing range is never built)."""
    inside = {n for n in existing if rng[0] <= n <= rng[1]}
    return rng[1] in existing and inside <= analysed


async def build_ready(rt, novel_id: str, chapter: int) -> list[tuple[int, int, int]]:
    """After `chapter` is analysed: build every block, arc and saga that is now
    complete and missing, for the nodes holding this chapter and the ones just
    before them (a node whose build failed is retried by the next chapter).
    Returns the (level, first, last) built."""
    built: list[tuple[int, int, int]] = []
    arc_start = arc_range(chapter, arc_starts(await _cell_chapters(rt.d1, novel_id, chapter)))[0]
    for ch in sorted({chapter, arc_start - 1} - {0}):
        rows = await _cell_chapters(rt.d1, novel_id, ch)
        existing = {int(r["chapter_number"]) for r in rows}
        arc = arc_range(ch, arc_starts(rows))
        analysed = await _analysed(rt.ai_db, novel_id, arc)
        blocks = sorted({block_range(n, arc) for n in range(arc[0], arc[1] + 1)})
        for blk in blocks:
            if (blk != arc and blk[0] <= ch and _complete(blk, existing, analysed)
                    and not await _node(rt.ai_db, novel_id, BLOCK, blk[0])):
                await _build_block(rt, novel_id, blk)
                built.append((BLOCK, *blk))
        if _complete(arc, existing, analysed) and not await _node(rt.ai_db, novel_id, ARC, arc[0]):
            if await _build_arc(rt, novel_id, arc, [b for b in blocks if b != arc]):
                built.append((ARC, *arc))
        saga = saga_range(ch)
        if ch >= cell(saga[1])[0] and not await _node(rt.ai_db, novel_id, SAGA, saga[0]):
            if await _build_saga(rt, novel_id, saga):
                built.append((SAGA, *saga))
    return built


async def _build_block(rt, novel_id: str, rng: tuple[int, int]) -> None:
    rows = [r for r in await _chapter_rows(rt.ai_db, novel_id, rng) if r["is_story"] and r["summary"]]
    summary = ""
    if rows:   # front matter only: an empty node marks it done
        text = "\n".join(f"Chapter {r['chapter_number']}: {r['summary']}" for r in rows)
        summary = await _call_validated(rt, _summary_system(BLOCK), text, _summary_schema(BLOCK),
                                        SUMMARY_WORDS[BLOCK] * 3, _validate_summary(BLOCK))
    await _store_node(rt, novel_id, BLOCK, rng, summary)


async def _build_arc(rt, novel_id: str, rng: tuple[int, int], blocks: list[tuple[int, int]]) -> bool:
    """The arc's summary from its blocks (or its chapters when it is one block),
    then its main characters' timeline lines. False while a block is missing."""
    rows = await _chapter_rows(rt.ai_db, novel_id, rng)
    if blocks:
        nodes = [await _node(rt.ai_db, novel_id, BLOCK, b[0]) for b in blocks]
        if any(n is None for n in nodes):
            return False
        notes = [(f"Chapters {n.first}-{n.last}", n.summary) for n in nodes if n.summary]
    else:
        notes = [(f"Chapter {r['chapter_number']}", r["summary"])
                 for r in rows if r["is_story"] and r["summary"]]
    summary = ""
    if notes:
        text = "\n".join(f"{label}: {s}" for label, s in notes)
        summary = await _call_validated(rt, _summary_system(ARC), text, _summary_schema(ARC),
                                        SUMMARY_WORDS[ARC] * 3, _validate_summary(ARC))
    if notes:
        await _build_arc_timeline(rt, novel_id, rng, rows, notes)
    # Last: the node marks the whole arc as done.
    await _store_node(rt, novel_id, ARC, rng, summary)
    return True


async def _build_arc_timeline(rt, novel_id: str, rng: tuple[int, int], rows: list[dict],
                              notes: list[tuple[str, str]]) -> None:
    # Canonical names from the whole cast so far, so one character keeps one
    # name across arcs; appearances and facts from this arc's chapters only.
    cast = await known_cast(rt.ai_db, novel_id, rng[1] + 1)
    keys = {}
    for c in cast:
        for n in [c["name"], *c.get("aliases", [])]:
            keys.setdefault(n.lower(), c["name"])
    seen: dict[str, set[int]] = {}
    facts: dict[str, list[str]] = {}
    for r in rows:
        try:
            chars = json.loads(r["characters"] or "[]")
        except ValueError:
            continue
        for c in chars:
            name = keys.get(str(c.get("name", "")).lower())
            if not name:
                continue
            seen.setdefault(name, set()).add(int(r["chapter_number"]))
            for f in c.get("facts") or []:
                if f not in facts.setdefault(name, []):
                    facts[name].append(f)
    need = 2 if len(rows) > 3 else 1
    main = sorted((n for n in seen if len(seen[n]) >= need),
                  key=lambda n: (-len(seen[n]), -len(facts.get(n, []))))[:TIMELINE_CHARACTERS]
    if not main:
        return
    text = ("Notes (oldest first):\n" + "\n".join(f"- {label}: {s}" for label, s in notes)
            + "\n\nMain characters and facts from this stretch:\n"
            + "\n".join(f"- {n}: " + ("; ".join(_spread(facts.get(n, []), FACTS_PER_CHARACTER))
                                      or "no facts recorded") for n in main))
    await _write_timeline(rt, novel_id, ARC, rng, TIMELINE_SYSTEM, text, main)


async def _write_timeline(rt, novel_id: str, level: int, rng: tuple[int, int], system: str,
                          text: str, main: list[str]) -> None:
    """An outage is passed on, so the next chapter tries again. Unusable answers
    are not: the summary would be lost and every chapter would pay for them."""
    try:
        lines = await _call_validated(rt, system, text, _timeline_schema(main),
                                      TIMELINE_WORDS * 2 * len(main) + 100, _validate_timeline(main))
    except PermanentJobError as e:
        logger.warning("no character timeline", novel=novel_id, chapters=rng, error=str(e))
        return
    await _store_timeline(rt, novel_id, level, rng, lines)


def _spread(items: list[str], n: int) -> list[str]:
    """At most n items, evenly spread over the list (keeps early and late facts)."""
    if len(items) <= n:
        return items
    step = len(items) / n
    return [items[int(i * step)] for i in range(n)]


async def _build_saga(rt, novel_id: str, rng: tuple[int, int]) -> bool:
    arcs = await rt.ai_db.query(
        "SELECT first_chapter, last_chapter, summary FROM story_nodes WHERE novel_id = ? "
        "AND level = ? AND first_chapter BETWEEN ? AND ? ORDER BY first_chapter",
        [novel_id, ARC, rng[0], rng[1]])
    # Complete only when the arcs tile the whole saga.
    nxt = rng[0]
    for a in arcs:
        if int(a["first_chapter"]) != nxt:
            return False
        nxt = int(a["last_chapter"]) + 1
    if nxt != rng[1] + 1:
        return False
    notes = [a for a in arcs if a["summary"]]
    summary = ""
    if notes:
        text = "\n".join(f"Chapters {a['first_chapter']}-{a['last_chapter']}: {a['summary']}"
                         for a in notes)
        summary = await _call_validated(rt, _summary_system(SAGA), text, _summary_schema(SAGA),
                                        SUMMARY_WORDS[SAGA] * 3, _validate_summary(SAGA))
    lines = await rt.ai_db.query(
        "SELECT first_chapter, last_chapter, character, text FROM character_timeline "
        "WHERE novel_id = ? AND level = ? AND first_chapter BETWEEN ? AND ? "
        "ORDER BY first_chapter", [novel_id, ARC, rng[0], rng[1]])
    by_char: dict[str, list[str]] = {}
    for ln in lines:
        by_char.setdefault(ln["character"], []).append(
            f"Chapters {ln['first_chapter']}-{ln['last_chapter']}: {ln['text']}")
    main = sorted((c for c in by_char if len(by_char[c]) >= 2),
                  key=lambda c: -len(by_char[c]))[:TIMELINE_CHARACTERS]
    if main:
        text = "\n\n".join(f"{c}:\n" + "\n".join(f"- {x}" for x in by_char[c]) for c in main)
        await _write_timeline(rt, novel_id, SAGA, rng, SAGA_TIMELINE_SYSTEM, text, main)
    await _store_node(rt, novel_id, SAGA, rng, summary)   # last, as for an arc
    return True


# ── Reading (Ask side) ───────────────────────────────────────────────────────

MAX_COVER_CHAPTERS = 9    # chapter summaries after the last finished block


async def forget_ending_at(ai_db, novel_id: str, chapter: int) -> None:
    """A re-analysed chapter: drop the nodes and timeline lines that end at it,
    so build_ready rebuilds them from the new summaries. Nodes ending later
    keep their summary until their own last chapter is re-analysed: a
    re-analysis pass, in order, rebuilds each node once (not once per chapter)."""
    for table in ("story_nodes", "character_timeline"):
        await ai_db.execute(f"DELETE FROM {table} WHERE novel_id = ? AND last_chapter = ?",
                            [novel_id, chapter])


async def cover(ai_db, novel_id: str, before: int, min_level: int = BLOCK,
                budget_words: int = 0) -> list[dict]:
    """The story before chapter `before`, oldest first, each stretch told by the
    coarsest stored summary that ends before it: sagas, then arcs, then blocks
    (levels below `min_level` are skipped), then chapter summaries for the rest
    (at most the MAX_COVER_CHAPTERS most recent). Then, while the total stays
    within `budget_words`, the most recent stretches are told in finer detail
    (an arc by its blocks, a block by its chapters): a short book gets every
    chapter summary, a 3,000-chapter one the pyramid. Items: {level, first,
    last, summary}; level 0 is one chapter. Nothing ends at or after `before`."""
    rows = await ai_db.query(
        "SELECT level, first_chapter, last_chapter, summary FROM story_nodes "
        "WHERE novel_id = ? AND last_chapter < ? AND level >= ? ORDER BY first_chapter, level DESC",
        [novel_id, before, min_level])
    best: dict[int, dict] = {}
    for r in rows:   # coarsest node starting at each chapter
        f = int(r["first_chapter"])
        if f not in best or int(r["level"]) > best[f]["level"]:
            best[f] = {"level": int(r["level"]), "first": f, "last": int(r["last_chapter"]),
                       "summary": r["summary"]}
    items: list[dict] = []
    need: list[int] = []
    ch = 1
    while ch < before:
        node = best.get(ch)
        if node:
            if node["summary"]:
                items.append(node)
            ch = node["last"] + 1
        else:
            need.append(ch)
            items.append({"level": 0, "first": ch, "last": ch, "summary": None})
            ch += 1
    keep = set(need[-MAX_COVER_CHAPTERS:])
    items = [i for i in items if i["level"] or i["first"] in keep]
    if keep:
        text = await _chapter_summaries(ai_db, novel_id, sorted(keep))
        items = [{**i, "summary": text.get(i["first"])} if i["level"] == 0 else i for i in items]
    items = [i for i in items if i["summary"]]
    if budget_words:
        items = await _refine(ai_db, novel_id, items, rows, budget_words)
    return items


async def _chapter_summaries(ai_db, novel_id: str, numbers: list[int]) -> dict[int, str]:
    if not numbers:
        return {}
    marks = ",".join("?" * len(numbers))
    got = await ai_db.query(
        f"SELECT chapter_number, summary, is_story FROM chapter_insights WHERE novel_id = ? "
        f"AND chapter_number IN ({marks})", [novel_id, *numbers])
    return {int(r["chapter_number"]): r["summary"] for r in got if r["is_story"] and r["summary"]}


async def _refine(ai_db, novel_id: str, items: list[dict], rows: list[dict],
                  budget: int) -> list[dict]:
    """Replace stretches by their finer parts, most recent first, while the
    total fits `budget` words. Every part lies inside its stretch, so nothing
    new comes from later in the book."""
    nodes = [{"level": int(r["level"]), "first": int(r["first_chapter"]),
              "last": int(r["last_chapter"]), "summary": r["summary"]} for r in rows]

    async def parts(item: dict) -> Optional[list[dict]]:
        finer = [n for n in nodes if n["level"] == item["level"] - 1
                 and item["first"] <= n["first"] and n["last"] <= item["last"]]
        if finer and item["level"] > BLOCK:
            finer.sort(key=lambda n: n["first"])
            nxt = item["first"]
            for n in finer:            # they must tile the stretch
                if n["first"] != nxt:
                    return None
                nxt = n["last"] + 1
            return [n for n in finer if n["summary"]] if nxt == item["last"] + 1 else None
        if item["level"] == ARC and not finer and item["last"] - item["first"] >= BLOCK_CHAPTERS:
            return None                # a multi-block arc whose blocks are missing
        if item["level"] in (BLOCK, ARC):
            text = await _chapter_summaries(ai_db, novel_id,
                                            list(range(item["first"], item["last"] + 1)))
            return [{"level": 0, "first": n, "last": n, "summary": t} for n, t in sorted(text.items())]
        return None

    total = words(items)
    changed = True
    while changed:
        changed = False
        for k in range(len(items) - 1, -1, -1):
            item = items[k]
            if item["level"] == 0:
                continue
            finer = await parts(item)
            if not finer:
                continue
            extra = words(finer) - len(str(item["summary"]).split())
            if total + extra <= budget:
                items = items[:k] + finer + items[k + 1:]
                total += extra
                changed = True
                break
    return items


async def timeline(ai_db, novel_id: str, names: list[str], before: int) -> list[dict]:
    """A character's timeline lines (any of `names`: name and aliases) that end
    before chapter `before`, oldest first, saga lines replacing the arc lines
    they condense. Items: {level, first, last, text}."""
    if not names:
        return []
    rows = await ai_db.query(
        "SELECT level, first_chapter, last_chapter, character, text FROM character_timeline "
        "WHERE novel_id = ? AND last_chapter < ? ORDER BY first_chapter, level DESC",
        [novel_id, before])
    wanted = {n.lower() for n in names}   # not in SQL: its lower() leaves É as it is
    out: list[dict] = []
    covered = 0
    for r in rows:
        if r["character"].lower() not in wanted:
            continue
        first, last = int(r["first_chapter"]), int(r["last_chapter"])
        if first <= covered:
            continue   # inside a saga line already taken
        out.append({"level": int(r["level"]), "first": first, "last": last, "text": r["text"]})
        covered = last
    return out


def words(items: list[dict], key: str = "summary") -> int:
    return sum(len(str(i.get(key) or "").split()) for i in items)


