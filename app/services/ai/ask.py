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
import bisect
import hashlib
from array import array
import json
import re
import time
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import structlog

from app.core.settings import settings
from app.services.ai import arcs, budget
from app.services.ai.insights import (ITALIC_LABEL, hindi_stem, italic_set,  # noqa: F401
                                      mark_italic, merge_characters)
from app.services.ai.insights import _HINDI as HINDI_WORD
from app.services.ai.insights import _hindi_name_words as hindi_name_words
from app.services.ai.provider import ChatProvider, RateLimited

logger = structlog.get_logger()

# Only the most recent chapters are indexed for search; older ones are still
# covered by their summaries. Keeps the first question on a long web novel fast.
INDEX_CHAPTERS = 80
FTS_ROWS_PER_INSERT = 20  # 5 params each: D1 allows 100 bound params per query
RETRIEVE = 4  # passages of ~CHUNK_WORDS words (6 -> 4, 2026-12-15: same eval score, ~23% fewer tokens)
CHUNK_WORDS = 150
CHUNK_MAX_WORDS = 300
PASSAGE_BEFORE = 1  # passages of context sent before each matched one
CANDIDATES = 15  # per ranking, before fusing
NOTES = 4  # section summaries shown as "relevant notes"
RRF_K = 60
MAX_PER_CHAPTER = 2
# The chapter being heard gets more room: questions are often about it
# ("What happened to blind Pew?" was answered from the 3rd passage).
MAX_CURRENT_CHAPTER = 4
RECENCY = 0.3  # up to +30% score for the current chapter, scaled by position
EMBED_BATCH = 32
EMBED_CHARS = 1200
# Qwen3-Embedding expects an instruction on queries (not on passages).
QUERY_PREFIX = ("Instruct: Given a question about a novel, retrieve passages that "
                "answer it\nQuery: ")
EXCERPT_CHARS = 600
RECENT_WORDS = 500
CAST_IN_PROMPT = 10
FACTS_PER_CHARACTER = 4
NAMED_FACTS = 12
SUMMARY_CHAPTERS = 5
HISTORY_TURNS = 3
ANSWER_MAX_TOKENS = 2500  # a safety stop, not a length: Haiku 5.5 answers measured 300-2100 tokens (~1.7/char)
MAX_QUESTION_CHARS = 300
# Big-picture questions ("Sunny's whole development", "the story so far"):
# answered from the summary pyramid and character timelines (arcs.py), with
# a few passages, in about the same packet size as a normal question.
BIG_PASSAGES = 3
BIG_RECENT_WORDS = 300
BIG_CAST = 6
BIG_FACTS = 8
BIG_ANSWER_MAX_TOKENS = 4000  # recaps measured up to ~3600
BIG_STORY_WORDS = 1800      # story summaries in the packet: finer detail while it fits
BIG_SINCE_WORDS = 900       # ... after a character's timeline

_BIG_PICTURE = re.compile(
    r"\b(develop(ment|ed)?|journey|character arc|grow(n|th)|grew|evolv(e|ed|ing)|evolution"
    r"|so far|until now|up to now|whole story|entire|over the course|throughout|over time"
    r"|everything (about|we know|that has happened)|all (about|we know)|recap|summar(y|i[sz]e)"
    r"|catch me up|what (has|have) happened|backstory"
    r"|how (has|have|did) [\w'’ ]{1,40}? (changed?|grown|developed|evolved|become))\b", re.I)


# "What just happened?": the current scene, or how the last chapter ended when
# this one has barely started.
_JUST_HAPPENED = re.compile(
    r"\bwhat (just happened|happened just now|happened right now|is happening|is going on)\b"
    r"|\bwhat['’]s (just happened|happening|going on)\b", re.I)
JUST_STARTED_WORDS = 150    # fewer words heard than this = the chapter has just started
PREVIOUS_END_WORDS = 350
SCENE_RULE = (
    "The question is about the current scene only: say what has just happened in the lines "
    "the listener just heard, latest events last, with at most one sentence on how it came "
    "about. Don't retell earlier chapters.")
START_RULE = (
    "The listener has only just started this chapter: say first how the previous chapter "
    "ended, using its closing lines, then what has begun in this one. Don't retell anything "
    "earlier, and don't add that the rest isn't known yet.")


# The same two kinds of question in Hindi (no \b: it breaks at vowel signs).
_BIG_PICTURE_HI = re.compile(r"अब तक|अभी तक|पूरी (?:कहानी|कथा)|सारांश|संक्षेप|शुरू से|के बारे में सब")
_JUST_HAPPENED_HI = re.compile(r"अभी[ -]?अभी|अभी क्या (?:हुआ|हो)|क्या हो रहा है|क्या चल रहा है")


def is_big_picture(question: str) -> bool:
    """A whole-story question, answered from arcs and timelines rather than a
    handful of searched passages."""
    return bool(_BIG_PICTURE.search(question) or _BIG_PICTURE_HI.search(question))


def is_just_happened(question: str) -> bool:
    return bool(_JUST_HAPPENED.search(question) or _JUST_HAPPENED_HI.search(question))

_STOP = set("""
a an the and or but if then so of to in on at by for with from about into over after
before is are was were be been being am do does did done have has had having i me my
we our you your he him his she her it its they them their this that these those what
which who whom whose why how when where there here not no yes can could would should
will shall may might must just also very really tell know think happen happened
happening story book chapter chapters going go goes went get got say said says
more much some any all characters character people person someone anyone thing things
actually kind sort type mean means explain describe remind
""".split())

_STOP_HI = set("""
कौन क्या क्यों अब अभी कैसे कैसा कैसी कब कहाँ कहां किस किसे किसने किसका किसकी किसके किसको किन
है हैं था थी थे हुआ हुई हुए हो होता होती होते होगा गया गयी गई गये गए रहा रही रहे
कर करके करने करना किया किये किए की का के को से में पर ने तक भी ही तो और या एक यह वह ये वे
इस उस इन उन इसका उसका उसकी उसके उनका उनकी उनके इसके अपने अपनी अपना मुझे मैं हम तुम आप नहीं न
लिये लिए बारे साथ बाद पहले फिर जब तब कोई कुछ सब बताओ बताइए बताइये बता कहानी कथा अध्याय
""".split())

_GLOSSARY = re.compile(
    r"^\s*(?:who|what)(?:'s|\s+(?:is|are|was|were))\s+(?:the\s+|a\s+|an\s+)?(.+?)\s*[?.!]*\s*$",
    re.I)
_GLOSSARY_HI = re.compile(r"^\s*(.+?)\s+(?:कौन|क्या)\s+(?:है|हैं|था|थी|थे|थीं)\s*[?।.!]*\s*$")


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


class Busy(ModelUnavailable):
    """Too many questions this minute, all users together."""


class DailyAllowanceUsedUp(ModelUnavailable):
    """The model's own daily limit is reached, for everyone."""


class AskingTooFast(Exception):
    """This user's questions a minute."""


class BudgetUsedUp(ModelUnavailable):
    """The app's AI allowance for the day/month is spent (all users together)."""


def _hindi_key(word: str) -> str:
    """A Hindi word as the search index holds it: without the endings printed on
    it (श्रीरामके -> राम), in letters the index keeps whole. SQLite's tokenizer
    splits Devanagari at every vowel sign, so its letters are moved to a block
    where each one is a plain letter."""
    return "".join(chr(ord(c) + 0xA300) for c in hindi_stem(word))


def index_text(text: str) -> str:
    """Text as it is indexed and searched. English is unchanged."""
    return HINDI_WORD.sub(lambda m: _hindi_key(m.group()), text)


def keywords(question: str) -> list[str]:
    words = re.findall(rf"[A-Za-z][A-Za-z'’-]+|{HINDI_WORD.pattern}", question)
    out: list[str] = []
    for w in words:
        if HINDI_WORD.match(w):
            k = _hindi_key(w)
            if w not in _STOP_HI and len(k) > 1 and k not in out:
                out.append(k)
            continue
        # "Kelsier's" -> "kelsier": possessives must match the name.
        k = re.sub(r"['’]s$", "", w.lower()).strip("'’-")
        if len(k) > 2 and k not in _STOP and k not in out:
            out.append(k)
    return out[:12]


def fts_query(question: str) -> Optional[str]:
    words = keywords(question)
    return " OR ".join(f'"{w}"' for w in words) if words else None


def normalise(question: str) -> str:
    """Letters and digits of any script: keeping only a-z would make every
    Hindi question the same one, answered with the first one's saved answer."""
    return " ".join("".join(
        c if c.isalnum() or unicodedata.category(c)[0] == "M" else " "
        for c in question.lower()).split())


def answerer(chat) -> str:
    """Which model answers ("provider/model"), so switching models doesn't serve
    the previous model's cached answers."""
    return f"{getattr(chat, 'name', '')}/{getattr(chat, 'model', '')}" if chat else ""


# Raise when the prompt or the sources change, so saved answers are made again.
ANSWER_VERSION = 2


def cache_key(novel_id: str, pos: Position, question: str, model: str = "") -> str:
    raw = f"{ANSWER_VERSION}|{novel_id}|{pos.chapter}|{pos.paragraph}|{normalise(question)}"
    if model:
        raw += f"|{model}"
    # Prefixed with the book, so deleting it can clear its answers.
    return f"{novel_id}:{hashlib.sha256(raw.encode()).hexdigest()}"


# ── Index ─────────────────────────────────────────────────────────────────────

def chunk_ranges(paragraphs: list[str]) -> list[tuple[int, int]]:
    """Consecutive paragraph ranges (start, end inclusive) of about
    CHUNK_WORDS words: the unit of search. Single paragraphs are too small
    (keyword ranking favours one-line "Breeze shrugged." and a lone line loses
    who is speaking); a few paragraphs keep the scene together."""
    chunks: list[tuple[int, int]] = []
    start, size, last = None, 0, -1
    for i, p in enumerate(paragraphs):
        if not p or not p.strip():
            continue
        w = len(p.split())
        if start is not None and size + w > CHUNK_MAX_WORDS and size >= CHUNK_WORDS // 3:
            chunks.append((start, last))
            start, size = None, 0
        if start is None:
            start = i
        size += w
        last = i
        if size >= CHUNK_WORDS:
            chunks.append((start, i))
            start, size = None, 0
    if start is not None:
        chunks.append((start, last))
    return chunks


async def ensure_index(ai_db, d1, novel_id: str, upto_chapter: int,
                       read_paragraphs: Callable[[str], Any], embed=None) -> None:
    """Index chapters (upto - INDEX_CHAPTERS, upto] that aren't yet: keyword
    index always, embeddings when an embedding model is configured."""
    lo = max(1, upto_chapter - INDEX_CHAPTERS + 1)
    kinds = ["fts"] + ([embed.model] if embed is not None else [])
    done = {(r["chapter_number"], r["kind"]) for r in await ai_db.query(
        "SELECT chapter_number, kind FROM chunk_done WHERE novel_id = ? "
        "AND chapter_number BETWEEN ? AND ?", [novel_id, lo, upto_chapter])}
    missing = [n for n in range(lo, upto_chapter + 1) if any((n, k) not in done for k in kinds)]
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
        chunks = [(a, b, "\n".join(p.strip() for p in paragraphs[a:b + 1] if p.strip()))
                  for a, b in chunk_ranges(paragraphs)]
        if (n, "fts") not in done:
            await ai_db.execute("DELETE FROM chunk_fts WHERE novel_id = ? AND chapter_number = ?",
                                [novel_id, n])
            for k in range(0, len(chunks), FTS_ROWS_PER_INSERT):
                part = chunks[k:k + FTS_ROWS_PER_INSERT]
                await ai_db.execute(
                    "INSERT INTO chunk_fts (novel_id, chapter_number, start_index, end_index, text) "
                    "VALUES " + ", ".join(["(?, ?, ?, ?, ?)"] * len(part)),
                    [v for a, b, t in part for v in (novel_id, n, a, b, index_text(t))])
            await ai_db.execute("INSERT OR REPLACE INTO chunk_done VALUES (?, ?, 'fts')", [novel_id, n])
        if embed is not None and (n, embed.model) not in done:
            await ai_db.execute("DELETE FROM chunk_vec WHERE novel_id = ? AND chapter_number = ?",
                                [novel_id, n])
            for k in range(0, len(chunks), EMBED_BATCH):
                part = chunks[k:k + EMBED_BATCH]
                vecs = await embed.embed([t[:EMBED_CHARS] for _, _, t in part])
                for (a, b, _), v in zip(part, vecs):
                    await ai_db.execute(
                        "INSERT INTO chunk_vec (novel_id, chapter_number, start_index, end_index, vec) "
                        "VALUES (?, ?, ?, ?, ?)", [novel_id, n, a, b, array("f", v).tobytes()])
            await ai_db.execute("INSERT OR REPLACE INTO chunk_done VALUES (?, ?, ?)",
                                [novel_id, n, embed.model])


# Strictly before the position: whole earlier chapters, and passages of the
# current chapter that end at or before the paragraph being heard (the rest
# of what was just heard comes in through recent_paragraphs).
_BEFORE = "AND (chapter_number < ? OR (chapter_number = ? AND end_index <= ?))"


async def _fts(ai_db, novel_id: str, match: str, pos: Position, limit: int) -> list[dict]:
    try:
        return await ai_db.query(
            "SELECT chapter_number, start_index, end_index FROM chunk_fts "
            "WHERE chunk_fts MATCH ? AND novel_id = ? " + _BEFORE
            + " ORDER BY bm25(chunk_fts) LIMIT ?",
            [match, novel_id, pos.chapter, pos.chapter, pos.paragraph, limit])
    except Exception:  # noqa: BLE001 - a malformed MATCH must not fail the ask
        return []


async def _nearest(ai_db, embed, novel_id: str, query: str, pos: Position,
                   limit: int) -> list[dict]:
    try:
        q = (await embed.embed([QUERY_PREFIX + query]))[0]
    except Exception:  # noqa: BLE001 - fall back to keyword search
        return []
    rows = await ai_db.query(
        "SELECT chapter_number, start_index, end_index, vec FROM chunk_vec WHERE novel_id = ? "
        + _BEFORE, [novel_id, pos.chapter, pos.chapter, pos.paragraph])
    scored = []
    for r in rows:
        v = array("f")
        v.frombytes(r["vec"])
        scored.append((sum(a * b for a, b in zip(q, v)), r))
    scored.sort(key=lambda x: -x[0])
    return [{k: r[k] for k in ("chapter_number", "start_index", "end_index")}
            for _, r in scored[:limit]]


def _fuse(rankings: list[tuple[float, list[dict]]], limit: int,
          current_chapter: int | None = None, current_paragraph: int | None = None) -> list[dict]:
    """Weighted reciprocal rank fusion: a passage ranked well by several
    searches wins. Search by meaning gets as much weight as all keyword
    searches together, so several keyword lists can't outvote it."""
    score: dict[tuple, float] = {}
    row: dict[tuple, dict] = {}
    for weight, ranking in rankings:
        for rank, r in enumerate(ranking):
            key = (r["chapter_number"], int(r["start_index"]))
            score[key] = score.get(key, 0.0) + weight / (RRF_K + rank)
            row.setdefault(key, r)
    # Mild preference for recent chapters: when several chapters match about
    # equally, the reader usually means the current situation ("the crew" at
    # chapter 10 is Kelsier's crew, not Camon's old one).
    if current_chapter:
        for k in score:
            score[k] *= 1.0 + RECENCY * k[0] / current_chapter
            # Within the chapter being heard, later passages are the current
            # state of things ("What happened to blind Pew?": he dies late in it).
            if k[0] == current_chapter and current_paragraph:
                score[k] *= 1.0 + RECENCY * min(1.0, k[1] / current_paragraph)
    # Spread the evidence: at most MAX_PER_CHAPTER passages from one chapter,
    # or a chapter where a name is everywhere crowds out the one that answers.
    best, per_chapter = [], {}
    for k in sorted(score, key=lambda k: -score[k]):
        cap = MAX_CURRENT_CHAPTER if k[0] == current_chapter else MAX_PER_CHAPTER
        if per_chapter.get(k[0], 0) < cap:
            best.append(k)
            per_chapter[k[0]] = per_chapter.get(k[0], 0) + 1
        if len(best) >= limit:
            break
    return [row[k] for k in best]


async def retrieve(ai_db, novel_id: str, question: str, pos: Position,
                   embed=None, cast: list[dict] | None = None,
                   notes: list[dict] | None = None,
                   skip_chapters: frozenset | set = frozenset()) -> list[dict]:
    """Best passages before the asker's position: keyword search (all words,
    then any word), passages naming the characters asked about, and search by
    meaning when an embedding model is configured, fused."""
    words = keywords(question)
    keyword_lists: list[list[dict]] = []
    rare_lists: list[list[dict]] = []
    if words:
        if len(words) > 1:
            keyword_lists.append(await _fts(
                ai_db, novel_id, " AND ".join(f'"{w}"' for w in words), pos, CANDIDATES))
        keyword_lists.append(await _fts(
            ai_db, novel_id, " OR ".join(f'"{w}"' for w in words), pos, CANDIDATES))
        # Capitalised terms ("Survivor", "Eleventh Metal") on their own: rare
        # words that the all-words search loses to "call" or "why".
        terms = terms_in(question)[:3]
        for term in terms:
            keyword_lists.append(await _fts(ai_db, novel_id, f'"{term}"', pos, CANDIDATES))
        # Rare words ("earring") the same way, whatever their case: a word few
        # passages contain is the question's real subject, and the all-words
        # and any-word searches bury it under common ones. The two rarest
        # together catch a passage that names both ("mother" + "kill").
        rare = await rare_words(ai_db, novel_id, [w for w in words if w not in terms], pos)
        for w in rare[:RARE_ALONE]:
            rare_lists.append(await _fts_exact(ai_db, novel_id, [w], pos))
        if len(rare) >= 2:
            rare_lists.append(await _fts_exact(ai_db, novel_id, rare[:2], pos))
        for c in named_in(question, cast or [])[:3]:
            names = [index_text(n) for n in [c["name"], *c.get("aliases", [])] if n]
            name_words = {x.lower() for n in names for x in n.split()}
            others = [w for w in words if w not in name_words]
            match = "(" + " OR ".join(f'"{n}"' for n in names) + ")"
            if others:
                match += " AND (" + " OR ".join(f'"{w}"' for w in others) + ")"
            keyword_lists.append(await _fts(ai_db, novel_id, match, pos, CANDIDATES))
    keyword_lists = [k for k in keyword_lists if k]
    rankings = [(1.0, k) for k in keyword_lists]
    # A rare word is the question's subject: its passages outrank the rest,
    # so the per-chapter cap keeps them ("earring" lost to two other ch. 7 hits).
    rankings += [(RARE_WEIGHT, k) for k in rare_lists if k]
    if embed is not None:
        near = await _nearest(ai_db, embed, novel_id, question, pos, 4 * CANDIDATES)
        if near:
            rankings.append((float(max(1, len(keyword_lists))), near[:CANDIDATES]))
        # The analysis's notes match plain questions better than dialect or old
        # prose does: passages inside the best-matching sections, best first.
        if notes:
            inside = [r for r in near if any(
                n["chapter_number"] == r["chapter_number"]
                and n["start_index"] <= int(r["start_index"]) <= n["end_index"] for n in notes)]
            if inside:
                rankings.append((float(max(1, len(keyword_lists))), inside))
    if skip_chapters:
        rankings = [(w, [h for h in k if h["chapter_number"] not in skip_chapters])
                    for w, k in rankings]
    return _fuse(rankings, RETRIEVE, pos.chapter, pos.paragraph)


async def outside_story(ai_db, novel_id: str) -> set[int]:
    """Chapters the analysis marked as not part of the story: contents, title
    pages, licences."""
    return {int(r["chapter_number"]) for r in await ai_db.query(
        "SELECT chapter_number FROM chapter_insights WHERE novel_id = ? AND is_story = 0",
        [novel_id])}


RARE_MAX_PASSAGES = 8   # a word in at most this many passages counts as rare
RARE_ALONE = 2
RARE_WEIGHT = 2.0


async def _fts_exact(ai_db, novel_id: str, words: list[str], pos: Position) -> list[dict]:
    """Passages with all `words`, those holding each word as written first:
    the porter stemmer also matches "earring" to "ear"."""
    match = " AND ".join(f'"{w}"' for w in words)
    try:
        rows = await ai_db.query(
            "SELECT chapter_number, start_index, end_index, text FROM chunk_fts "
            "WHERE chunk_fts MATCH ? AND novel_id = ? " + _BEFORE
            + " ORDER BY bm25(chunk_fts) LIMIT ?",
            [match, novel_id, pos.chapter, pos.chapter, pos.paragraph, CANDIDATES])
    except Exception:  # noqa: BLE001 - a malformed MATCH must not fail the ask
        return []
    exact = [r for r in rows
             if all(re.search(rf"\b{re.escape(w)}", (r.get("text") or "").lower()) for w in words)]
    rest = [r for r in rows if r not in exact]
    return [{k: r[k] for k in ("chapter_number", "start_index", "end_index")} for r in exact + rest]


async def rare_words(ai_db, novel_id: str, words: list[str], pos: Position) -> list[str]:
    """The question's words found in 1..RARE_MAX_PASSAGES passages before the
    position, rarest first (each count is one FTS query on the local AI db)."""
    counted = []
    for w in words:
        try:
            rows = await ai_db.query(
                "SELECT COUNT(*) AS n FROM chunk_fts WHERE chunk_fts MATCH ? AND novel_id = ? "
                + _BEFORE, [f'"{w}"', novel_id, pos.chapter, pos.chapter, pos.paragraph])
        except Exception:  # noqa: BLE001 - a malformed MATCH must not fail the ask
            continue
        n = int(rows[0]["n"]) if rows else 0
        if 0 < n <= RARE_MAX_PASSAGES:
            counted.append((n, w))
    return [w for _, w in sorted(counted)]


def terms_in(question: str) -> list[str]:
    """Capitalised words after the first word (names, titles, invented terms)."""
    out: list[str] = []
    for w in re.findall(r"[A-Za-z][A-Za-z'’-]+", question)[1:]:
        k = re.sub(r"['’]s$", "", w)
        if k[:1].isupper() and k.lower() not in _STOP and len(k) > 2 and k.lower() not in out:
            out.append(k.lower())
    return out


async def ensure_notes(ai_db, embed, novel_id: str, pos: Position) -> None:
    """Embed the section summaries of analysed chapters up to the position
    that aren't yet (they change only when a chapter is re-analysed)."""
    rows = await ai_db.query(
        "SELECT ci.chapter_number, ci.sections FROM chapter_insights ci WHERE ci.novel_id = ? "
        "AND ci.chapter_number <= ? AND ci.is_story = 1 AND NOT EXISTS (SELECT 1 FROM note_vec n "
        "WHERE n.novel_id = ci.novel_id AND n.chapter_number = ci.chapter_number AND n.model = ?)",
        [novel_id, pos.chapter, embed.model])
    todo = []
    for r in rows:
        try:
            sections = json.loads(r["sections"] or "[]")
        except ValueError:
            continue
        start = 0
        for sec in sections:
            end = int(sec["end"])
            todo.append((r["chapter_number"], start, end, sec["summary"]))
            start = end + 1
    for k in range(0, len(todo), EMBED_BATCH):
        part = todo[k:k + EMBED_BATCH]
        vecs = await embed.embed([t for *_, t in part])
        for (ch, a, b, t), v in zip(part, vecs):
            await ai_db.execute(
                "INSERT OR REPLACE INTO note_vec (novel_id, chapter_number, start_index, end_index, "
                "model, text, vec) VALUES (?, ?, ?, ?, ?, ?, ?)",
                [novel_id, ch, a, b, embed.model, t, array("f", v).tobytes()])


async def relevant_notes(ai_db, embed, novel_id: str, question: str, pos: Position,
                         limit: int = NOTES) -> list[dict]:
    """Section summaries closest in meaning to the question, from sections
    that ended before the asker's paragraph."""
    try:
        await ensure_notes(ai_db, embed, novel_id, pos)
        q = (await embed.embed([QUERY_PREFIX + question]))[0]
    except Exception:  # noqa: BLE001 - notes are an extra
        return []
    rows = await ai_db.query(
        "SELECT chapter_number, start_index, end_index, text, vec FROM note_vec WHERE novel_id = ? "
        "AND model = ? AND (chapter_number < ? OR (chapter_number = ? AND end_index < ?))",
        [novel_id, embed.model, pos.chapter, pos.chapter, pos.paragraph])
    scored = []
    for r in rows:
        v = array("f")
        v.frombytes(r["vec"])
        scored.append((sum(a * b for a, b in zip(q, v)), r))
    # Same mild recency preference as the passages.
    scored = [(sim * (1.0 + RECENCY * r["chapter_number"] / max(1, pos.chapter)), r)
              for sim, r in scored]
    scored.sort(key=lambda x: -x[0])
    return [{k: r[k] for k in ("chapter_number", "start_index", "end_index", "text")}
            for _, r in scored[:limit]]


def named_in(question: str, cast: list[dict]) -> list[dict]:
    """Characters the question names (by any word of their name or alias)."""
    words = set(keywords(question))
    return [c for c in cast if words & {k for n in [c["name"], *c.get("aliases", [])]
                                         for k in _name_keys(n)}]


def _name_keys(name: str) -> set[str]:
    """The words of a name a question can call it by. A Hindi title alone
    (राजा, मुनि) names no one."""
    if HINDI_WORD.search(name):
        return {_hindi_key(w) for w in hindi_name_words(name)}
    return {w.lower().strip("'’") for w in name.split() if len(w) > 2}


_DOCUMENT_WORDS = re.compile(
    r"\b(epigraphs?|journals?|diar(y|ies)|letters?|logbooks?|excerpts?|notes?|wrote|writes|"
    r"writing|written|quotes?|poems?|inscriptions?|records?|ars arcanum)\b", re.I)


def wants_documents(question: str) -> bool:
    """The question is about the in-world documents themselves."""
    return bool(_DOCUMENT_WORDS.search(question))


def epigraph_indexes(italic: set[int], n: int) -> set[int]:
    """Wholly italic runs that open a chapter (after at most two title lines)
    or close it: epigraphs and chapter-end journal excerpts. Not a run that is
    most of the chapter (a chapter that is one letter is the story)."""
    out: set[int] = set()
    start = next((i for i in range(min(3, n)) if i in italic), None)
    if start is not None:
        i = start
        while i in italic:
            out.add(i)
            i += 1
    i = n - 1
    while i >= 0 and i in italic:
        out.add(i)
        i -= 1
    return out if len(out) <= n // 2 else set()


async def recent_paragraphs(d1, novel_id: str, pos: Position,
                            read_paragraphs: Callable[[str], Any],
                            skip_epigraphs: bool = False,
                            max_words: int = RECENT_WORDS) -> tuple[int, list[str]]:
    """The stretch just heard: paragraphs up to and including the one being
    heard, about RECENT_WORDS words. Questions about the current scene ("what
    happened to Pew?") are answered from here whatever search ranks first.
    Returns (first paragraph index, paragraphs)."""
    rows = await d1.query(
        "SELECT r2_content_path, italic_paragraphs FROM chapters "
        "WHERE novel_id = ? AND chapter_number = ?",
        [novel_id, pos.chapter])
    if not rows or not rows[0].get("r2_content_path"):
        return 0, []
    paragraphs = list(await asyncio.to_thread(read_paragraphs, rows[0]["r2_content_path"]))
    italic = italic_set(rows[0])
    skip = epigraph_indexes(italic, len(paragraphs)) if skip_epigraphs else set()
    end = min(len(paragraphs), pos.paragraph + 1)
    start, words = end, 0
    while start > 0 and words < max_words:
        start -= 1
        words += len(paragraphs[start].split())
    return start, group_italic([(paragraphs[i], i in italic) for i in range(start, end)
                                if paragraphs[i].strip() and i not in skip]).split("\n")


ITALIC_BLOCK = ("[In italics in the book: an epigraph, letter, journal entry or private thought, "
                "NOT what is happening in the scene]")


def group_italic(lines: list[tuple[str, bool]]) -> str:
    """Lines joined; each run of wholly italic paragraphs set off under one
    heading that says what italics mean. A bare "(italic)" tag was not enough:
    the 4B model still told "where does the story take place?" from a journal
    excerpt ("the highlands of Terris")."""
    out: list[str] = []
    in_run = False
    for text, italic in lines:
        if italic and not in_run:
            out.append(ITALIC_BLOCK)
        elif not italic and in_run:
            out.append("[End of italics]")
        in_run = italic
        out.append(f"  {text}" if italic else text)
    if in_run:
        out.append("[End of italics]")
    return "\n".join(out)


def chapter_label(number: int, title: str | None) -> str:
    """How the book names a chapter. Position numbers count front matter
    ("Chapter 6" of the book can be position 10), so prefer the title."""
    t = (title or "").strip()
    if not t:
        return f"Chapter {number}"
    if t.isdigit() or re.fullmatch(r"[IVXLC]+\.?", t):  # "7", "III."
        return f"Chapter {t.rstrip('.')}"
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
                   read_paragraphs: Callable[[str], Any],
                   skip_epigraphs: bool = False) -> list[dict]:
    """The retrieved passages' text in story order, adjacent ones merged,
    never past the asker's position. Quoted lines carry who says them (stored
    speaker analysis), so "my brother" is attributed to the right person."""
    if not hits:
        return []
    chapters = sorted({h["chapter_number"] for h in hits})
    marks = ", ".join(["?"] * len(chapters))
    rows = await d1.query(
        f"SELECT chapter_number, r2_content_path, italic_paragraphs FROM chapters "
        f"WHERE novel_id = ? AND chapter_number IN ({marks})", [novel_id, *chapters])
    paths = {r["chapter_number"]: r["r2_content_path"] for r in rows}
    italics = {r["chapter_number"]: italic_set(r) for r in rows}
    speakers: dict[int, dict] = {}
    for r in await ai_db.query(
            f"SELECT chapter_number, speakers FROM chapter_insights WHERE novel_id = ? "
            f"AND chapter_number IN ({marks})", [novel_id, *chapters]):
        try:
            speakers[r["chapter_number"]] = json.loads(r["speakers"] or "{}")
        except ValueError:
            pass
    out: list[dict] = []
    for ch in chapters:
        if ch not in paths:
            continue
        paras = list(await asyncio.to_thread(read_paragraphs, paths[ch]))
        # Epigraphs and chapter-end excerpts: a small model tells them as the
        # plot ("the story takes place in the highlands of Terris").
        skip = epigraph_indexes(italics.get(ch, set()), len(paras)) if skip_epigraphs else set()
        last = len(paras) - 1 if ch < pos.chapter else min(len(paras) - 1, pos.paragraph)
        spans: list[list[int]] = []
        # Each passage comes with the one before it: a match often starts
        # mid-scene ("Tell my brother..." after the line that set it up).
        starts = [a for a, _ in chunk_ranges(paras)]
        for lo, hi in sorted({(int(h["start_index"]), int(h["end_index"]))
                              for h in hits if h["chapter_number"] == ch}):
            k = bisect.bisect_left(starts, lo)
            if PASSAGE_BEFORE and k >= PASSAGE_BEFORE:
                lo = starts[k - PASSAGE_BEFORE]
            hi = min(hi, last)
            if lo > hi:
                continue
            if spans and lo <= spans[-1][1] + 1:
                spans[-1][1] = max(spans[-1][1], hi)
            else:
                spans.append([lo, hi])
        who = speakers.get(ch, {})
        for lo, hi in spans:
            lines = []
            for i in range(lo, hi + 1):
                text = paras[i].strip()[:EXCERPT_CHARS]
                if text and i not in skip:
                    name = who.get(str(i))
                    lines.append((f"({name} says) {text}" if name else text,
                                  i in italics.get(ch, ())))
            if lines:
                out.append({"chapter_number": ch, "text": group_italic(lines)})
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
    fact_seen: dict[str, int] = {}   # fact -> the chapter that first stated it
    for r in rows:
        if r["chapter_number"] < pos.chapter:
            try:
                group = [{"aliases": [], "role": "", "voice_hint": "", "facts": [], **c}
                         for c in json.loads(r["characters"] or "[]")
                         if isinstance(c, dict) and c.get("name")]
            except ValueError:
                group = []
            groups.append(group)
            for c in group:
                first_seen.setdefault(str(c.get("name", "")).lower(), r["chapter_number"])
                for f in c.get("facts") or []:
                    fact_seen.setdefault(str(f).lower(), r["chapter_number"])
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
        keys = {c["name"].lower(), *(a.lower() for a in c.get("aliases", []))}
        c["appearances"] = sum(1 for g in groups if any(e["name"].lower() in keys for e in g))
        c["fact_chapters"] = [fact_seen.get(str(f).lower()) for f in c.get("facts", [])]
    return summaries[-SUMMARY_CHAPTERS:], sections, cast


def _find(cast: list[dict], name: str) -> Optional[dict]:
    target = name.lower().strip()
    for c in cast:
        if target in [c["name"].lower(), *[a.lower() for a in c.get("aliases", [])]]:
            return c
    for c in cast:  # "Kelsier" for "Kelsier the Survivor"
        if target and target in c["name"].lower().split():
            return c
    if HINDI_WORD.search(target):  # श्रीराम for राम, हनुमान for हनुमान्
        keys = _name_keys(target)
        for c in cast:
            if keys and keys == _name_keys(c["name"]):
                return c
    return None


def glossary(question: str, cast: list[dict]) -> Optional[Answer]:
    hindi = _GLOSSARY_HI.match(question)
    m = hindi or _GLOSSARY.match(question)
    if not m:
        return None
    c = _find(cast, m.group(1))
    # A role alone ("Spirit companion") is too thin: without stored facts the
    # model answers from passages instead.
    if not c or not c.get("role") or not c.get("facts"):
        return None
    stop = "।" if hindi else "."
    text = f"{c['name']}: {c['role'].rstrip('.।')}{stop} " + " ".join(
        f.rstrip(".।") + stop for f in c["facts"][:FACTS_PER_CHARACTER])
    seen, others = {c["name"].lower()}, []
    for a in c.get("aliases", []):
        if a.lower() not in seen:
            seen.add(a.lower())
            others.append(a)
    if others:
        text += f" अन्य नाम: {', '.join(others[:3])}।" if hindi else f" Also called {', '.join(others[:3])}."
    if c.get("first_chapter") and not hindi:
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
    "Passages can include epigraphs, letters, journal entries or other documents "
    "written by someone else or at another time (often first person, unrelated to the "
    "scene around them): never treat them as what the characters are doing now. "
    "Text inside [In italics in the book: ...] blocks is such a document, epigraph or "
    "private thought, never the place or events of the scene; say what it is (\"a journal "
    "excerpt says...\") when you use it. "
    "Describe characters only as the character list and passages do. "
    "Answer every part of the question the notes cover, including why, using names. "
    "Say the story hasn't said so yet only when nothing in the notes bears on the "
    "question; if the notes cover part of it, answer that part and say what isn't known. "
    "Never claim that something did not happen or that no one else did it. "
    "Questions about what will happen, how things end, or hidden truths (\"does X "
    "marry Y\", \"is X secretly...\", \"does X die\") can't be answered with No: if the "
    "notes don't show it, say the story hasn't revealed that yet. But when a character "
    "in the notes has already explained something (\"what really happened to...\"), "
    "answer with that explanation and say who gave it. "
    "When something was first presented one way (an advertisement, a lie, a disguise, a "
    "cover story) and the notes also show the truth behind it, answer with the truth. "
    "When the notes hold the answer, state it plainly: don't also say the story hasn't "
    "revealed it. Tell it as the story and never mention notes, passages, excerpts or "
    "summaries. "
    "Answer in at most 4 sentences of plain prose, no lists, no headings."
)
_LENGTH = "Answer in at most 4 sentences of plain prose, no lists, no headings."
# Big-picture questions get room for the whole arc, told in order.
BIG_SYSTEM = SYSTEM.replace(_LENGTH, (
    "This is a question about the story or a character over time: answer from the "
    "timeline and summaries in order, earliest first, in at most 8 sentences of plain "
    "prose, no lists, no headings."))
assert BIG_SYSTEM != SYSTEM

# Spoilers on (the listener's choice): the notes cover the whole book.
_SCOPE = ("they cover the story up to the listener's "
          "current position and nothing after it. Do not use anything else you may know "
          "about this book, its author or its sequels, and never hint at what happens later. ")
_SPOIL_SCOPE = ("they cover the whole book, including what happens after the listener's "
                "position: the listener has turned spoilers on, so answer questions about "
                "later events and endings plainly. Do not use anything else you may know "
                "about this book, its author or its sequels. ")
_FUTURE = SYSTEM[SYSTEM.index("Questions about what will happen"):SYSTEM.index(_LENGTH)]
_SPOIL_FUTURE = "If the notes don't show something, say the book doesn't show it. "


def spoiler_system(system: str) -> str:
    out = system.replace(_SCOPE, _SPOIL_SCOPE).replace(_FUTURE, _SPOIL_FUTURE)
    assert _SCOPE not in out and _FUTURE not in out
    return out


SPOILER_SYSTEM = spoiler_system(SYSTEM)
BIG_SPOILER_SYSTEM = spoiler_system(BIG_SYSTEM)
SPOILER_NOTE = ("Spoilers are on: the notes below cover the whole book, including what "
                "comes after the listener's position.")


def _facts_for(c: dict, question: str, asked_about: bool) -> list[str]:
    """Facts to show for one character. For someone the question names: all
    of them up to NAMED_FACTS, those sharing words with the question first
    (relationships often come from early chapters and would be cut by
    recency). Everyone else: the most recent few."""
    facts = c.get("facts") or []
    if not asked_about:
        return facts[-FACTS_PER_CHARACTER:]
    words = set(keywords(question))
    ranked = sorted(enumerate(facts), key=lambda x: (
        -len(words & {w.lower().strip(".,;'’") for w in index_text(x[1]).split()}), x[0]))
    return [f for _, f in ranked[:NAMED_FACTS]]


def _language_rule(question: str) -> str:
    return "\nAnswer in Hindi." if HINDI_WORD.search(question) else ""


def _span(item: dict, name) -> str:
    """The book's own names for a stretch ("Chapter 3 to Chapter 12"), not the
    app's chapter numbers, which count front matter too."""
    if item["first"] == item["last"]:
        return name(item["first"])
    return f"{name(item['first'])} to {name(item['last'])}"


def build_big_prompt(question: str, pos: Position, story: list[dict], sections: list[str],
                     cast: list[dict], timelines: list[tuple[dict, list[dict]]],
                     excerpts: list[dict], recent: list[str],
                     labels: dict[int, str] | None = None, spoilers: bool = False) -> str:
    """The packet for a big-picture question: the story so far as the
    coarsest summaries that end before the listener's chapter, the named
    characters' timelines, then a few passages and the lines just heard."""
    labels = labels or {}
    name = lambda n: labels.get(n) or f"Chapter {n}"  # noqa: E731
    here = name(pos.chapter)
    parts = [f"The listener is in {here}. " + (SPOILER_NOTE if spoilers else
                                                "Everything below is from before their position.")]
    for c, lines in timelines:
        if lines:
            parts.append(f"How {c['name']} has changed so far (oldest first):\n" + "\n".join(
                f"- {_span(t, name)}: {t['text']}" for t in lines))
        facts = list(zip(c.get("fact_chapters") or [], c.get("facts") or []))
        facts = sorted(facts, key=lambda x: x[0] or 0)[-BIG_FACTS:]
        if facts:
            parts.append(f"Latest facts about {c['name']} (oldest first):\n" + "\n".join(
                f"- {name(ch)}: {f}" if ch else f"- {f}" for ch, f in facts))
    if story:
        label = "Story since then" if any(t for _, t in timelines) else "The story so far"
        parts.append(f"{label}, in order:\n" + "\n".join(
            f"- {_span(i, name)}: {i['summary']}" for i in story))
    if sections:
        parts.append(f"So far in {here}:\n" + "\n".join(f"- {s}" for s in sections))
    named = [c for c, _ in timelines]
    others = [c for c in cast if c not in named and c.get("role")][:BIG_CAST]
    if named or others:
        parts.append("Characters:\n" + "\n".join(
            f"- {c['name']}" + (f" (also {', '.join(c['aliases'][:2])})" if c.get("aliases") else "")
            + f": {c.get('role') or 'no description yet'}" for c in named + others))
    if excerpts:
        parts.append("Key passages:\n" + "\n\n".join(
            f"[{name(e['chapter_number'])}]\n{e['text']}" for e in excerpts))
    if recent:
        parts.append("What the listener just heard (most recent last):\n" + "\n".join(
            p[:EXCERPT_CHARS] for p in recent))
    parts.append(f"Question: {question}" + _language_rule(question))
    return "\n\n".join(parts)


def build_prompt(question: str, pos: Position, summaries: list[dict], sections: list[str],
                 cast: list[dict], excerpts: list[dict], recent: list[str],
                 labels: dict[int, str] | None = None,
                 notes: list[dict] | None = None, spoilers: bool = False,
                 previous_end: tuple[int, list[str]] | None = None, rule: str = "") -> str:
    labels = labels or {}
    name = lambda n: labels.get(n) or f"Chapter {n}"  # noqa: E731
    here = name(pos.chapter)
    parts = [f"The listener is in {here}." + (f" {SPOILER_NOTE}" if spoilers else "")]
    if summaries:
        parts.append("Earlier chapters:\n" + "\n".join(
            f"- {name(s['chapter'])}: {s['summary']}" for s in summaries))
    if sections:
        parts.append(f"So far in {here}:\n" + "\n".join(f"- {s}" for s in sections))
    if notes:
        parts.append("Notes most related to the question:\n" + "\n".join(
            f"- {name(n['chapter_number'])}: {n['text']}"
            for n in sorted(notes, key=lambda n: (n["chapter_number"], n["start_index"]))))
    named = named_in(question, cast)
    # Everyone known so far, named ones first: grounds "who's who" answers in
    # the stored analysis instead of the model's guesses.
    listed = named + [c for c in cast if c not in named and c.get("role")]
    if listed:
        parts.append("Characters so far (from the chapters already heard):\n" + "\n".join(
            f"- {c['name']}"
            + (f" (also {', '.join(c['aliases'][:2])})" if c.get("aliases") else "")
            + f": {c.get('role') or 'no description yet'}"
            + (f". {'; '.join(_facts_for(c, question, c in named))}" if c.get("facts") else "")
            for c in listed[:CAST_IN_PROMPT]))
    if excerpts:
        parts.append("Passages:\n" + "\n\n".join(
            f"[{name(e['chapter_number'])}]\n{e['text']}" for e in excerpts))
    if previous_end:
        n, lines = previous_end
        parts.append(f"How the previous chapter ({name(n)}) ended (most recent last):\n" + "\n".join(
            p[:EXCERPT_CHARS] for p in lines))
    if recent:
        parts.append("What the listener just heard (most recent last):\n" + "\n".join(
            p[:EXCERPT_CHARS] for p in recent))
    parts.append(f"Question: {question}" + (f"\n{rule}" if rule else "") + _language_rule(question))
    return "\n\n".join(parts)


async def asks_today(ai_db, user_id: str) -> int:
    """Questions the model answered for this user today (UTC)."""
    rows = await ai_db.query("SELECT asks FROM ai_quota WHERE user_id = ? AND day = ?",
                             [user_id, budget.utc_day()])
    return int(rows[0]["asks"]) if rows else 0


async def take_ask(ai_db, user_id: str, day: str, daily_limit: int) -> bool:
    """Use one of today's questions; False when none is left. One statement,
    so questions sent at the same moment can't share the last one."""
    done = await ai_db.execute(
        "INSERT INTO ai_quota (user_id, day, asks) SELECT ?, ?, 1 WHERE ? > 0 "
        "ON CONFLICT(user_id, day) DO UPDATE SET asks = ai_quota.asks + 1 "
        "WHERE ai_quota.asks < ?", [user_id, day, daily_limit, daily_limit])
    return bool(done.get("changes"))


async def give_back_ask(ai_db, user_id: str, day: str) -> None:
    await ai_db.execute(
        "UPDATE ai_quota SET asks = asks - 1 WHERE user_id = ? AND day = ? AND asks > 0",
        [user_id, day])


RATE_WINDOW = 60.0
# Longest a question waits for a free place before the "try again" message.
MAX_BUSY_WAIT = 8.0


async def reserve_call(ai_db, user_id: str, per_user: int) -> Optional[float]:
    """Count one request to the model against the last minute, across workers.
    None = go ahead; otherwise the seconds until a place is free. Raises
    AskingTooFast for the user's own limit (`per_user` 0 = not checked)."""
    total = settings.AI_CHAT_REQUESTS_PER_MINUTE
    if total <= 0 and per_user <= 0:
        return None
    now = time.time()
    since = now - RATE_WINDOW
    try:
        await ai_db.execute("DELETE FROM ai_calls WHERE at <= ?", [since])
        # One statement, so two workers can't both take the last place.
        done = await ai_db.execute(
            "INSERT INTO ai_calls (at, user_id) SELECT ?, ? "
            "WHERE (? <= 0 OR (SELECT COUNT(*) FROM ai_calls WHERE at > ?) < ?) "
            "AND (? <= 0 OR (SELECT COUNT(*) FROM ai_calls WHERE at > ? AND user_id = ?) < ?)",
            [now, user_id, total, since, total, per_user, since, user_id, per_user])
        if done.get("changes"):
            return None
        rows = await ai_db.query("SELECT at, user_id FROM ai_calls WHERE at > ? ORDER BY at", [since])
    except Exception as e:  # noqa: BLE001  (no ai_calls table yet: the model's own limit still holds)
        logger.warning("Ask rate not counted", error=f"{type(e).__name__}: {e}")
        return None
    if per_user > 0 and sum(r["user_id"] == user_id for r in rows) >= per_user:
        raise AskingTooFast()
    if len(rows) < total:   # a place came free meanwhile
        return 0.0
    return max(rows[len(rows) - total]["at"] + RATE_WINDOW - now, 0.0)


async def ask_model(chat, ai_db, user_id: str, per_user: int, system: str,
                    messages: list[dict], max_tokens: int):
    """The model's answer. When the minute is full, waits once if a place is
    free soon; after that Busy."""
    for attempt in (1, 2):
        wait = await reserve_call(ai_db, user_id, per_user if attempt == 1 else 0)
        if wait is None:
            try:
                return await chat.chat(system, messages, max_tokens)
            except RateLimited as e:
                logger.warning("chat model refused: too many requests", daily=e.daily,
                               retry_after=e.retry_after, error=str(e))
                if e.daily:
                    raise DailyAllowanceUsedUp(str(e)) from e
                wait = e.retry_after
            except Exception as e:  # noqa: BLE001
                raise ModelUnavailable(str(e)) from e
        if attempt == 2 or wait is None or wait > MAX_BUSY_WAIT:
            raise Busy("too many questions this minute")
        await asyncio.sleep(wait + 0.2)


async def analysis_stamp(ai_db, novel_id: str) -> str:
    """Changes when a book's stored analysis does (a merge while answering)."""
    parts = []
    for table, text in (("chapter_insights", "LENGTH(summary) + LENGTH(sections) + LENGTH(characters)"),
                        ("story_nodes", "LENGTH(summary)"), ("character_timeline", "LENGTH(text)")):
        r = (await ai_db.query(f"SELECT COUNT(*) AS n, TOTAL({text}) AS size, MAX(created_at) AS at "
                               f"FROM {table} WHERE novel_id = ?", [novel_id]))[0]
        parts.append(f"{r['n']}/{r['size']}/{r['at']}")
    return " ".join(parts)


async def ask(*, ai_db, d1, chat: Optional[ChatProvider], novel_id: str, user_id: str,
              pos: Position, question: str, history: list[dict],
              read_paragraphs: Callable[[str], Any], daily_limit: int,
              use_cache: bool = True, embed=None, big_picture: bool = True,
              spoilers: bool = False, per_minute: int = 0) -> Answer:
    """`pos` is where the listener is. Everything the model sees comes from
    before `view`: `pos` itself, or the end of the book when they turned
    spoilers on. The lines just heard always come from `pos`."""
    view = pos
    if spoilers:
        last = await d1.query("SELECT MAX(chapter_number) AS n FROM chapters WHERE novel_id = ?",
                              [novel_id])
        view = Position(int(last[0]["n"] or pos.chapter) + 1, 0) if last else pos
    stamp = await analysis_stamp(ai_db, novel_id) if use_cache and not history else ""
    summaries, sections, cast = await story_so_far(ai_db, novel_id, view)
    if not history:
        hit = glossary(question, cast)
        if hit:
            if hit.chapters:  # the book's name for the chapter, not the position
                n = hit.chapters[0]
                label = (await chapter_labels(d1, novel_id, [n]))[n]
                hit.answer = hit.answer.replace(f"First appears in chapter {n}.",
                                                f"First appears in {label}.")
            return hit
        key = cache_key(novel_id, pos, question, answerer(chat) + ("|spoilers" if spoilers else ""))
        cached = (await ai_db.query("SELECT answer FROM ai_answers WHERE key = ?", [key])
                  if use_cache else [])
        if cached:
            data = json.loads(cached[0]["answer"])
            return Answer(data["answer"], "cache", data.get("chapters", []))
    if chat is None:
        raise ModelUnavailable("no chat model configured")

    day = budget.utc_day()
    if await asks_today(ai_db, user_id) >= daily_limit:
        raise QuotaExceeded()

    await ensure_index(ai_db, d1, novel_id, view.chapter, read_paragraphs, embed)
    # A follow-up ("what did he teach her?") is searched with the previous
    # turn, which names who "he" is.
    search_text = question
    if history:
        last = history[-1]
        search_text = f"{last['question']} {last['answer'][:300]} {question}"
    big = big_picture and is_big_picture(question)
    notes = (await relevant_notes(ai_db, embed, novel_id, search_text, view)
             if embed is not None and not big else [])
    skip_epigraphs = not wants_documents(question)
    extras = await outside_story(ai_db, novel_id)
    hits = await retrieve(ai_db, novel_id, search_text, view, embed, cast, notes,
                          skip_chapters=extras if skip_epigraphs else frozenset())
    recent_start, recent = await recent_paragraphs(
        d1, novel_id, pos, read_paragraphs, skip_epigraphs,
        BIG_RECENT_WORDS if big else RECENT_WORDS)
    rule, previous_end = "", None
    if not big and is_just_happened(question):
        rule = SCENE_RULE
        if recent_start == 0 and sum(len(p.split()) for p in recent) < JUST_STARTED_WORDS:
            before = next((n for n in range(pos.chapter - 1, 0, -1) if n not in extras), None)
            if before:
                _, lines = await recent_paragraphs(
                    d1, novel_id, Position(before, 10**9), read_paragraphs, skip_epigraphs,
                    PREVIOUS_END_WORDS)
                if lines:
                    rule, previous_end = START_RULE, (before, lines)
    # Passages already inside the stretch just heard would only repeat it.
    hits = [h for h in hits if not (h["chapter_number"] == pos.chapter
                                    and int(h["start_index"]) >= recent_start)]
    if big:
        hits = hits[:BIG_PASSAGES]
    excerpts = await passages(ai_db, d1, novel_id, hits, view, read_paragraphs, skip_epigraphs)
    story: list[dict] = []
    timelines: list[tuple[dict, list[dict]]] = []
    if big:
        for c in named_in(question, cast)[:2]:
            timelines.append((c, await arcs.timeline(
                ai_db, novel_id, [c["name"], *c.get("aliases", [])], view.chapter)))
        # A character's timeline already tells their past: the story is then
        # told only from where the timeline ends.
        told = max((t[-1]["last"] for _, t in timelines if t), default=0)
        story = await arcs.cover(ai_db, novel_id, view.chapter,
                                 budget_words=BIG_SINCE_WORDS if told else BIG_STORY_WORDS)
        story = [i for i in story if i["first"] > told]
    labels = await chapter_labels(
        d1, novel_id, [pos.chapter, *([previous_end[0]] if previous_end else []), *(s["chapter"] for s in summaries),
                       *(e["chapter_number"] for e in excerpts),
                       *(n["chapter_number"] for n in notes),
                       *(x for i in story for x in (i["first"], i["last"])),
                       *(x for _, t in timelines for i in t for x in (i["first"], i["last"])),
                       *(x for c, _ in timelines for x in c.get("fact_chapters") or [] if x)])
    messages: list[dict] = []
    for turn in history[-HISTORY_TURNS:]:
        messages += [{"role": "user", "content": turn["question"][:MAX_QUESTION_CHARS]},
                     {"role": "assistant", "content": turn["answer"][:1500]}]
    if big:
        packet = build_big_prompt(question, pos, story, sections, cast, timelines,
                                  excerpts, recent, labels, spoilers)
    else:
        packet = build_prompt(question, pos, summaries, sections, cast, excerpts, recent,
                              labels, notes, spoilers, previous_end, rule)
    messages.append({"role": "user", "content": packet})
    if not await budget.can_spend(ai_db, getattr(chat, "name", "")):
        raise BudgetUsedUp("AI budget for this period is used up")
    system = (BIG_SPOILER_SYSTEM if big else SPOILER_SYSTEM) if spoilers else (
        BIG_SYSTEM if big else SYSTEM)
    # Taken before the model answers and given back if it doesn't.
    if not await take_ask(ai_db, user_id, day, daily_limit):
        raise QuotaExceeded()
    try:
        text, usage = await ask_model(chat, ai_db, user_id, per_minute, system, messages,
                                      BIG_ANSWER_MAX_TOKENS if big else ANSWER_MAX_TOKENS)
    except BaseException:  # a cancelled request too
        await give_back_ask(ai_db, user_id, day)
        raise

    await budget.record(ai_db, usage)
    chapters = sorted({e["chapter_number"] for e in excerpts}
                      | {n["chapter_number"] for n in notes}
                      | {i["last"] for i in story}
                      | {s["chapter"] for s in summaries[-2:]}
                      | ({previous_end[0]} if previous_end else set())
                      | ({pos.chapter} if sections or recent else set()))
    answer = Answer(text, "model", chapters)
    if not history and use_cache:
        await ai_db.execute(
            "INSERT OR REPLACE INTO ai_answers (key, answer) VALUES (?, ?)",
            [key, json.dumps({"answer": text, "chapters": chapters}, ensure_ascii=False)])
        # New analysis arrived while the model was answering: that merge has
        # already cleared the cache, so don't leave this older answer in it.
        if await analysis_stamp(ai_db, novel_id) != stamp:
            await ai_db.execute("DELETE FROM ai_answers WHERE key = ?", [key])
    return answer
