"""Chapter insights: one model pass per chapter, shared by every listener.

Produces `chapter_insights` (summary, characters, speakers, mood_tags). Two
kinds of call:

1. Story pass over the whole chapter (split into parts past ~5k tokens):
   summary, characters, moods. Multi-part chapters get one more small call
   that writes the summary from the part summaries.
2. Speaker pass over only the paragraphs that contain quotes, each with one
   line of context. Roughly halves the tokens versus sending everything twice.

Paragraph indexes are the backend's (0-based into `content`, title not
counted). The app adds 1.

Output is validated here. Invalid output gets one retry, then the job is
marked failed and nothing is stored (never shown to users).
"""

from __future__ import annotations

import asyncio
import json
import re
from typing import Any, Awaitable, Callable

from app.services.ai.jobs import AIRuntime, Job, PermanentJobError
from app.services.ai.provider import InvalidOutput

# Bump on every prompt or schema change; stored with each row so old rows can
# be found and regenerated.
PROMPT_VERSION = 1

MOODS = (
    "rain", "storm", "city", "tavern", "forest", "sea",
    "fire", "night", "battle", "cave", "quiet-room", "wind",
)

# llama-3.1-8b on Workers AI has a ~8k-token context; ~4 chars per token
# leaves room for the instructions, the cast list and the answer.
PART_CHARS = 20_000
SPEAKER_PART_CHARS = 16_000
# Each answer entry costs ~25 tokens of (pretty-printed) JSON; more lines than
# this per call overflow max_tokens and truncate the JSON.
SPEAKER_PART_LINES = 24
SPEAKER_TOKENS_PER_LINE = 35
STORY_MAX_TOKENS = 1000
CONTEXT_CHARS = 200
MAX_CAST_IN_PROMPT = 60
SUMMARY_MAX_WORDS = 80

_QUOTE = re.compile(r'["“”«»]')


# ── Schemas (sent to the model's JSON mode and enforced here) ────────────────

STORY_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "characters": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "aliases": {"type": "array", "items": {"type": "string"}},
                    "role": {"type": "string"},
                    "voice_hint": {"type": "string"},
                },
                "required": ["name"],
            },
        },
        "mood_tags": {"type": "array", "items": {"type": "string", "enum": list(MOODS)}},
    },
    "required": ["summary", "characters", "mood_tags"],
}

SPEAKER_SCHEMA = {
    "type": "object",
    "properties": {
        "speakers": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"p": {"type": "integer"}, "name": {"type": "string"}},
                "required": ["p", "name"],
            },
        }
    },
    "required": ["speakers"],
}

SUMMARY_SCHEMA = {
    "type": "object",
    "properties": {"summary": {"type": "string"}},
    "required": ["summary"],
}

STORY_SYSTEM = (
    "You analyse one chapter of a novel for an audiobook app. Reply with JSON only.\n"
    f"- summary: at most {SUMMARY_MAX_WORDS} words, past tense, what happens in THIS text. "
    "Never guess at later events.\n"
    "- characters: everyone who appears or is named. name = the fullest name used; "
    "reuse the exact name from the known cast when it is the same person. "
    "aliases = other names or titles used for them. role = a few words. "
    "voice_hint = a few words on how they would sound (age, gender, manner), or ''.\n"
    f"- mood_tags: 0 to 3 from exactly this list: {', '.join(MOODS)}."
)

SPEAKER_SYSTEM = (
    "You attribute dialogue in a novel. Each paragraph is shown as [index] text, "
    "sometimes after a (context: ...) line that is not itself to be attributed. "
    "For each indexed paragraph that contains spoken words, give the index and the "
    "name of who speaks. Use names from the cast list when possible. Skip paragraphs "
    "where the speaker is unclear. Reply with JSON only."
)

SUMMARY_SYSTEM = (
    "Combine these consecutive part summaries of one chapter into a single summary "
    f"of at most {SUMMARY_MAX_WORDS} words, past tense, adding nothing new. Reply with JSON only."
)


# ── Validation ────────────────────────────────────────────────────────────────

def _clean_str(v: Any, limit: int = 200) -> str:
    return v.strip()[:limit] if isinstance(v, str) else ""


def _trim_words(text: str, n: int = SUMMARY_MAX_WORDS) -> str:
    words = text.split()
    return text if len(words) <= n else " ".join(words[:n]).rstrip(",;:") + "…"


def validate_story(out: dict) -> dict:
    summary = _clean_str(out.get("summary"), 2000)
    if not summary:
        raise InvalidOutput("story: missing summary")
    chars = out.get("characters")
    if not isinstance(chars, list):
        raise InvalidOutput("story: characters is not a list")
    characters = []
    for c in chars:
        if not isinstance(c, dict) or not _clean_str(c.get("name")):
            continue
        aliases = c.get("aliases") if isinstance(c.get("aliases"), list) else []
        characters.append({
            "name": _clean_str(c["name"], 80),
            "aliases": [a for a in (_clean_str(x, 80) for x in aliases) if a][:8],
            "role": _clean_str(c.get("role"), 120),
            "voice_hint": _clean_str(c.get("voice_hint"), 120),
        })
    moods = out.get("mood_tags")
    if not isinstance(moods, list):
        raise InvalidOutput("story: mood_tags is not a list")
    mood_tags = []
    for m in moods:
        m = _clean_str(m).lower()
        if m in MOODS and m not in mood_tags:
            mood_tags.append(m)
    return {"summary": _trim_words(summary), "characters": characters, "mood_tags": mood_tags[:3]}


def validate_speakers(out: dict, allowed: set[int]) -> dict[int, str]:
    items = out.get("speakers")
    if not isinstance(items, list):
        raise InvalidOutput("speakers: not a list")
    speakers: dict[int, str] = {}
    for it in items:
        if not isinstance(it, dict):
            continue
        try:
            p = int(it.get("p"))
        except (TypeError, ValueError):
            continue
        name = _clean_str(it.get("name"), 80)
        if p in allowed and name and name.lower() not in ("unknown", "narrator", "none"):
            speakers[p] = name
    return speakers


def validate_summary(out: dict) -> str:
    summary = _clean_str(out.get("summary"), 2000)
    if not summary:
        raise InvalidOutput("summary: missing")
    return _trim_words(summary)


# ── Helpers ───────────────────────────────────────────────────────────────────

def split_parts(items: list[str], limit: int, max_items: int | None = None) -> list[list[int]]:
    """Group item indexes into consecutive parts of at most `limit` chars
    (and at most `max_items` items)."""
    parts: list[list[int]] = []
    cur: list[int] = []
    size = 0
    for i, text in enumerate(items):
        n = len(text) + 8
        if cur and (size + n > limit or (max_items and len(cur) >= max_items)):
            parts.append(cur)
            cur, size = [], 0
        cur.append(i)
        size += n
    if cur:
        parts.append(cur)
    return parts


def merge_characters(groups: list[list[dict]]) -> list[dict]:
    """Merge per-part character lists, keyed by name or any alias."""
    merged: list[dict] = []
    index: dict[str, dict] = {}
    for group in groups:
        for c in group:
            keys = [c["name"].lower()] + [a.lower() for a in c["aliases"]]
            hit = next((index[k] for k in keys if k in index), None)
            if hit is None:
                hit = {**c, "aliases": list(c["aliases"])}
                merged.append(hit)
            else:
                for a in [c["name"]] + c["aliases"]:
                    if a.lower() != hit["name"].lower() and a not in hit["aliases"]:
                        hit["aliases"].append(a)
                hit["role"] = hit["role"] or c["role"]
                hit["voice_hint"] = hit["voice_hint"] or c["voice_hint"]
            for k in [hit["name"].lower()] + [a.lower() for a in hit["aliases"]]:
                index[k] = hit
    return merged


def _cast_line(cast: list[dict]) -> str:
    if not cast:
        return "Known cast: (none yet)"
    names = []
    for c in cast[:MAX_CAST_IN_PROMPT]:
        alias = f" (also {', '.join(c['aliases'][:3])})" if c.get("aliases") else ""
        names.append(f"{c['name']}{alias}")
    return "Known cast: " + "; ".join(names)


async def _call_validated(
    rt: AIRuntime, system: str, user: str, schema: dict, max_tokens: int,
    validate: Callable[[dict], Any],
):
    """One call, one retry on invalid output, then a permanent failure."""
    last: Exception | None = None
    for _ in range(2):
        try:
            return validate(await rt.complete(system, user, schema, max_tokens))
        except InvalidOutput as e:
            last = e
    raise PermanentJobError(f"invalid model output after retry: {last}")


# ── D1 ────────────────────────────────────────────────────────────────────────

async def known_cast(d1, novel_id: str, before_chapter: int) -> list[dict]:
    rows = await d1.query(
        "SELECT characters FROM chapter_insights WHERE novel_id = ? AND chapter_number < ? "
        "ORDER BY chapter_number",
        [novel_id, before_chapter],
    )
    groups = []
    for r in rows:
        try:
            groups.append(json.loads(r["characters"]))
        except (TypeError, ValueError):
            continue
    return merge_characters(groups)


async def _load_paragraphs(d1, job: Job) -> list[str]:
    rows = await d1.query(
        "SELECT r2_content_path FROM chapters WHERE novel_id = ? AND chapter_number = ?",
        [job.novel_id, job.chapter_number],
    )
    if not rows or not rows[0].get("r2_content_path"):
        raise PermanentJobError("chapter not found")
    try:
        return list(await asyncio.to_thread(_read_paragraphs, rows[0]["r2_content_path"]))
    except FileNotFoundError as e:
        raise PermanentJobError(str(e)) from e


def _read_paragraphs(r2_key: str):
    from app.services.cloudflare_service import get_chapter_paragraphs
    return get_chapter_paragraphs(r2_key)


# Tests swap this for canned text.
load_paragraphs: Callable[[Any, Job], Awaitable[list[str]]] = _load_paragraphs


# ── The job handler ───────────────────────────────────────────────────────────

async def analyse_story(rt: AIRuntime, paragraphs: list[str], cast: list[dict]) -> dict:
    """Summary, characters and moods. Parts of a long chapter run concurrently."""
    cast_line = _cast_line(cast)
    parts = split_parts(paragraphs, PART_CHARS)

    def prompt(n: int, part: list[int]) -> str:
        label = f"Part {n} of {len(parts)} of the chapter." if len(parts) > 1 else "The chapter."
        text = "\n\n".join(paragraphs[i] for i in part)
        return f"{cast_line}\n\n{label}\n\n{text}"

    stories = await asyncio.gather(*(
        _call_validated(rt, STORY_SYSTEM, prompt(n, part), STORY_SCHEMA,
                        STORY_MAX_TOKENS, validate_story)
        for n, part in enumerate(parts, 1)
    ))
    if len(stories) == 1:
        summary = stories[0]["summary"]
    else:
        joined = "\n".join(f"{i}. {s['summary']}" for i, s in enumerate(stories, 1))
        summary = await _call_validated(
            rt, SUMMARY_SYSTEM, joined, SUMMARY_SCHEMA, 250, validate_summary
        )
    characters = merge_characters([cast, *[s["characters"] for s in stories]])
    # Keep only who is in this chapter; the cast from earlier chapters only
    # supplies canonical names and aliases.
    in_chapter = {c["name"].lower() for s in stories for c in s["characters"]}
    characters = [c for c in characters
                  if c["name"].lower() in in_chapter
                  or any(a.lower() in in_chapter for a in c["aliases"])]
    moods: list[str] = []
    for s in stories:
        moods += [m for m in s["mood_tags"] if m not in moods]
    return {"summary": summary, "characters": characters, "mood_tags": moods[:3]}


async def analyse_speakers(
    rt: AIRuntime, paragraphs: list[str], cast: list[dict], characters: list[dict],
) -> tuple[dict[int, str], int]:
    """Who speaks each quoted paragraph. Returns (speakers, parts that failed).

    A part whose output stays invalid after the retry is skipped: missing
    speakers fall back to the default voice, which beats losing the chapter.
    """
    quoted = [i for i, p in enumerate(paragraphs) if _QUOTE.search(p)]
    speakers: dict[int, str] = {}
    failed = 0
    if not quoted:
        return speakers, failed
    speaker_cast = _cast_line(merge_characters([cast, characters]))
    blocks = []
    for i in quoted:
        ctx = ""
        if i > 0 and (i - 1) not in quoted:
            ctx = f"(context: {paragraphs[i - 1][-CONTEXT_CHARS:]})\n"
        blocks.append(f"{ctx}[{i}] {paragraphs[i]}")
    for part in split_parts(blocks, SPEAKER_PART_CHARS, SPEAKER_PART_LINES):
        allowed = {quoted[j] for j in part}
        text = "\n\n".join(blocks[j] for j in part)
        try:
            speakers.update(await _call_validated(
                rt, SPEAKER_SYSTEM, f"{speaker_cast}\n\n{text}", SPEAKER_SCHEMA,
                min(1500, SPEAKER_TOKENS_PER_LINE * len(part) + 100),
                lambda out, allowed=allowed: validate_speakers(out, allowed),
            ))
        except PermanentJobError:
            failed += 1
    return speakers, failed


async def analyse(rt: AIRuntime, paragraphs: list[str], cast: list[dict]) -> dict:
    story = await analyse_story(rt, paragraphs, cast)
    speakers, _ = await analyse_speakers(rt, paragraphs, cast, story["characters"])
    return {**story, "speakers": speakers}


async def process_chapter(rt: AIRuntime, job: Job) -> None:
    paragraphs = await load_paragraphs(rt.d1, job)
    if not paragraphs:
        raise PermanentJobError("chapter is empty")
    cast = await known_cast(rt.d1, job.novel_id, job.chapter_number)
    result = await analyse(rt, paragraphs, cast)
    await rt.d1.execute(
        "INSERT OR REPLACE INTO chapter_insights (novel_id, chapter_number, summary, "
        "characters, speakers, mood_tags, model, prompt_version) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        [
            job.novel_id, job.chapter_number, result["summary"],
            json.dumps(result["characters"], ensure_ascii=False),
            json.dumps({str(k): v for k, v in sorted(result["speakers"].items())},
                       ensure_ascii=False),
            json.dumps(result["mood_tags"]),
            rt.provider.model, PROMPT_VERSION,
        ],
    )
