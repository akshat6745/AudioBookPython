"""Haiku-only "lean" insights mode for the Claude CLI eval (haiku_cli_eval.py --lean).

Same output records as the baseline (production insights.py through
run_eval.run_book), built with fewer and smaller calls. Each piece has its
own switch (Lean) so a quality drop can be traced to one of them:

  session      one CLI session per story unit: the text is sent once, speaker
               turns ask by paragraph number (earlier turns are cached reads)
  big          one story turn per chapter, ~150 speaker lines per turn
               (off: production parts, PART_CHARS story / 24-line speakers)
  prompt_json  JSON format in the system prompt instead of --json-schema
               (no second CLI turn, no schema tool); validate and retry kept
  compact      numbered cast, rows [p, cast#, tone], cast as arrays; converted
               back here to the production structures (needs prompt_json)
  effort_low   --effort low
  think_off    CLAUDE_CODE_DISABLE_THINKING=1 (Haiku's hidden thinking was 70% of output tokens)
  pack         consecutive small chapters in one unit (PACK_WORDS)
  threads      storyline (thread) notes in the story prompt, and the tail of
               the same storyline's last chapter for the speaker pass
  prev_summary the previous chapter's summary in the story prompt (opt-in)

Validation, name guards, cast merging and speaker post-processing are the
production functions of the `ins` module passed in (the eval copy of
insights.py); finish_story / finish_speakers mirror the end of
analyse_story / analyse_speakers line for line. Production code and the
Qwen settings are not touched.

Thread state for chapter n is a fold over finished records of chapters
before n (spoiler-safe). A thread's note and tail are used only when every
chapter between its last chapter and n is finished and ok; otherwise only
its label is shown. Nothing ever waits for a chapter that isn't running.
"""
from __future__ import annotations

import asyncio
import json
import re
import time
import uuid
from dataclasses import asdict, dataclass

# Haiku 5.5 list prices, $ per million tokens (cache write 1.25x, read 0.1x).
PRICE = {"input": 0.10, "output": 0.50, "cache_read": 0.01, "cache_write": 0.125}

SPEAKER_TURN_LINES = 150
PACK_WORDS = 9000
PACK_MAX = 6
THREADS_SHOWN = 6
NOTE_CHARS = 600
TAIL_LINES = 6
TAIL_CHARS = 300
TIMELINES = ("present", "flashback", "past")


@dataclass
class Lean:
    session: bool = True
    big: bool = True
    prompt_json: bool = True
    compact: bool = True
    effort_low: bool = True
    think_off: bool = True   # CLAUDE_CODE_DISABLE_THINKING=1: thinking was ~70% of output cost
    pack: bool = True
    threads: bool = False    # measured: no gain, and worse speakers on Way of Kings (opt in)
    prev_summary: bool = False
    rules: bool = True       # summary mistakes to avoid, and who each known character is
    one_turn: bool = False   # speakers in the same reply as the story analysis
    events: bool = True      # list the chapter's events before writing its summary
    reask: bool = True       # ask once more for spoken lines the reply skipped

    def effective(self) -> "Lean":
        """compact needs prompt_json (rows are described in the prompt)."""
        return Lean(**{**asdict(self), "compact": self.compact and self.prompt_json})


# ── Pure helpers (unit-tested) ───────────────────────────────────────────────

def mend_brackets(text: str) -> str:
    """One JSON object whose brackets are off by a few, a common slip in long
    nested replies. Text is never changed. ValueError when the object is cut
    off inside a string or needs more than three repairs."""
    out, stack, fixes, i = [], [], 0, 0
    pair = {"]": "[", "}": "{"}
    while i < len(text):
        ch = text[i]
        if ch == '"':
            m = re.compile(r'"(?:[^"\\]|\\.)*"', re.S).match(text, i)
            if not m:
                raise ValueError("reply cut off")
            out.append(m[0])
            i = m.end()
            continue
        if ch in "[{":
            stack.append(ch)
        elif ch in "]}":
            if ch == "]" and stack[-2:] == ["{", "["] and re.match(r"\]\s*,\s*\[", text[i:]):
                i += 1              # a list closed before its last rows (often after every row)
                continue
            if stack[-1] != pair[ch]:
                fixes += 1
                if ch == "]" or "{" not in stack:
                    i += 1          # one bracket too many
                    continue
                while stack[-1] != "{":
                    out.append("]")
                    stack.pop()
            stack.pop()
        out.append(ch)
        i += 1
        if not stack:
            break
    if stack or fixes > 3:
        raise ValueError("brackets beyond repair")
    return "".join(out)


def mend_story_reply(text: str) -> dict:
    """A story reply that is not valid JSON, chapter by chapter."""
    rows = re.search(r'"s"\s*:\s*(\[\s*\[.*?\]\s*\])', text, re.S)
    body = text[:rows.start()] if rows else text
    starts = [m.start() for m in re.finditer(r'\{\s*"k"\s*:\s*\d+', body)]
    if not starts:
        raise ValueError("no chapters")
    out = {"chapters": [json.loads(mend_brackets(body[a:b]))
                        for a, b in zip(starts, starts[1:] + [len(body)])]}
    if rows:
        try:
            out["s"] = json.loads(rows[1])
        except ValueError:
            pass            # the speakers are then asked for on their own
    return out


def parse_json_text(text: str) -> dict:
    """The JSON object in a model reply (code fences and stray prose ignored)."""
    t = (text or "").strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    a, b = t.find("{"), t.rfind("}")
    if a < 0 or b < a:
        raise ValueError("no JSON object in reply")
    try:
        out = json.loads(t[a:b + 1])
    except ValueError as e:
        try:
            out = mend_story_reply(t[a:b + 1])
        except ValueError:
            raise e from None
    if not isinstance(out, dict):
        raise ValueError("reply is not a JSON object")
    return out


def story_from_compact(entry: dict) -> dict:
    """A compact story entry -> the production story output (before
    validate_story): cast rows [name, aliases, role, voice_hint, gender, age,
    facts] become character dicts, moods -> mood_tags."""
    chars = []
    for row in entry.get("cast") or []:
        if isinstance(row, dict):
            chars.append(row)
            continue
        if not isinstance(row, list) or not row or not isinstance(row[0], str):
            continue
        row = list(row) + [None] * (7 - len(row))
        name, aliases, role, hint, gender, age, facts = row[:7]
        chars.append({"name": name,
                      "aliases": aliases if isinstance(aliases, list) else [],
                      "role": role if isinstance(role, str) else "",
                      "voice_hint": hint if isinstance(hint, str) else "",
                      "gender": gender if isinstance(gender, str) else "",
                      "age": age if isinstance(age, str) else "",
                      "facts": facts if isinstance(facts, list) else []})
    return {"summary": entry.get("summary"), "characters": chars,
            "mood_tags": entry.get("moods", entry.get("mood_tags", [])),
            "story": entry.get("story", True), "sections": entry.get("sections") or []}


def rows_to_speakers(rows, numbered: list[dict]) -> tuple[dict, int]:
    """Compact speaker rows -> the production speaker output, plus the count of
    rows dropped. [p, c] or [p, c, tone]: c is a 1-based number into
    `numbered` or a name string; no tone means neutral."""
    items, bad = [], 0
    for row in rows if isinstance(rows, list) else []:
        if not isinstance(row, list) or len(row) < 2:
            bad += 1
            continue
        p, who = row[0], row[1]
        tone = row[2] if len(row) > 2 and isinstance(row[2], str) and row[2].strip() else "neutral"
        if isinstance(who, bool):
            bad += 1
            continue
        if isinstance(who, (int, float)) or (isinstance(who, str) and who.strip().isdigit()):
            k = int(who)
            if not 1 <= k <= len(numbered):
                bad += 1
                continue
            name = numbered[k - 1]["name"]
        elif isinstance(who, str) and who.strip():
            name = who.strip()
        else:
            bad += 1
            continue
        items.append({"p": p, "name": name, "tone": tone})
    return {"speakers": items}, bad


def named_in_text(cast: list[dict], words: set[str] | None, named) -> list[dict]:
    """The known characters this text names (name or alias, by `named`, the
    rule the speaker guard uses: insights.grounded), in known-cast order.
    No cap: a book can have any number of characters. The others stay in the
    stored cast and come back the moment a chapter names them; leaving them
    out of the prompt loses nothing, because the guards drop any name the
    chapter's text doesn't contain anyway. With no words, the whole cast."""
    if words is None:
        return list(cast)
    return [c for c in cast if any(named(n, words) for n in [c["name"], *c.get("aliases", [])])]


def validate_entry(ins, prod: dict, n_sections: int) -> dict:
    """validate_story, except that a page marked story:false may have an empty
    summary (front matter: nothing to summarise; the schema run forced one)."""
    if prod.get("story") is False and not str(prod.get("summary") or "").strip():
        return {"summary": "", "characters": [], "mood_tags": [], "story": False, "sections": None}
    return ins.validate_story(prod, n_sections)


def usage_delta(prev: dict | None, cur: dict) -> dict:
    """One turn's usage from the CLI's cumulative session totals (on --resume
    the CLI reports the whole session's usage and cost)."""
    if not prev:
        return dict(cur)
    return {k: (cur[k] - prev.get(k, 0)) if isinstance(cur[k], (int, float)) else cur[k]
            for k in cur}


def numbered_cast(merged: list[dict], here: set[str], words: set[str] | None, named) -> list[dict]:
    """The speaker cast to number: this unit's characters first, then the
    known characters its text names."""
    first = [c for c in merged if c["name"].lower() in here]
    rest = [c for c in named_in_text(merged, words, named) if c["name"].lower() not in here]
    return first + rest


MAX_ALIASES_SHOWN = 8   # = insights.MAX_ALIASES, all a merged character keeps


def shown_aliases(c: dict, words: set[str] | None, grounded) -> list[str]:
    """Up to MAX_ALIASES_SHOWN aliases, the ones this text uses first
    (production shows the first 3 merged, whichever the text uses)."""
    al = list(c.get("aliases") or [])
    if words is not None:
        al = [a for a in al if grounded(a, words)] + [a for a in al if not grounded(a, words)]
    return al[:MAX_ALIASES_SHOWN]


def cast_line(cast: list[dict], words: set[str] | None = None, named=None, alias_ok=None,
              roles: bool = False) -> str:
    """The known-cast line of the lean story prompt: the characters this text
    names, each with up to 8 aliases (production: the first 60 known, 3
    aliases each). With `roles`, who each one is, in a few words, so a new
    person who shares a surname or a job isn't taken for a known one."""
    shown = named_in_text(cast, words, named)
    if not shown:
        return "Known cast: (none yet)" if not cast else "Known cast: (none named in this text)"
    out = []
    for c in shown:
        al = shown_aliases(c, words, alias_ok)
        role = " ".join(str(c.get("role") or "").split()[:8]).rstrip(",;") if roles else ""
        out.append(f"{c['name']}" + (f" [{role}]" if role else "") + (f" (also {', '.join(al)})" if al else ""))
    return "Known cast: " + "; ".join(out)


def numbered_cast_line(numbered: list[dict], words: set[str] | None = None, grounded=None) -> str:
    out = []
    for i, c in enumerate(numbered, 1):
        al = shown_aliases(c, words, grounded)
        out.append(f"{i} {c['name']}" + (f" (also {', '.join(al)})" if al else ""))
    return "Numbered cast: " + "; ".join(out) if out else "Numbered cast: (none)"


def pack_units(chapters: list[dict], words: list[int], budget: int, max_n: int) -> list[list[int]]:
    """Greedy runs of consecutive chapter indexes, at most `budget` words and
    `max_n` chapters each. A chapter over the budget is a unit of its own."""
    units: list[list[int]] = []
    cur: list[int] = []
    size = 0
    for i, w in enumerate(words):
        if cur and (size + w > budget or len(cur) >= max_n):
            units.append(cur)
            cur, size = [], 0
        cur.append(i)
        size += w
    if cur:
        units.append(cur)
    return units


def norm_label(label: str) -> str:
    """'Kaladin / Present ' -> 'kaladin/present'; a missing or unknown
    timeline is present."""
    pov, _, tl = (label or "").partition("/")
    pov = re.sub(r"\s+", " ", pov).strip().lower()
    tl = tl.strip().lower()
    return f"{pov}/{tl if tl in TIMELINES else 'present'}"


def same_pov(a: str, b: str, name_words) -> bool:
    """Same POV name in two labels ('Kaladin' and 'Kal' are different words;
    'Shallan Davar' and 'Shallan' match)."""
    pa, pb = norm_label(a).split("/")[0], norm_label(b).split("/")[0]
    if pa == pb:
        return True
    wa, wb = name_words(pa), name_words(pb)
    return bool(wa) and bool(wb) and (wa <= wb or wb <= wa)


@dataclass
class Thread:
    id: str
    label: str
    last: int        # chapter number of its latest chapter
    note: str = ""


def fold_threads(records: dict[int, dict], order: list[int], n: int) -> tuple[dict, set]:
    """Thread state before chapter n from finished records of earlier chapters
    (reading order `order`). Returns (threads by id, fresh ids). A thread is
    fresh when every chapter after its last one and before n is finished and
    ok; only fresh threads get their note and tail used."""
    threads: dict[str, Thread] = {}
    before = [c for c in order if c in records and order.index(c) < order.index(n)] \
        if n in order else [c for c in order if c < n and c in records]
    for c in before:
        r = records[c]
        if r.get("ok") and r.get("thread_id"):
            threads[r["thread_id"]] = Thread(r["thread_id"], r.get("thread_label", ""), c,
                                             r.get("thread_note", ""))
    pos = {c: i for i, c in enumerate(order)}
    end = pos.get(n, len(order))
    fresh = set()
    for t in threads.values():
        between = order[pos[t.last] + 1:end]
        if all(records.get(c, {}).get("ok") for c in between):
            fresh.add(t.id)
    return threads, fresh


def shown_threads(threads: dict, fresh: set, keep: int = THREADS_SHOWN) -> list[Thread]:
    """The most recently active threads, newest first."""
    return sorted(threads.values(), key=lambda t: -t.last)[:keep]


def threads_block(shown: list[Thread], fresh: set, chapter_label) -> str:
    if not shown:
        return "Storylines so far: none (this is the first story chapter analysed)."
    lines = ["Storylines so far, most recent first (hints from earlier chapters: "
             "where the text disagrees, the text wins):"]
    for t in shown:
        if t.id in fresh and t.note:
            body = t.note
        elif t.id in fresh:
            body = "(no note)"
        else:
            body = "(no note: a chapter since then is not analysed yet)"
        lines.append(f"{t.id} {t.label} (last: {chapter_label(t.last)}): {body}")
    return "\n".join(lines)


def resolve_thread(threads: dict, shown_ids: set, pick, label: str, name_words) -> tuple[str, str, str]:
    """(thread id, label, how) for one chapter's model output. `pick` is a
    listed id or 'new'. A listed id whose POV disagrees with the model's own
    label is not trusted: the label decides. A new label with the same
    timeline and POV name as a known thread (even one aged out of the list)
    continues that thread."""
    pick = str(pick or "").strip()
    label = (label or "").strip()
    if pick in shown_ids and pick in threads:
        t = threads[pick]
        if not label or same_pov(label, t.label, name_words):
            return t.id, t.label, "continued"
    key = norm_label(label) if label else ""
    if key and not key.startswith("/"):
        tl = key.split("/")[1]
        for t in sorted(threads.values(), key=lambda t: -t.last):
            # same timeline and the same POV name, whole or in part ("Watson" ~ "John H. Watson")
            if norm_label(t.label).split("/")[1] == tl and same_pov(label, t.label, name_words):
                return t.id, t.label, "revived" if t.id not in shown_ids else "matched"
    nums = [int(i[1:]) for i in threads if re.fullmatch(r"T\d+", i)]
    new_id = f"T{max(nums, default=0) + 1}"
    return new_id, label or "unknown/present", "new"


def check_note(note: str, words: set[str], names: list[str], fact_grounded, name_words) -> str:
    """The note to keep: every capitalised word in it must be in this
    chapter's text or a cast name; otherwise it is dropped (''), so a wrong
    note can't carry into the thread's next chapter."""
    note = re.sub(r"\s+", " ", note or "").strip()[:NOTE_CHARS]
    if not note:
        return ""
    allowed = set(words)
    for n in names:
        allowed |= name_words(n) | set(re.findall(r"[a-z][a-z'’-]+", n.lower()))
    return note if fact_grounded(note, allowed) else ""


def make_tail(paragraphs: list[str], speakers: dict[int, str], quoted: list[int]) -> list[str]:
    """The end of a chapter for the next chapter of its storyline: the last
    TAIL_LINES quoted paragraphs with their speakers, and the closing
    paragraph when it is narration."""
    out = []
    for i in quoted[-TAIL_LINES:]:
        who = speakers.get(i) or "?"
        out.append(f"{who}: {paragraphs[i][:TAIL_CHARS]}")
    if paragraphs and (len(paragraphs) - 1) not in quoted:
        out.append(f"(narration) {paragraphs[-1][:TAIL_CHARS]}")
    return out


# ── Prompts ──────────────────────────────────────────────────────────────────

def _body(text: str) -> str:
    """A production system prompt without its first line ('You analyse ...
    Reply with JSON only.'), which the lean header replaces."""
    return text.split("\n", 1)[1] if "\n" in text else text


def system_prompt(ins, lean: Lean) -> str:
    """One system prompt for every call of a book run, so it stays cached."""
    parts = [
        "You analyse a novel for an audiobook app. A first message gives one chapter, or "
        "several marked === Chapter k ===, and asks for the story analysis. "
        + ("Later messages in the same conversation ask who speaks in given paragraphs. "
           if lean.session else "Other messages ask who speaks in given paragraphs. ")
        + "Reply with JSON only: no prose, no code fences, all on one line without indentation.",
        "STORY ANALYSIS (one entry per chapter, k = its chapter marker number, 1 when there "
        "is a single chapter):\n" + _body(ins.STORY_SYSTEM) + ins.CASTING_SYSTEM
        + "\n- Be complete: list every named person in the text, minor ones too (servants, crew, "
        "a named child), not only the main cast. Go through the text name by name.",
    ]
    if lean.events:
        parts.append(
            "SUMMARY METHOD: fill \"events\" before you write \"summary\". events = the 4 to 10 "
            "things that matter most in the chapter, in the order they happen in the text, each "
            "[paragraph number, \"who did what\"]. Always include any death, injury, crime, "
            "confession, reveal, decision, arrival or parting, and as the last one how the chapter "
            "ends. Then write the summary from these events only, in the same order, in 50 to 65 "
            "words (never above 75): the biggest event and the ending must be in it, said plainly "
            "(\"Carter drowns\", not \"the boat comes back empty\"). Call the narrator by name when "
            "the book gives it.")
    if lean.rules:
        parts.append(
            "SUMMARY RULES, from mistakes found in earlier summaries:\n"
            "- Done or not done: what a character only plans, offers, promises, fears, guesses or "
            "is told is written that way (\"plans to\", \"believes\", \"offers\"), never as a fact.\n"
            "- Right person: check who really did or said each thing, and who was there. If "
            "the text only says \"a man\" or \"another\", so does the summary.\n"
            "- What drives the story on must be in it: a threat and when it falls due, a plan, a "
            "secret told, who is after whom and why, who died and by whose hand. Drop scenery, "
            "small talk and routine to make room.\n"
            "- No cause, motive, place, number or time that the text does not state.\n"
            "- Text order: nothing told before what led to it.\n"
            "- The known cast shows in [ ] who each person was so far. Someone here who only shares "
            "a surname, title or job with one of them is a new person: use just the name this text "
            "gives (\"the engineer Hill\", not the known \"John Hill [gardener]\").\n"
            "- A character's name is what the book itself calls them most of the time (\"the duke\"), "
            "never a stage name, a disguise or a false identity: those are aliases.\n"
            "- Each sentence makes sense to someone who has only heard the sentences before it.")
    if lean.threads:
        parts.append(
            "- thread: the storyline this chapter continues: the id of a listed storyline, or "
            "\"new\". A storyline is one point-of-view character in one timeline. Decide from "
            "the text (who the narration follows, headings like 'NINE YEARS AGO'), never from "
            "chapter order. A chapter in a pack may continue a storyline of an earlier chapter "
            "of the pack: then give \"new\" and the same label.\n"
            "- label: \"<POV name>/<timeline>\". timeline = present for the main story, also "
            "when the whole book is told in the past tense or looking back; flashback = scenes "
            "set earlier than the main story, told inside it (headings like 'NINE YEARS AGO'); "
            "past = an earlier period shown on its own, like a prologue years before. Keep a "
            "storyline's label the same from chapter to chapter. POV name = the fullest name "
            "of the character the narration follows. First-person story: the narrator's name as the "
            "text gives it (never the word 'Narrator'); only if it is never given, 'Narrator'. "
            "Told from outside any one character, or moving between several characters within a "
            "scene: 'Omniscient'.\n"
            "- note: at most 80 words on where this chapter ENDS: who is present, where, what "
            "is going on, who spoke last. Only names from this text.")
    speaker = ins.SPEAKER_SYSTEM.replace(" Reply with JSON only.", "")
    if lean.session:
        speaker += (" Here the paragraphs are the [n] numbered ones of the chapter text earlier "
                    "in this conversation; the request lists the numbers to attribute.")
    parts.append("SPEAKERS:\n" + speaker + ins.DELIVERY_SYSTEM
                 + " Lines marked as context (the end of an earlier chapter) are never attributed."
                 + " Give a character's main name from the cast list, not a nickname or alias."
                 + " A quoted caption, a bracketed note such as [Copyright ...] and a chapter title "
                 "are not speech: leave them out."
                 + " A speaker the text does not name gets a short description from the text "
                 "('the talkative slave', 'a soldier'), never a cast name the text doesn't give "
                 "them. An epigraph (a quotation set before the chapter's story, often followed "
                 "by its source) is not spoken in the scene: leave it out."
                 " When a character tells a story over several paragraphs, every paragraph of "
                 "their narration is spoken by that teller, whoever it describes. A paragraph in "
                 "it that opens with someone's quoted words (“‘Come in,’ said he.) is spoken by "
                 "the person quoted. Answer for each of these paragraphs: never skip one because "
                 "its speaker is the same as before.")
    if lean.rules:
        parts[-1] += (" When the chapter names a person only after they have spoken, their "
                      "earlier lines get that name too, not 'the sailor' or 'the captain'.")
    if lean.prompt_json:
        parts.append(story_format(lean))
        parts.append(speaker_format(lean))
    return "\n\n".join(parts)


def story_format(lean: Lean) -> str:
    th = (', "thread": "T2" or "new", "label": "<POV>/<timeline>", "note": "..."'
          if lean.threads else "")
    if lean.compact:
        ev = '"events": [[<paragraph>, "<event>"]], ' if lean.events else ""
        return ('Story reply format: {"chapters": [{"k": 1, "story": true, ' + ev + '"summary": "...", '
                '"sections": ["<summary of [Section 1]>", "..."], "moods": ["..."], '
                '"cast": [["<name>", ["<alias>"], "<role>", "<voice_hint>", "<gender>", "<age>", '
                '["<fact>"]]]' + th + '}]}. "sections" is [] without [Section n] markers.')
    return ('Story reply format: {"chapters": [{"k": 1, "story": true, "summary": "...", '
            '"sections": [{"n": 1, "summary": "..."}], "mood_tags": ["..."], "characters": '
            '[{"name": "...", "aliases": ["..."], "role": "...", "voice_hint": "...", '
            '"gender": "...", "age": "...", "facts": ["..."]}]' + th + '}]}. '
            '"sections" is [] without [Section n] markers.')


def speaker_format(lean: Lean) -> str:
    if lean.compact:
        return ('Speaker reply format: {"s": [[<paragraph>, "<name>"], [<paragraph>, "<name>", '
                '"<tone>"]]}. Name = a name or alias from the cast list. Leave tone out when it is '
                'neutral. Leave out paragraphs whose speaker is unclear.')
    return ('Speaker reply format: {"speakers": [{"p": <paragraph>, "name": "...", '
            '"tone": "..."}]}. Leave out paragraphs whose speaker is unclear.')


def story_schema_wrapper(ins, n_sections: int, threads: bool) -> dict:
    """--json-schema for a story unit when prompt_json is off."""
    item = ins.story_schema(n_sections, casting=True)
    item["properties"]["k"] = {"type": "integer"}
    item["required"] = ["k", *item["required"]]
    if threads:
        item["properties"].update({"thread": {"type": "string", "maxLength": 20},
                                   "label": {"type": "string", "maxLength": 80},
                                   "note": {"type": "string", "maxLength": NOTE_CHARS}})
    return {"type": "object", "properties": {"chapters": {"type": "array", "items": item}},
            "required": ["chapters"]}


# ── The run ──────────────────────────────────────────────────────────────────

class Unit:
    """Chapters sent in one story turn (a pack), or one chapter whose story is
    split into production parts (big off)."""

    def __init__(self, chs: list[dict]):
        self.chs = chs
        self.session = str(uuid.uuid4())
        self.turns = 0
        self.pre: list | None = None       # speaker rows that came with the story reply
        self.offset: dict[int, int] = {}   # chapter -> first global paragraph number
        n = 0
        for c in chs:
            self.offset[c["chapter"]] = n
            n += len(c["paragraphs"])

    def gid(self, ch: int, i: int) -> int:
        return self.offset[ch] + i

    def local(self, g: int) -> tuple[int, int]:
        for c in reversed(self.chs):
            if g >= self.offset[c["chapter"]]:
                return c["chapter"], g - self.offset[c["chapter"]]
        raise KeyError(g)


class LeanRun:
    def __init__(self, ins, rt, chapters: list[dict], sink, lean: Lean,
                 seed: dict[int, dict] | None = None):
        """`seed`: finished records of earlier chapters of this book (chapter ->
        record) to continue from: their characters, storylines and speaker
        tails are loaded, no call is made for them and they are not rewritten."""
        self.seed = seed or {}
        self.ins, self.rt, self.sink = ins, rt, sink
        self.lean = lean.effective()
        self.chapters = chapters
        self.order = [c["chapter"] for c in chapters]
        self.title = {c["chapter"]: c.get("chapter_title") or f"ch {c['chapter']}" for c in chapters}
        self.records: dict[int, dict] = {}
        self.tails: dict[int, asyncio.Future] = {}
        self.cast_groups: list[list[dict]] = []
        self.system = system_prompt(ins, self.lean)

    def label(self, ch: int) -> str:
        return f"ch {ch} ({self.title.get(ch, '')[:40]})"

    # ── calls ──
    async def call(self, unit: Unit | None, user: str, schema: dict | None, validate, tag: str):
        """One validated reply: one retry on invalid output (in the session, a
        follow-up turn naming the error), then PermanentJobError."""
        I = self.ins
        last = None
        msg = user
        for attempt in range(2):
            sess = unit.session if (unit and self.lean.session) else None
            resume = bool(sess and unit.turns)
            try:
                out = await self.rt.turn(self.system, msg, session=sess, resume=resume,
                                         schema=None if self.lean.prompt_json else schema,
                                         effort="low" if self.lean.effort_low else "medium",
                                         tag=tag + ("/retry" if attempt else ""))
                if unit and self.lean.session:
                    unit.turns += 1
                return validate(out)
            except I.InvalidOutput as e:
                if unit and self.lean.session:
                    unit.turns += 1   # the bad reply is in the session now
                    msg = (f"That reply was not usable ({e}). Reply again to the last request "
                           "with the complete JSON only.")
                last = e
        raise I.PermanentJobError(f"invalid model output after retry: {last}")

    # ── story ──
    def chapter_text(self, unit: Unit, c: dict, part: list[int] | None, sections) -> str:
        paras = c["paragraphs"]
        number = self.lean.session

        def para(i):
            return f"[{unit.gid(c['chapter'], i)}] {paras[i]}" if number else paras[i]

        idx = part if part is not None else list(range(len(sections)))
        texts = ["\n\n".join(para(i) for i in range(a, b + 1))
                 for a, b in (sections[j] for j in idx)]
        if len(texts) == 1:
            return texts[0]
        return "\n\n".join(f"[Section {k}]\n\n{t}" for k, t in enumerate(texts, 1))

    async def story_unit(self, unit: Unit, cast: list[dict]) -> dict[int, list[dict]]:
        """Validated story outputs per chapter: {chapter: [one per part]}, each
        with the raw thread fields kept under '_thread'."""
        I = self.ins
        first = unit.chs[0]["chapter"]
        unit_words = I.text_words([p for c in unit.chs for p in c["paragraphs"]])
        head = [cast_line(cast, unit_words, I.grounded, I.alias_grounded, self.lean.rules)]
        shown_ids: set = set()
        if self.lean.threads:
            threads, fresh = fold_threads(self.records, self.order, first)
            shown = shown_threads(threads, fresh)
            shown_ids = {t.id for t in shown}
            head.append(threads_block(shown, fresh, self.label))
            unit.ctx = (threads, fresh, shown_ids)
        if self.lean.prev_summary:
            pos = self.order.index(first)
            prev = self.records.get(self.order[pos - 1]) if pos else None
            if prev and prev.get("ok") and prev.get("summary"):
                head.append(f"Previous chapter ({self.label(prev['chapter'])}) summary: "
                            f"{prev['summary']}")
        secs = {c["chapter"]: I.split_sections(c["paragraphs"]) for c in unit.chs}
        if len(unit.chs) == 1 and not self.lean.big:
            c = unit.chs[0]
            texts = ["\n\n".join(c["paragraphs"][a:b + 1]) for a, b in secs[c["chapter"]]]
            parts = I.split_parts(texts, I.PART_CHARS)
        else:
            parts = None
        out: dict[int, list[dict]] = {c["chapter"]: [] for c in unit.chs}

        def validator(expect: dict[int, int]):
            def v(raw):
                entries = raw.get("chapters") if isinstance(raw, dict) else None
                if not isinstance(entries, list):
                    if isinstance(raw, dict) and "summary" in raw and len(expect) == 1:
                        entries = [{**raw, "k": 1}]
                    else:
                        raise I.InvalidOutput("story: no chapters list")
                got, bad = {}, []
                for e in entries:
                    if not isinstance(e, dict):
                        continue
                    try:
                        k = int(e.get("k", 1))
                    except (TypeError, ValueError):
                        k = 1
                    if len(expect) == 1:     # one chapter asked: its entry whatever `k` says
                        k = next(iter(expect))
                    if k not in expect or k in got:
                        continue
                    prod = story_from_compact(e) if self.lean.compact else {
                        **e, "sections": e.get("sections") or []}
                    try:
                        st = validate_entry(I, prod, expect[k] if expect[k] > 1 else 0)
                    except I.InvalidOutput as err:  # this chapter is re-run on its own
                        bad.append(f"chapter {k}: {err}")
                        continue
                    st["_thread"] = {x: e.get(x) for x in ("thread", "label", "note")}
                    if self.lean.events:
                        st["_events"] = e.get("events") or []
                        if len(str(prod.get("summary") or "").split()) > I.SUMMARY_MAX_WORDS:
                            st["_long"] = True
                    got[k] = st
                if self.lean.one_turn and isinstance(raw.get("s"), list):
                    unit.pre = raw["s"]
                if not got:
                    raise I.InvalidOutput("story: no valid chapter entry"
                                          + (f" ({'; '.join(bad)[:150]})" if bad else ""))
                return got
            return v

        if parts is None:   # one turn for the whole unit
            blocks, expect = [], {}
            for k, c in enumerate(unit.chs, 1):
                s = secs[c["chapter"]]
                expect[k] = len(s)
                text = self.chapter_text(unit, c, None, s)
                blocks.append(f"=== Chapter {k} ===\n\n{text}" if len(unit.chs) > 1 else text)
            ask = (f"The {len(unit.chs)} chapters." if len(unit.chs) > 1 else "The chapter.")
            want = "Give the story analysis."
            nums = [unit.gid(c["chapter"], i) for c in unit.chs
                    for i in I.quoted_paragraphs(c["paragraphs"])] if self.lean.one_turn else []
            if nums:
                want += (' In the same object, after "chapters", add "s": the speaker rows, in the '
                         "speaker reply format, with the names of your cast lists, for paragraphs: "
                         + ", ".join(map(str, nums)))
            user = "\n\n".join(head + [ask] + blocks + [want])
            schema = story_schema_wrapper(I, max(expect.values()), self.lean.threads)
            got = await self.call(unit, user, schema, validator(expect), "story")
            await self.shorten(unit, got)
            for k, c in enumerate(unit.chs, 1):
                if k in got:
                    out[c["chapter"]].append(got[k])
            return out
        c = unit.chs[0]
        s = secs[c["chapter"]]
        for n, part in enumerate(parts, 1):
            label = f"Part {n} of {len(parts)} of the chapter." if len(parts) > 1 else "The chapter."
            text = self.chapter_text(unit, c, part, s)
            ph = head if (n == 1 or not self.lean.session) else []
            user = "\n\n".join(ph + [label, text, "Give the story analysis of this part."])
            nsec = len(part) if len(part) > 1 else 0
            schema = story_schema_wrapper(I, nsec, self.lean.threads)
            got = await self.call(unit, user, schema, validator({1: max(nsec, 1)}), "story")
            out[c["chapter"]].append({**got[1], "_part": part})
        return out

    async def shorten(self, unit: Unit, got: dict[int, dict]) -> None:
        """Summaries over the word cap would be cut mid-sentence: ask for
        shorter ones in the same session. If that fails they are cut as before."""
        I = self.ins
        long = [k for k, st in got.items() if st.pop("_long", False)]
        if not long or not self.lean.session:
            return

        def v(raw):
            new = {}
            for e in raw.get("chapters") or [] if isinstance(raw, dict) else []:
                if isinstance(e, dict) and e.get("k") in long:
                    s = str(e.get("summary") or "").strip()
                    if s and len(s.split()) <= I.SUMMARY_MAX_WORDS:
                        new[e["k"]] = s
            if set(new) != set(long):
                raise I.InvalidOutput(f"summaries must be under {I.SUMMARY_MAX_WORDS} words")
            return new
        try:
            new = await self.call(
                unit, f"The summary of chapter {', '.join(map(str, long))} is too long. Write it again "
                "in 50 to 65 words, keeping the biggest event and the ending. Reply as "
                '{"chapters": [{"k": 1, "summary": "..."}]}.', None, v, "shorten")
        except (I.PermanentJobError, RuntimeError):
            return
        for k, s in new.items():
            got[k]["summary"] = s

    async def finish_story(self, unit: Unit, c: dict, stories: list[dict], cast) -> dict:
        """Mirrors the end of insights.analyse_story."""
        I = self.ins
        paragraphs = c["paragraphs"]
        sections = I.split_sections(paragraphs)
        parts = [s.get("_part", list(range(len(sections)))) for s in stories]
        section_rows: list[dict] = []
        for part, st in zip(parts, stories):
            summaries = ([I._trim_words(st["summary"], I.SECTION_MAX_WORDS)] if len(part) == 1
                         else st["sections"])
            if not summaries:
                break
            section_rows += [{"end": sections[j][1], "summary": t} for j, t in zip(part, summaries)]
        if len(stories) == 1:
            summary = stories[0]["summary"]
        else:
            joined = "\n".join(f"{i}. {s['summary']}" for i, s in enumerate(stories, 1))
            summary = await self.call(
                None, I.SUMMARY_SYSTEM + "\n\nReply as {\"summary\": \"...\"}.\n\n" + joined,
                I.SUMMARY_SCHEMA, I.validate_summary, "summary")
        if not any(s["story"] for s in stories):
            return {"summary": summary, "characters": [], "mood_tags": [], "story": False,
                    "sections": []}
        characters = I.merge_characters([[{**x, "facts": []} for x in cast],
                                         *[s["characters"] for s in stories]])
        in_chapter = {x["name"].lower() for s in stories for x in s["characters"]}
        words = I.text_words(paragraphs)
        characters = [x for x in characters
                      if (x["name"].lower() in in_chapter
                          or any(a.lower() in in_chapter for a in x["aliases"]))
                      and any(I.grounded(n, words) for n in [x["name"], *x["aliases"]])]
        characters = [{**x, "aliases": [a for a in x["aliases"] if I.alias_grounded(a, words)]}
                      for x in characters]
        characters = I.ground_characters(characters, words)
        characters = I.settle_names(I.guard_names(characters, words, cast), paragraphs)
        moods: list[str] = []
        for s in stories:
            moods += [m for m in s["mood_tags"] if m not in moods]
        return {"summary": summary, "characters": characters, "mood_tags": moods[:3],
                "story": True, "sections": section_rows,
                "events": [e for s in stories for e in s.get("_events") or []]}

    # ── speakers ──
    def finish_speakers(self, raw: dict[int, str], paragraphs, cast, characters) -> dict[int, str]:
        """Mirrors the end of insights.analyse_speakers."""
        I = self.ins
        merged = I.merge_characters([cast, characters])
        words = I.text_words(paragraphs)
        allowed = I._known_names(cast) | I._known_names(characters)
        raw = {i: I.canonical_speaker(n, merged) for i, n in I.name_narrator(raw, merged).items()}
        teller = I.told_by(raw, paragraphs, cast)
        regular = I.recurring_speakers(raw, cast)
        sp = {i: I.guard_speaker(n, words, allowed) for i, n in raw.items()
              if n == teller or n in regular or I.speaker_here(n, words, merged)}
        sp = {i: I.canonical_speaker(n, merged) for i, n in sp.items() if n}
        sp = {i: I.tagged_speaker(paragraphs[i], merged) or n for i, n in sp.items()}
        sp = I.bracket_speaker(I.fill_speech_runs(sp, paragraphs), paragraphs)
        return I.narrator_lines(sp, paragraphs)

    async def speaker_unit(self, unit: Unit, cast, recs: dict[int, dict], tail_from: dict):
        """Never leaves a chapter unwritten or a tail future unset (a later
        chapter of the storyline awaits it)."""
        try:
            await self._speaker_unit(unit, cast, recs, tail_from)
        except Exception as e:  # noqa: BLE001
            for c in unit.chs:
                rec = recs[c["chapter"]]
                if "_t" in rec:
                    rec.update(speakers={}, speaker_error=f"{type(e).__name__}: {e}"[:300],
                               seconds=round(time.time() - rec.pop("_t"), 1))
                    self.write(rec)
        finally:
            for c in unit.chs:
                if not self.tails[c["chapter"]].done():
                    self.tails[c["chapter"]].set_result([])

    async def _speaker_unit(self, unit: Unit, cast, recs: dict[int, dict], tail_from: dict):
        I = self.ins
        story_chs = [c for c in unit.chs if recs[c["chapter"]].get("ok")
                     and recs[c["chapter"]].get("story")]
        quoted = {c["chapter"]: I.quoted_paragraphs(c["paragraphs"]) for c in story_chs}
        here = {x["name"].lower() for c in story_chs for x in recs[c["chapter"]]["characters"]}
        merged = I.merge_characters([cast, *[recs[c["chapter"]]["characters"] for c in story_chs]])
        words = I.text_words([p for c in story_chs for p in c["paragraphs"]])
        numbered = numbered_cast(merged, here, words, I.grounded)
        line = cast_line(numbered, words, lambda n, w: True, I.alias_grounded)
        tails = {}
        for c in story_chs:
            src = tail_from.get(c["chapter"])
            if src is not None and src in self.tails:
                t = await self.tails[src]
                if t:
                    tails[c["chapter"]] = (src, t)
        size = SPEAKER_TURN_LINES if self.lean.big else I.SPEAKER_PART_LINES
        raw: dict[int, dict[int, str]] = {c["chapter"]: {} for c in story_chs}
        delivery: dict[int, dict[int, dict]] = {c["chapter"]: {} for c in story_chs}
        stats = {c["chapter"]: {"requested": len(quoted[c["chapter"]]), "returned": 0,
                                "failed_parts": 0, "bad_rows": 0} for c in story_chs}

        def tail_text(ch):
            src, t = tails[ch]
            who = (f"Chapter {[x['chapter'] for x in unit.chs].index(ch) + 1}"
                   if len(unit.chs) > 1 else "this chapter")
            return (f"(context, not to be attributed: the end of {self.label(src)}, the previous "
                    f"chapter in the storyline of {who})\n" + "\n".join(t))

        def validator(allowed: set[int], dl: dict, st_key):
            def v(out):
                if self.lean.compact:
                    if not isinstance(out.get("s"), list):
                        raise I.InvalidOutput("speakers: no s list")
                    out, bad = rows_to_speakers(out["s"], numbered)
                    st_key["bad_rows"] += bad
                return I.validate_speakers(out, allowed, dl)
            return v

        # Turns: by global paragraph numbers in the session, or production-style
        # text blocks per chapter without it.
        if self.lean.session:
            jobs = [(c["chapter"], unit.gid(c["chapter"], i)) for c in story_chs
                    for i in quoted[c["chapter"]]]
            nturns = -(-len(jobs) // size) if jobs else 0
            per = -(-len(jobs) // nturns) if nturns else 0
            if unit.pre and jobs:
                dl, acc = {}, {"bad_rows": 0}
                try:
                    got = validator({g for _, g in jobs}, dl, acc)({"s": unit.pre})
                except I.InvalidOutput:
                    got = {}
                if len(got) >= 0.6 * len(jobs):   # else ask for them in turns of their own
                    nturns = 0
                    for g, name in got.items():
                        ch, i = unit.local(g)
                        raw[ch][i] = name
                        stats[ch]["returned"] += 1
                    for g, d in dl.items():
                        ch, i = unit.local(g)
                        delivery[ch][i] = d
            for t in range(nturns):
                chunk = jobs[t * per:(t + 1) * per]
                allowed = {g for _, g in chunk}
                dl: dict[int, dict] = {}
                head = []
                if t == 0:
                    head = [tail_text(ch) for ch in tails] + [line]
                else:
                    head = ["Same cast as before."]
                nums = ", ".join(str(g) for _, g in chunk)
                user = "\n\n".join(head + [f"Who speaks in paragraphs: {nums}"])
                acc = {"bad_rows": 0}
                try:
                    got = await self.call(unit, user, I.speaker_schema(True),
                                          validator(allowed, dl, acc), "speakers")
                except (I.PermanentJobError, RuntimeError):
                    for ch in {ch for ch, _ in chunk}:
                        stats[ch]["failed_parts"] += 1
                    continue
                for g, name in got.items():
                    ch, i = unit.local(g)
                    raw[ch][i] = name
                    stats[ch]["returned"] += 1
                for g, d in dl.items():
                    ch, i = unit.local(g)
                    delivery[ch][i] = d
                stats[chunk[0][0]]["bad_rows"] += acc["bad_rows"]
            paras_of = {c["chapter"]: c["paragraphs"] for c in story_chs}
            left = [(ch, g) for ch, g in jobs if unit.local(g)[1] not in raw[ch]
                    and paras_of[ch][unit.local(g)[1]].lstrip(" _*").startswith("“")]
            # In a one-call run a question for a few lines costs more than it finds.
            if self.lean.reask and len(left) >= (6 if self.lean.one_turn else 1):
                dl, acc = {}, {"bad_rows": 0}
                nums = ", ".join(str(g) for _, g in left)
                try:
                    got = await self.call(
                        unit, "Your replies left out these paragraphs, which open with speech. Give "
                        "one row for every one of them that is spoken, also when the speaker is the "
                        f"same as before or is telling a long story: {nums}", I.speaker_schema(True),
                        validator({g for _, g in left}, dl, acc), "speakers")
                except (I.PermanentJobError, RuntimeError):
                    got = {}
                for g, name in got.items():
                    ch, i = unit.local(g)
                    raw[ch][i] = name
                    stats[ch]["returned"] += 1
                    stats[ch]["reasked"] = stats[ch].get("reasked", 0) + 1
                for g, d in dl.items():
                    ch, i = unit.local(g)
                    delivery[ch][i] = d
        else:
            for c in story_chs:
                ch, paras, q = c["chapter"], c["paragraphs"], quoted[c["chapter"]]
                blocks = []
                for i in q:
                    ctx = ""
                    if i > 0 and (i - 1) not in q:
                        ctx = f"(context: {paras[i - 1][-I.CONTEXT_CHARS:]})\n"
                    blocks.append(f"{ctx}[{i}] {paras[i]}")
                big = 10 ** 9 if self.lean.big else I.SPEAKER_PART_CHARS
                for n, part in enumerate(I.split_parts(blocks, big, size)):
                    allowed = {q[j] for j in part}
                    head = ([tail_text(ch)] if (n == 0 and ch in tails) else []) + [line]
                    user = "\n\n".join(head + ["\n\n".join(blocks[j] for j in part)])
                    acc = {"bad_rows": 0}
                    try:
                        got = await self.call(None, user, I.speaker_schema(True),
                                              validator(allowed, delivery[ch], acc), "speakers")
                    except (I.PermanentJobError, RuntimeError):
                        stats[ch]["failed_parts"] += 1
                        continue
                    raw[ch].update(got)
                    stats[ch]["returned"] += len(got)
                    stats[ch]["bad_rows"] += acc["bad_rows"]
        met = cast   # grows chapter by chapter: earlier chapters of this pack count as known
        for c in unit.chs:
            ch = c["chapter"]
            rec = recs[ch]
            if c in story_chs:
                sp = self.finish_speakers(raw[ch], c["paragraphs"], met, rec["characters"])
                met = I.merge_characters([met, [{**x, "facts": []} for x in rec["characters"]]])
                rec.update(speakers={str(k): v for k, v in sorted(sp.items())},
                           delivery={str(k): v for k, v in sorted(delivery[ch].items())},
                           speaker_parts_failed=stats[ch]["failed_parts"],
                           speaker_lines_requested=stats[ch]["requested"],
                           speaker_lines_missing=stats[ch]["requested"] - stats[ch]["returned"],
                           speaker_bad_rows=stats[ch]["bad_rows"],
                           tail_from=tails[ch][0] if ch in tails else None)
                tail = make_tail(c["paragraphs"], sp, quoted[ch])
            else:
                rec.setdefault("speakers", {})
                tail = []
            if not self.tails[ch].done():
                self.tails[ch].set_result(tail)
            rec["seconds"] = round(time.time() - rec.pop("_t"), 1)
            self.write(rec)

    def write(self, rec: dict):
        self.sink.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.sink.flush()

    # ── book ──
    async def run(self):
        I = self.ins
        loop = asyncio.get_running_loop()
        for c in self.chapters:
            mark = getattr(I, "with_italic_marks", lambda p, _i: p)
            c["paragraphs"] = mark(c["paragraphs"], c.get("italic"))
            self.tails[c["chapter"]] = loop.create_future()
        words = [sum(len(p.split()) for p in c["paragraphs"]) for c in self.chapters]
        pending = []
        todo = []
        for c, w in zip(self.chapters, words):
            r = self.seed.get(c["chapter"])
            if r is not None and r.get("ok"):
                self.records[c["chapter"]] = r
                tail = []
                if r.get("story"):
                    self.cast_groups.append(r.get("characters") or [])
                    sp = {int(k): v for k, v in (r.get("speakers") or {}).items()}
                    tail = make_tail(c["paragraphs"], sp, I.quoted_paragraphs(c["paragraphs"]))
                self.tails[c["chapter"]].set_result(tail)
                continue
            if w < I.MIN_STORY_WORDS:   # front matter: no call, as production
                rec = self.base(c)
                rec.update(ok=True, summary="", sections=[], characters=[], mood_tags=[],
                           story=False, speakers={}, seconds=0.0)
                rec.pop("_t")
                self.records[c["chapter"]] = rec
                self.tails[c["chapter"]].set_result([])
                self.write(rec)
            else:
                todo.append((c, w))
        if self.lean.pack:
            budget = PACK_WORDS if self.lean.big else I.PART_CHARS // 6
            groups = pack_units([c for c, _ in todo], [w for _, w in todo], budget, PACK_MAX)
            units = [Unit([todo[i][0] for i in g]) for g in groups]
        else:
            units = [Unit([c]) for c, _ in todo]
        queue = list(units)
        while queue:
            unit = queue.pop(0)
            cast = I.merge_characters(self.cast_groups)
            recs = {c["chapter"]: self.base(c) for c in unit.chs}
            unit.ctx = ({}, set(), set())
            try:
                stories = await self.story_unit(unit, cast)
            except Exception as e:  # noqa: BLE001  (failures are part of the score)
                if len(unit.chs) > 1:   # a pack that failed: each chapter on its own
                    queue[0:0] = [Unit([c]) for c in unit.chs]
                    continue
                stories = {unit.chs[0]["chapter"]: []}
                recs[unit.chs[0]["chapter"]]["error"] = f"{type(e).__name__}: {e}"[:300]
            missing = [c for c in unit.chs if not stories.get(c["chapter"])]
            if missing and len(unit.chs) > 1:   # left out of a pack's reply: retry alone
                keep = [c for c in unit.chs if c not in missing]
                unit.chs = keep
                queue[0:0] = [Unit([c]) for c in missing]
            threads, fresh, shown_ids = unit.ctx
            threads = dict(threads)
            tail_from: dict[int, int] = {}
            for c in unit.chs:
                ch = c["chapter"]
                rec = recs[ch]
                if not stories.get(ch):
                    rec.update(ok=False, error=rec.get("error", "story: no output"),
                               seconds=round(time.time() - rec.pop("_t"), 1))
                    self.records[ch] = rec
                    self.tails[ch].set_result([])
                    self.write(rec)
                    continue
                try:
                    story = await self.finish_story(unit, c, stories[ch], cast)
                except Exception as e:  # noqa: BLE001
                    rec.update(ok=False, error=f"{type(e).__name__}: {e}"[:300],
                               seconds=round(time.time() - rec.pop("_t"), 1))
                    self.records[ch] = rec
                    self.tails[ch].set_result([])
                    self.write(rec)
                    continue
                rec.update(ok=True, **story)
                if self.lean.threads and story["story"]:
                    raw = stories[ch][-1]["_thread"]
                    tid, label, how = resolve_thread(threads, shown_ids, raw.get("thread"),
                                                     raw.get("label") or "", I._name_words)
                    names = [x["name"] for x in cast + story["characters"]] + \
                        [a for x in cast + story["characters"] for a in x.get("aliases", [])]
                    note = check_note(raw.get("note") or "", I.text_words(c["paragraphs"]),
                                      names, I.fact_grounded, I._name_words)
                    prev = threads.get(tid)
                    if prev and prev.id in fresh and prev.last not in {x["chapter"] for x in unit.chs}:
                        tail_from[ch] = prev.last
                    threads[tid] = Thread(tid, label, ch, note)
                    fresh = fresh | {tid}
                    shown_ids = shown_ids | {tid}
                    rec.update(thread_id=tid, thread_label=label, thread_how=how,
                               thread_pick=raw.get("thread"), thread_label_raw=raw.get("label"),
                               thread_note=note, note_dropped=bool(raw.get("note")) and not note,
                               threads_shown=len(unit.ctx[2]), threads_fresh=len(unit.ctx[1]))
                self.records[ch] = rec
                self.cast_groups.append(story["characters"])
                print(f"  {c['book']} ch{ch} story {round(time.time() - rec['_t'], 1)}s"
                      + (f" thread {rec.get('thread_id')} {rec.get('thread_label')} "
                         f"({rec.get('thread_how')})" if rec.get("thread_id") else ""), flush=True)
            live = [c for c in unit.chs if recs[c["chapter"]].get("ok")]
            if live:
                unit.chs = live
                pending.append(asyncio.create_task(
                    self.speaker_unit(unit, cast, recs, tail_from)))
        await asyncio.gather(*pending)

    def base(self, c: dict) -> dict:
        return {"book": c["book"], "chapter": c["chapter"], "chapter_title": c["chapter_title"],
                "prompt_version": getattr(self.ins, "PROMPT_VERSION", None),
                "lean": asdict(self.lean), "_t": time.time()}
