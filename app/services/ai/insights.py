"""Chapter insights: one model pass per chapter, shared by every listener.

Produces `chapter_insights` (summary, sections, characters, speakers,
mood_tags). Two kinds of call:

1. Story pass over the whole chapter (split into parts past ~5k tokens):
   summary, characters, moods, and one short summary per section (~1,500
   words, cut at scene breaks where possible; a section's `end` is its last
   paragraph index), so "so far in this chapter" can stop at the listener's
   paragraph. Multi-part chapters get one more small call that writes the
   summary from the part summaries.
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
from functools import lru_cache
from typing import Any, Awaitable, Callable

from app.services.ai.db_transfer import answers_pattern
from app.services.ai.jobs import AIRuntime, Job, PermanentJobError
from app.services.ai.provider import InvalidOutput

# Bump on every prompt or schema change; stored with each row so old rows can
# be found and regenerated.
MIN_STORY_WORDS = 100  # shorter chapters are front matter: no model call
PROMPT_VERSION = 8  # 2: story flag, grounding; 3: section summaries; 4: character facts;
                    # 5: italic paragraphs marked; 6: facts from italic thoughts count;
                    # 7: facts say what happened, not only who was involved;
                    # 8: gender/age per character, per-line tone (voice studio)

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
STORY_MAX_TOKENS = 2000  # 30 characters x 4 facts did not fit in 1000 (cut-off JSON)
CONTEXT_CHARS = 200
MAX_CAST_IN_PROMPT = 60
SUMMARY_MAX_WORDS = 80
SECTION_MAX_WORDS = 40
SECTION_KEEP_WORDS = 60     # what is stored: models run over the asked length
# Section length in words: aim for SECTION_WORDS, cut at a scene break between
# SECTION_MIN_WORDS and SECTION_MAX_LEN_WORDS when there is one.
SECTION_WORDS = 1500
SECTION_MIN_WORDS = 900
SECTION_MAX_LEN_WORDS = 2200

_QUOTE = re.compile(r'["“”«»]')
_SINGLE_OPEN = re.compile(r"(?:^|[\s(\[—–-])[‘'](?=\w)")


def _single_quoted(paragraphs: list[str]) -> bool:
    """British style (‘Well,’ she said): opening single quotes outnumber
    double-quoted paragraphs. Otherwise single quotes are nested or scare
    quotes (‘tch’)."""
    double = sum(1 for p in paragraphs if _QUOTE.search(p))
    return sum(1 for p in paragraphs if _SINGLE_OPEN.search(p)) > double


# Mind-speech some books print in brackets ([I like her,] Dross said.): a
# bracket of words ending in punctuation. Footnote marks ([1]) don't match.
_BRACKET_SPEECH = re.compile(r"\[[^\]\d][^\]]*[,.!?…—-]\]")


def quoted_paragraphs(paragraphs: list[str]) -> list[int]:
    """Indexes of paragraphs holding dialogue: double quotes (or guillemets)
    or bracketed speech, plus opening single quotes in a single-quoted chapter."""
    double = [i for i, p in enumerate(paragraphs)
              if _QUOTE.search(p) or _BRACKET_SPEECH.search(p)]
    if _single_quoted(paragraphs):
        single = [i for i, p in enumerate(paragraphs) if _SINGLE_OPEN.search(p)]
        return sorted(set(double) | set(single))
    return double


_OPENS = re.compile(r"^\s*(?:\(italic\)\s*)?[“\"«]")
_OPENS_SINGLE = re.compile(r"^\s*(?:\(italic\)\s*)?[‘']")
_CLOSING_SINGLE = re.compile(r"[’'](?![A-Za-z])")


def _left_open(p: str, single: bool) -> bool:
    """The paragraph ends inside a quotation: its last quote mark opens one."""
    if single:
        opens = [m.start() for m in re.finditer(r"(?:^|(?<=[\s(\[—–-]))[‘'](?=\w)", p)]
        closes = [m.start() for m in _CLOSING_SINGLE.finditer(p)]
        return bool(opens) and opens[-1] > max(closes, default=-1)
    marks = re.findall(r"[“”\"«»]", p)
    if not marks:
        return False
    if all(m == '"' for m in marks):
        return len(marks) % 2 == 1
    return marks[-1] in "“«"


def speech_runs(paragraphs: list[str]) -> list[list[int]]:
    """One speech over several paragraphs: by convention each paragraph opens
    a quotation and only the last one closes it. Returns runs of 2+ indexes."""
    single = _single_quoted(paragraphs)
    opens = _OPENS_SINGLE if single else _OPENS
    runs: list[list[int]] = []
    for i in range(len(paragraphs) - 1):
        if _left_open(paragraphs[i], single) and opens.search(paragraphs[i + 1]):
            if runs and runs[-1][-1] == i:
                runs[-1].append(i + 1)
            else:
                runs.append([i, i + 1])
    return runs


_INNER_SINGLE = re.compile(r"(?:^|[\s(\[—–“\"«-])[‘'](?=\w)")


def _retells(p: str, single: bool) -> bool:
    """The paragraph holds a quotation inside the speech (“‘Come in,’ said
    he.): the teller repeating someone else's words."""
    return bool(re.search(r"[“\"«]", p) if single else _INNER_SINGLE.search(p))


def fill_speech_runs(speakers: dict[int, str], paragraphs: list[str]) -> dict[int, str]:
    """A paragraph left without a speaker inside a multi-paragraph speech gets
    the speech's speaker (its most frequent, earliest on a tie). In a story
    told aloud, paragraphs with retold words (“‘Come in,’ said he.) may carry
    the quoted person's name, so they don't count: with no other line to go
    by, the blanks stay blank. A speaker the model gave is never replaced: a
    missing closing quote in the book (Monte Cristo: Villefort's speech, then
    "cried Dantès") would otherwise move the next speaker's line to the wrong
    voice."""
    single = _single_quoted(paragraphs)
    out = dict(speakers)
    for run in speech_runs(paragraphs):
        names = [speakers[i] for i in run
                 if speakers.get(i) and not _retells(paragraphs[i], single)]
        if not names:
            continue
        best = max(names, key=lambda n: (names.count(n), -names.index(n)))
        for i in run:
            out.setdefault(i, best)
    return out


_OTHER_PERSON = {"mrs", "miss", "ms", "madame", "mme", "mademoiselle", "mlle", "lady", "dame",
                 "old", "young", "elder", "younger", "junior", "jr", "senior", "sr", "widow",
                 "father", "mother", "son", "daughter", "uncle", "aunt", "brother", "sister",
                 "wife", "husband", "grandfather", "grandmother", "cousin", "nephew", "niece"}


# \w leaves out Hindi vowel signs: it would find राम's letters inside परशुराम.
_ANY_WORD = r"[\w\u0900-\u0963'’-]+"


def canonical_speaker(name: str, cast: list[dict]) -> str:
    """One name per character, so a renderer keeps one voice: an alias becomes
    its character's name, and a name whose words all sit in exactly one longer
    cast name becomes that name ("Yerin" -> "Yerin Arelius", "Lindon" -> "Wei
    Shi Lindon"). Two longer candidates ("Weasley") leave it unchanged. The
    cast itself isn't merged this way (Redmoon / Herald Redmoon stay apart)."""
    low = name.lower()
    for c in cast:
        if low == c["name"].lower():
            break
        if low in {a.lower() for a in c.get("aliases", [])}:
            return c["name"]
    # Every word counts here, titles too: "Old Dantès" (the father) is not
    # inside "Edmond Dantès".
    if not _name_words(name):
        return name
    words = set(re.findall(_ANY_WORD, low))
    longer = {}
    short = [c["name"] for c in cast if short_form(c["name"], name)]
    if len(short) == 1 and low not in {c["name"].lower() for c in cast}:
        return short[0]
    for c in cast:
        other = set(re.findall(_ANY_WORD, c["name"].lower()))
        # "Mrs. Joe Gargery" is Joe's wife: a word naming another person
        # (a woman's title, kin, old/young) is never added.
        # Such a name still counts as a candidate: "Dantès" with "Edmond Dantès"
        # and "Old Dantès" in the cast could be either, so it stays.
        if c["name"].lower() != low and words < other:
            longer[c["name"].lower()] = (c["name"], bool((other - words) & _OTHER_PERSON))
    if len(longer) == 1:
        full, other_person = next(iter(longer.values()))
        return name if other_person else full
    return name


def bracket_speaker(speakers: dict[int, str], paragraphs: list[str]) -> dict[int, str]:
    """Bracketed mind-speech belongs to one voice in a book (Cradle: Dross).
    When every bracketed line the model attributed in this chapter has the
    same speaker (at least two), the untagged bracketed lines get it too."""
    marked = [i for i, p in enumerate(paragraphs)
              if _BRACKET_SPEECH.search(p) and not _QUOTE.search(p)]
    names = {speakers[i] for i in marked if i in speakers}
    if len(names) != 1 or sum(1 for i in marked if i in speakers) < 2:
        return speakers
    who = names.pop()
    return {**speakers, **{i: who for i in marked if i not in speakers}}


NARRATOR = "Narrator"
_SAY = ("said|asked|replied|whispered|shouted|muttered|called|answered|snapped|yelled|"
        "murmured|added|cried|told|began|admitted|agreed|lied|repeated|insisted|"
        "managed|croaked|breathed|demanded|offered|countered|protested")
_FIRST_PERSON = re.compile(rf"\bI\s+(?:{_SAY})\b|\b(?:{_SAY})\s+I\b")
_QUOTED_SPAN = re.compile(r"“[^”]*”?|\"[^\"]*\"?|«[^»]*»?|\[[^\]]*\]")


def narrator_lines(speakers: dict[int, str], paragraphs: list[str]) -> dict[int, str]:
    """First-person books: a dialogue line the model left blank whose
    narration says "I said" (outside the quotes) is the narrator's, read in
    the narrator's voice. Inside quotes ("I said no!") it proves nothing."""
    out = dict(speakers)
    for i in quoted_paragraphs(paragraphs):
        if i not in out and _FIRST_PERSON.search(_QUOTED_SPAN.sub(" ", paragraphs[i])):
            out[i] = NARRATOR
    return out


# ── Schemas (sent to the model's JSON mode and enforced here) ────────────────

# Length limits are enforced while the model generates (Ollama and vLLM guided
# decoding), so a field that starts repeating itself is cut short instead of
# using up max_tokens and truncating the JSON. Validation trims further.
_TEXT = lambda n: {"type": "string", "maxLength": n}  # noqa: E731

STORY_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": _TEXT(700),
        "characters": {
            "type": "array",
            "maxItems": 30,
            "items": {
                "type": "object",
                "properties": {
                    "name": _TEXT(60),
                    "aliases": {"type": "array", "maxItems": 6, "items": _TEXT(60)},
                    "role": _TEXT(80),
                    "voice_hint": _TEXT(80),
                    "facts": {"type": "array", "maxItems": 4, "items": _TEXT(160)},
                },
                "required": ["name", "role", "facts"],
            },
        },
        "mood_tags": {"type": "array", "maxItems": 3, "items": {"type": "string", "enum": list(MOODS)}},
        "story": {"type": "boolean"},
        "sections": {
            "type": "array",
            "maxItems": 12,
            "items": {
                "type": "object",
                "properties": {"n": {"type": "integer"}, "summary": _TEXT(320)},
                "required": ["n", "summary"],
            },
        },
    },
    "required": ["summary", "characters", "mood_tags", "story"],
}

SPEAKER_SCHEMA = {
    "type": "object",
    "properties": {
        "speakers": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"p": {"type": "integer"}, "name": _TEXT(60)},
                "required": ["p", "name"],
            },
        }
    },
    "required": ["speakers"],
}

SUMMARY_SCHEMA = {
    "type": "object",
    "properties": {"summary": _TEXT(700)},
    "required": ["summary"],
}

STORY_SYSTEM = (
    "You analyse one chapter of a novel for an audiobook app. Reply with JSON only.\n"
    f"- summary: at most {SUMMARY_MAX_WORDS} words, past tense, what happens in THIS text. "
    "Never guess at later events.\n"
    "- characters: everyone who appears or is named. name = the fullest name used; "
    "reuse the exact name from the known cast when it is the same person. "
    "aliases = other names or titles used for them. role = a few words. "
    "voice_hint = a few words on how they would sound (age, gender, manner), or ''. "
    "facts = 0 to 4 short facts this text states about them, each naming the people "
    "involved: relationships ('Vin's half-brother'), what they did or had done to them "
    "('beat Vin', 'escaped the Pits of Hathsin'), abilities shown. Each fact says what: "
    "'Lindon taught her to read', never just 'was taught by Lindon'. Only what this text "
    "says; no guesses.\n"
    f"- mood_tags: 0 to 3 from exactly this list: {', '.join(MOODS)}.\n"
    "- story: false when this text is not part of the story itself: title page, "
    "copyright, contents, dedication, a preface or introduction by someone else, "
    "acknowledgements, about the author, adverts, a licence, or a part-title page "
    "holding only an epigraph. Otherwise true.\n"
    "- Paragraphs starting (italic) are printed in italics in the book: an epigraph, "
    "letter, journal excerpt or a character's thoughts or memories. In the summary, never "
    "tell an epigraph or journal excerpt as an event of this chapter. Characters and facts "
    "they mention still count (a memory like 'Reen left her' is a fact about Reen).\n"
    "- sections: only if the text contains [Section n] markers: one entry per marker, "
    f"{{n, summary}}, at most {SECTION_MAX_WORDS} words, past tense, only what happens in "
    "that section. Do not split a section further. Without markers, give []."
)

# Optional, for audio rendering (studio): how each line is said. The
# emotions are the studio's Drama 3 direction keys (book_queue.py TAG).
EMOTIONS = ("neutral", "happy", "amused", "excited", "affectionate", "sad", "grief", "fear",
            "anxious", "angry", "contempt", "sarcastic", "surprised", "confused", "determined",
            "tender", "suspense", "solemn", "urgent")
VOLUMES = ("whisper", "normal", "shout")
# One short field per line, so delivery costs ~5 output tokens, not ~18 for
# three JSON fields: "<emotion>[ 2|3][ whisper|shout]", e.g. "neutral",
# "angry 3 shout", "fear whisper". Intensity 1 and normal volume are implied.
TONES = tuple(f"{e}{n}{v}" for e in EMOTIONS for n in ("", " 2", " 3")
              for v in ("", " whisper", " shout") if not (e == "neutral" and n))
DELIVERY_SYSTEM = (
    "\nAlso give tone = how the line is said: an emotion (" + ", ".join(EMOTIONS) + "), "
    "then 2 or 3 if it is strong (nothing if slight), then whisper or shout if the volume "
    "is not normal. Examples: neutral; angry 3 shout; fear whisper; amused 2. Judge from "
    "the spoken words and the narration around them ('she snapped', 'he whispered'). "
    "Most lines are neutral."
)
SPEAKER_DELIVERY_TOKENS = 8  # per line, on top of SPEAKER_TOKENS_PER_LINE

CASTING_SYSTEM = (
    "\n- gender and age, for casting voices: gender = male, female or unknown, from "
    "pronouns and words in the text; age = child, young, adult, old or unknown. Never "
    "guess from the name alone."
)
GENDERS = ("male", "female", "unknown")
AGES = ("child", "young", "adult", "old", "unknown")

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


def _trim_section(text: str) -> str:
    """A section summary a little over the asked length is kept whole; a longer
    one stops at a sentence, never in the middle of one."""
    if len(text.split()) <= SECTION_KEEP_WORDS:
        return text
    head = " ".join(text.split()[:SECTION_KEEP_WORDS])
    ends = [m.end() for m in re.finditer(r"[.!?][”’\"']?(?=\s)", head + " ")]
    return head[:ends[-1]] if ends else _trim_words(text, SECTION_MAX_WORDS)


def _trim_words(text: str, n: int = SUMMARY_MAX_WORDS) -> str:
    words = text.split()
    return text if len(words) <= n else " ".join(words[:n]).rstrip(",;:") + "…"


def validate_story(out: dict, n_sections: int = 0) -> dict:
    """`n_sections`: how many [Section n] markers the text had. Section
    summaries are an extra: a wrong or missing list never fails the chapter,
    it comes back as sections=None and the caller stores what it can."""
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
            "facts": [f for f in (_clean_str(x, 160) for x in (
                c.get("facts") if isinstance(c.get("facts"), list) else [])) if f][:4],
        })
        # Casting fields, when asked for (story_schema(casting=True)).
        for key, allowed in (("gender", GENDERS), ("age", AGES)):
            v = str(c.get(key) or "").lower()
            if v in allowed:
                characters[-1][key] = v
    moods = out.get("mood_tags")
    if not isinstance(moods, list):
        raise InvalidOutput("story: mood_tags is not a list")
    mood_tags = []
    for m in moods:
        m = _clean_str(m).lower()
        if m in MOODS and m not in mood_tags:
            mood_tags.append(m)
    story = out.get("story", True)
    return {"summary": _trim_words(summary), "characters": characters,
            "mood_tags": mood_tags[:3], "story": story is not False,
            "sections": _sections(out.get("sections"), n_sections)}


def _sections(raw: Any, n: int) -> list[str] | None:
    """Summaries for markers 1..n, matched by number (extras ignored), or
    None when any is missing. Plain strings are accepted only as exactly n."""
    if not n or not isinstance(raw, list):
        return None
    by_n: dict[int, str] = {}
    if raw and all(isinstance(x, str) for x in raw):
        if len(raw) != n:
            return None
        by_n = {i: x for i, x in enumerate(raw, 1)}
    else:
        for x in raw:
            if not isinstance(x, dict):
                continue
            try:
                k = int(x.get("n"))
            except (TypeError, ValueError):
                continue
            text = _clean_str(x.get("summary"), 1000)
            if 1 <= k <= n and text and k not in by_n:
                by_n[k] = text
    if len(by_n) != n:
        return None
    return [_trim_section(_clean_str(by_n[k], 1000)) for k in range(1, n + 1)]


def speaker_schema(delivery: bool = False) -> dict:
    if not delivery:
        return SPEAKER_SCHEMA
    schema = json.loads(json.dumps(SPEAKER_SCHEMA))
    item = schema["properties"]["speakers"]["items"]
    item["properties"]["tone"] = {"type": "string", "enum": list(TONES)}
    item["required"] = ["p", "name", "tone"]
    return schema


def delivery_of(item: dict) -> dict | None:
    """{emotion, intensity 1-3, volume} from one speaker item's tone, or None."""
    words = str(item.get("tone") or "").lower().split()
    if not words or words[0] not in EMOTIONS:
        return None
    rest = words[1:]
    intensity = int(rest.pop(0)) if rest and rest[0] in ("2", "3") else 1
    volume = rest[0] if rest and rest[0] in VOLUMES else "normal"
    return {"emotion": words[0], "intensity": intensity, "volume": volume}


def validate_speakers(out: dict, allowed: set[int],
                      delivery: dict[int, dict] | None = None) -> dict[int, str]:
    """Speakers by paragraph; with a `delivery` dict, also fills it."""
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
        if delivery is not None and p in allowed:
            d = delivery_of(it)
            if d:
                delivery[p] = d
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


_SCENE_BREAK = re.compile(r"^[\s*#~•·_=—–-]{1,20}$|^(?:\*\s*){3,}$")


def is_scene_break(text: str) -> bool:
    """A paragraph that only separates scenes: '* * *', '#', '~~~', '—'."""
    t = text.strip()
    return bool(t) and len(t) <= 20 and bool(_SCENE_BREAK.match(t))


def split_sections(paragraphs: list[str]) -> list[tuple[int, int]]:
    """Consecutive (start, end) paragraph ranges, end inclusive, of about
    SECTION_WORDS words. A section ends just before a scene break once it has
    SECTION_MIN_WORDS; past SECTION_WORDS it ends at once unless a break is
    coming before SECTION_MAX_LEN_WORDS. A short tail joins the last section."""
    n = len(paragraphs)
    if not n:
        return []
    words = [len(p.split()) for p in paragraphs]

    def break_ahead(j: int, budget: int) -> bool:
        while j < n and budget > 0:
            if is_scene_break(paragraphs[j]):
                return True
            budget -= words[j]
            j += 1
        return False

    sections: list[tuple[int, int]] = []
    start = size = 0
    for i in range(n - 1):
        size += words[i]
        if ((size >= SECTION_MIN_WORDS and is_scene_break(paragraphs[i + 1]))
                or size >= SECTION_MAX_LEN_WORDS
                or (size >= SECTION_WORDS
                    and not break_ahead(i + 1, SECTION_MAX_LEN_WORDS - size))):
            sections.append((start, i))
            start, size = i + 1, 0
    if sections and sum(words[start:]) < SECTION_MIN_WORDS // 2:
        sections[-1] = (sections[-1][0], n - 1)
    else:
        sections.append((start, n - 1))
    return sections


# Words that don't identify anyone on their own ("Mr. Bennet" must not match
# on "Mr.").
_NAME_STOPWORDS = {
    "the", "a", "an", "of", "and", "mr", "mrs", "miss", "ms", "dr", "sir", "ser",
    "lord", "lady", "king", "queen", "prince", "princess", "master", "mister",
    "madam", "captain", "father", "mother", "uncle", "aunt", "old", "young", "elder",
}


# ── Hindi names. Books print endings on the name (मन्थराको, नारदजीने), honorifics
# before it (श्रीराम), and spell one nasal two ways (अङ्गद, अंगद).
_HINDI = re.compile(r"[\u0900-\u0963\u0970-\u097f]+")
_HINDI_ENDING = re.compile(r"(?:को|का|के|की|से|ने|में|पर|तक|भी|ही|द्वारा|सहित|जी)$")
_HINDI_STOPWORDS = {
    "श्री", "राजा", "रानी", "महाराज", "महारानी", "राजकुमार", "राजकुमारी", "देव", "देवी", "मुनि",
    "ऋषि", "महर्षि", "ब्रह्मर्षि", "राजर्षि", "माता", "पिता", "भाई", "पुत्र", "पुत्री", "पत्नी", "एक",
    "को", "का", "के", "की", "से", "ने", "में", "पर", "और", "वह", "वे",
}


def _hindi_form(word: str) -> str:
    """One spelling for matching: अङ्गद = अंगद, हनुमान् = हनुमान, श्रीराम = राम."""
    word = re.sub(r"[ङञणनम]्(?=[क-ह])", "ं", word).replace("ँ", "ं").rstrip("्")
    return word[4:] if word.startswith("श्री") and len(word) > 6 else word


_HINDI_STOP_FORMS = {_hindi_form(w) for w in _HINDI_STOPWORDS}


def hindi_stem(word: str) -> str:
    """One form for search: every ending off (हनुमान्जीने, हनुमान = हनुमान)."""
    while (m := _HINDI_ENDING.search(word)) and m.start() > 1:
        word = word[:m.start()]
    return _hindi_form(word)


def _hindi_text_words(text: str) -> set[str]:
    """Every word, and what is left of it without each ending."""
    out = set()
    for w in set(_HINDI.findall(text)):
        out.add(_hindi_form(w))
        while (m := _HINDI_ENDING.search(w)) and m.start() > 1:
            w = w[:m.start()]
            out.add(_hindi_form(w))
    return out


@lru_cache(maxsize=8192)
def _hindi_name_words(name: str) -> frozenset[str]:
    found = _HINDI.findall(name)
    if not found:
        return frozenset()        # asked for every English name too: keep it cheap
    words = {_hindi_form(re.sub(r"(?<=..)जी$", "", w)) for w in found}
    return frozenset(w for w in words if len(w) > 1 and w not in _HINDI_STOP_FORMS)


def _name_words(name: str) -> set[str]:
    return {w for w in re.findall(r"[a-z][a-z'’-]+", name.lower())
            if len(w) > 2 and w not in _NAME_STOPWORDS} | _hindi_name_words(name)


def text_words(paragraphs: list[str]) -> set[str]:
    text = "\n".join(paragraphs)
    return set(re.findall(r"[a-z][a-z'’-]+", text.lower())) | _hindi_text_words(text)


_TITLE_OF = re.compile(r"(?:the )?(king|queen|prince|princess|duke|duchess|lord|lady) of ")


def grounded(name: str, words: set[str]) -> bool:
    """A name (or label like "guard") counts when one of its words is in the
    text. So does the title of a "King of Hearts" the text only calls "the King"."""
    title = _TITLE_OF.match(name.lower())
    return bool(_name_words(name) & words) or bool(title and title.group(1) in words)


_PROPER = re.compile(r"(?<![.!?]\s)(?<!^)\b([A-Z][a-z'’-]{2,})")


def fact_grounded(fact: str, words: set[str]) -> bool:
    """Every capitalised word inside a fact (names, places, titles) must be in
    the chapter text. Catches facts the model brings from other books:
    "Darrow escaped the Pits of Hathsin" in Red Rising (Hathsin is Mistborn)."""
    for w in _PROPER.findall(fact):
        if w.lower() not in words and w.lower().rstrip("'’s") not in words:
            return False
    return True


# "was taught by Lindon": a verb that needs a what (taught what? told what?)
# with only who did it. Answers built on it overstate it ("Lindon was her
# teacher"); the prompt asks for the what, but Qwen3-30B still wrote this one.
_VAGUE_FACT = re.compile(
    r"^(?:was|were|is|has been|had been|got)\s+(?:taught|trained|told|shown|given|asked|"
    r"offered|promised|sent|ordered|instructed|helped)\s+by\s+[\w' .-]+\.?$", re.I)


def fact_vague(fact: str) -> bool:
    return bool(_VAGUE_FACT.match(fact.strip()))


def ground_characters(characters: list[dict], words: set[str]) -> list[dict]:
    """Drop ungrounded and vague facts; keep the character."""
    return [{**c, "facts": [f for f in c.get("facts", [])
                            if fact_grounded(f, words) and not fact_vague(f)]}
            for c in characters]


MAX_ALIASES = 8  # per character, after merging


def alias_grounded(alias: str, words: set[str]) -> bool:
    """An alias is kept for a chapter only when all of its name words are in
    that chapter's text ("Aunt Charity" needs "charity"; "the Phoenix" needs
    "phoenix"). Stricter than `grounded`, which accepts any one word."""
    w = _name_words(alias)
    return bool(w) and w <= words


_TOKEN = re.compile(r"[A-Za-z][A-Za-z'’-]*")


def name_in_text(name: str, words: set[str]) -> str:
    """`name` cut down to the words this chapter's text uses: "Bertha Mason"
    in a chapter that only says "Mason" gives "Mason". Titles stay ("Mr.
    Mason"). '' when no identifying word is left."""
    kept = []
    for tok in name.split():
        core = _TOKEN.search(tok)
        w = core.group(0).lower().rstrip("'’s") if core else ""
        if w and (w in words or core.group(0).lower() in words or w in _NAME_STOPWORDS):
            kept.append(tok)
        elif _HINDI.search(tok) and _hindi_name_words(tok) <= words:
            kept.append(tok)
    out = " ".join(kept).strip(" ,;:-")
    out = re.sub(r"(?:\s+(?:the|a|an|of|in|on|at|with|and|to|from|who))+$", "", out)
    if re.match(r"(?:(?:the|a|an)\s+)?(?:of|in|on|at|with|from)\s", out):
        return ""   # "a supporter of Hill" without "supporter" would name Hill
    return out if _name_words(out) else ""


def _known_names(cast: list[dict]) -> set[str]:
    """Lower-case names and aliases, each with and without a leading "the"
    ("Time Traveller" is the known "The Time Traveller")."""
    names = {n.lower() for c in cast for n in [c.get("name", ""), *c.get("aliases", [])] if n}
    return names | {n[4:] for n in names if n.startswith("the ")} | {f"the {n}" for n in names}


def short_form(a: str, b: str) -> bool:
    """"Huck Finn" and "Huckleberry Finn": same last name, and one first name
    is the start of the other."""
    x, y = a.lower().split(), b.lower().split()
    if len(x) != 2 or len(y) != 2 or x[1] != y[1] or x[0] == y[0]:
        return False
    s, t = sorted((x[0], y[0]), key=len)
    return len(s) >= 3 and s.isalpha() and t.startswith(s)


def guard_names(characters: list[dict], words: set[str], cast: list[dict]) -> list[dict]:
    """Spoiler guard: every stored name must be in this chapter's text or the
    known cast from earlier chapters. Models fill in names they know from
    their training (Qwen 4 called Jane Eyre's visitor Mason "Bertha Mason" in
    chapter 19; the book names her in chapter 26). Such a name becomes a
    grounded alias or the grounded part of it; with neither, the character
    is dropped. Renamed entries that land on another's name are merged."""
    known = _known_names(cast)
    out: list[dict] = []
    by_name: dict[str, dict] = {}
    for c in characters:
        name = c["name"]
        if name.lower() not in known:
            same = [k["name"] for k in cast if short_form(k["name"], name)]
            name = same[0] if len(same) == 1 else name
        if name.lower() not in known and not alias_grounded(name, words):
            alt = next((a for a in c.get("aliases", []) if alias_grounded(a, words)), "")
            name = alt or name_in_text(name, words)
            if not name:
                continue
        aliases = [a for a in c.get("aliases", []) if a.lower() != name.lower()]
        hit = by_name.get(name.lower())
        if hit:
            hit["facts"] += [f for f in c.get("facts", []) if f not in hit["facts"]]
            hit["aliases"] += [a for a in aliases if a not in hit["aliases"]]
            continue
        entry = {**c, "name": name, "aliases": aliases, "facts": list(c.get("facts", []))}
        by_name[name.lower()] = entry
        out.append(entry)
    return out


def title_here(name: str, words: set[str]) -> bool:
    """A speaker known only by title ("the king", "the old captain") whom the
    text calls just that."""
    toks = [t for t in re.findall(r"[a-z'’-]+", name.lower()) if t not in ("the", "a", "an")]
    toks += [_hindi_form(t) for t in _HINDI.findall(name)]
    return bool(toks) and not _name_words(name) and all(t in words for t in toks)


def guard_speaker(name: str, words: set[str], allowed: set[str]) -> str:
    """The speaker name to store, under the same rule as `guard_names`."""
    if name.lower() in allowed or alias_grounded(name, words) or title_here(name, words):
        return name
    return name_in_text(name, words)


def speaker_here(name: str, words: set[str], cast: list[dict]) -> bool:
    """Whether a speaker the model named can be in this chapter: the text uses
    the name, or another name of the same character. A king met earlier as
    "Wilhelm von Ormstein" still speaks where the text only says "the King of
    Bohemia". An alias with no capitalised word ("the woman") proves nothing."""
    if grounded(name, words) or title_here(name, words):
        return True
    low = name.lower()
    for c in cast:
        names = [c["name"], *c.get("aliases", [])]
        if low in {n.lower() for n in names}:
            if re.search(r"\bnarrator\b", c.get("role") or "", re.I):
                return True     # a book's "I" speaks in chapters that never name them
            return any((re.search(r"\b(?!The\b)[A-Z]", n) or _HINDI.search(n))
                       and alias_grounded(n, words) for n in names)
    return False


def recurring_speakers(speakers: dict[int, str], cast: list[dict]) -> set[str]:
    """Characters met in earlier chapters who are given three or more lines
    here. The text may only say "the captain" or "my mother", so their name
    need not be in it; one or two such lines are more likely a leak."""
    names, known = list(speakers.values()), _known_names(cast)
    return {n for n in set(names) if names.count(n) >= 3 and n.lower() in known}


_TAG_AFTER = re.compile(
    rf"^\s*“[^”]*”\s*(?:(?:{_SAY})\s+(?P<a>{{name}})|(?P<b>{{name}})\s+(?:{_SAY}))\b".replace(
        "{name}", r"(?:[Tt]he |Mr\. |Mrs\. |Miss |Dr\. |Lord |Lady )?[A-Z][\w’'-]+(?: [A-Z][\w’'-]+)*"))


def tagged_speaker(paragraph: str, cast: list[dict]) -> str:
    """The cast member the text itself names right after the opening quote
    (“...,” said Alice / “...,” Alice replied). '' when there is no such tag or
    the name could mean more than one of the cast."""
    m = _TAG_AFTER.match(paragraph)
    if not m:
        return ""
    said = re.sub(r"^the ", "", (m["a"] or m["b"]).lower())
    hits = {c["name"] for c in cast for n in [c["name"], *c.get("aliases", [])]
            if re.sub(r"^the ", "", n.lower()) == said}
    # "Holmes" is also part of "Mycroft Holmes": then the tag settles nothing.
    near = {c["name"] for c in cast if said in re.findall(r"[\w’'-]+", c["name"].lower())}
    return hits.pop() if len(hits) == 1 and len(hits | near) == 1 else ""


def told_by(speakers: dict[int, str], paragraphs: list[str], cast: list[dict]) -> str:
    """The first-person narrator, when the model names them and the text never
    does (Dr. Watson in a story that only says "I"): at least two "I said"
    lines, at least four in five given to one known character. Also a character telling their tale
    inside quotes for a whole chapter: every line is theirs, and says "I" at
    least twice. '' otherwise."""
    quoted = set(quoted_paragraphs(paragraphs))
    names = [n for i, n in speakers.items() if i in quoted
             and _FIRST_PERSON.search(_QUOTED_SPAN.sub(" ", paragraphs[i]))]
    tale = {n for i, n in speakers.items() if i in quoted}
    if len(names) < 2 and len(tale) == 1:
        names = [n for i, n in speakers.items() if i in quoted
                 and re.search(r"\bI\b", paragraphs[i])]
    name = max(set(names), key=names.count, default="")
    n = names.count(name)
    if n < 2 or n < 0.8 * len(names) or name.lower() not in _known_names(cast):
        return ""
    return name


def _contains_name(label: str, name: str) -> bool:
    """`label` is `name` or holds all of its words ("Aunt Charity" ⊇ "Charity",
    "Wei Shi Kelsa" ⊇ "Kelsa")."""
    if label.lower() == name.lower():
        return True
    nw = _name_words(name)
    return bool(nw) and nw <= _name_words(label)


_DESCRIBED = re.compile(r"(?:[Tt]he |[Aa]n? |[Mm]y |[Hh]is |[Hh]er |[A-Z][\w’'-]*[’']s? )?"
                        r"[a-z][\w’'-]*(?:[ ,]+[a-z][\w’'-]*)*$")
_TITLE_ONLY = {"professor", "doctor", "commander", "colonel", "major", "general", "lieutenant",
               "sergeant", "judge", "inspector", "count", "countess", "baron", "duke", "duchess",
               "madame", "monsieur", "reverend", "majesty", "highness", "excellency", "grandfather",
               "grandmother", "brother", "sister", "your", "his", "her", "narrator"}


def proper_name(name: str, aliases: list[str]) -> str:
    """The real name among the aliases of a character first met under a
    description ("the submarine commander" -> "Captain Nemo"). '' when the
    name is a real one already or no alias is one."""
    if not _DESCRIBED.match(name):
        return ""
    for a in aliases:
        toks = a.split()
        if (toks and all(t[0].isupper() or t in ("de", "la", "of", "von", "van", "du") for t in toks)
                and toks[0] not in ("The", "A", "An") and _name_words(a) - _TITLE_ONLY
                and not _name_words(a) & _name_words(name)):
            return a
    return ""


def settle_names(characters: list[dict], paragraphs: list[str]) -> list[dict]:
    """A character still listed under a description goes by their real name,
    if this chapter's text uses it at least as often as the description. The
    king and the duke of Huckleberry Finn stay so: their grand names are said
    once or twice."""
    text = " ".join(paragraphs).lower()
    taken = {c["name"].lower() for c in characters}
    out = []
    for c in characters:
        real = proper_name(c["name"], c.get("aliases", []))
        if (real and real.lower() not in taken and real.lower() in text
                and text.count(real.lower()) >= text.count(c["name"].lower())):
            c = {**c, "name": real,
                 "aliases": [c["name"]] + [a for a in c["aliases"] if a != real]}
        out.append(c)
    return out


def name_narrator(speakers: dict[int, str], cast: list[dict]) -> dict[int, str]:
    """"The narrator" as a speaker is the known character who tells the book,
    when exactly one of the cast has that role."""
    tellers = {c["name"] for c in cast if re.search(r"\bnarrator\b", c.get("role") or "", re.I)}
    if len(tellers) != 1:
        return speakers
    name = next(iter(tellers))
    return {i: name if n.lower() in ("the narrator", "narrator") else n
            for i, n in speakers.items()}


def merge_characters(groups: list[list[dict]]) -> list[dict]:
    """Merge character lists (parts of a chapter, or chapters), keyed by name.

    Each group is one model output (or the known cast), whose entries are
    separate characters. Rules, against the alias snowball where one entry
    absorbed half a book's cast (Dreadgod: Suriel ⊇ Yerin, Malice, Reigan Shen):
    - Entries join only by name: same name, a name declared as an alias by an
      entry with the other's canonical name, or the reverse. Never by two
      aliases in common ("Sage of the Silver Heart"), and never through a
      chain: aliases an entry inherited by merging are not match keys.
    - Two names listed as separate characters in one group never merge.
    - An alias equal to or containing another character's name is dropped, so
      is one that two characters both claim; at most MAX_ALIASES remain.
    - A character first met under a description takes their real name once an
      entry is listed under it (see `settle_names`); the description stays as an alias. A man and a woman both
      called "the stranger" stay two people.
    """
    distinct: set[frozenset] = set()
    for group in groups:
        names = {c["name"].lower() for c in group}
        distinct |= {frozenset((a, b)) for a in names for b in names if a != b}

    merged: list[dict] = []
    by_name: dict[str, dict] = {}      # canonical or merged-in name -> entity
    declared: dict[str, list] = {}     # alias declared by the canonical entry -> entities

    def separate(hit: dict, name: str) -> bool:
        return any(frozenset((n, name)) in distinct for n in hit["_names"])

    for group in groups:
        for c in group:
            name = c["name"].strip()
            key = name.lower()
            aliases = [a.strip() for a in c.get("aliases", []) if a and a.strip()]
            hit = by_name.get(key)
            if hit is None:
                owners = [h for h in declared.get(key, []) if not separate(h, key)]
                if len(owners) == 1:           # a direct alias of one entity
                    hit = owners[0]
            if hit is None:                    # this entry declares an existing name
                found = {id(by_name[a.lower()]): by_name[a.lower()] for a in aliases
                         if a.lower() in by_name and not separate(by_name[a.lower()], key)}
                if len(found) == 1:
                    hit = next(iter(found.values()))
            if hit is not None and (separate(hit, key) or (
                    key != hit["name"].lower() and _DESCRIBED.match(hit["name"])
                    and {hit.get("gender"), c.get("gender")} == {"male", "female"})):
                hit = None     # "the stranger" of one chapter is not the next one's
            if hit is None:
                hit = {**c, "name": name, "aliases": [], "facts": [],
                       "_names": {key}, "_raw": []}
                merged.append(hit)
            hit["_names"].add(key)
            by_name.setdefault(key, hit)
            if key == hit["name"].lower():     # only the canonical entry's aliases are match keys
                for a in aliases:
                    lst = declared.setdefault(a.lower(), [])
                    if hit not in lst:
                        lst.append(hit)
            for a in ([name] if key != hit["name"].lower() else []) + aliases:
                if a.lower() not in {x.lower() for x in hit["_raw"]}:
                    hit["_raw"].append(a)
            hit["role"] = hit.get("role") or c.get("role", "")
            hit["voice_hint"] = hit.get("voice_hint") or c.get("voice_hint", "")
            for k in ("gender", "age"):       # casting fields: a known value wins
                if hit.get(k) in (None, "", "unknown") and c.get(k) not in (None, "", "unknown"):
                    hit[k] = c[k]
            for f in c.get("facts", []):
                if f.lower() not in {x.lower() for x in hit["facts"]}:
                    hit["facts"].append(f)

    names_of = {id(h): h.pop("_names") for h in merged}
    # A title two characters both claim ("Sage of the Silver Heart" on Lindon
    # and Charity) can't tell them apart: neither keeps it.
    claims: dict[str, int] = {}
    for h in merged:
        for a in {x.lower() for x in h["_raw"]} - names_of[id(h)]:
            claims[a] = claims.get(a, 0) + 1
    for hit in merged:
        others = [n for h in merged if h is not hit for n in names_of[id(h)]]
        keep = []
        for a in hit["_raw"]:
            if a.lower() == hit["name"].lower():
                continue
            if any(_contains_name(a, n) for n in others) or claims.get(a.lower(), 0) > 1:
                continue
            if not _name_words(a):   # "Mother", "the boy": a label, not a name
                continue
            keep.append(a)
        real = next((a for a in keep if a.lower() in names_of[id(hit)]
                     and proper_name(hit["name"], [a])), "")
        if real:
            keep = [hit["name"]] + [a for a in keep if a != real]
            hit["name"] = real
        hit["aliases"] = keep[:MAX_ALIASES]
        del hit["_raw"]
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


ITALIC_LABEL = "(italic)"


def italic_set(row: dict) -> set[int]:
    """Paragraph indexes the parser found wholly italic in the book (NULL for
    chapters stored before it recorded them)."""
    try:
        return {i for i in json.loads(row.get("italic_paragraphs") or "[]") if isinstance(i, int)}
    except (TypeError, ValueError):
        return set()


def mark_italic(text: str, italic: bool) -> str:
    return f"{ITALIC_LABEL} {text}" if italic else text


def with_italic_marks(paragraphs: list[str], italic) -> list[str]:
    """Paragraphs as the model sees them: wholly italic ones labelled.
    Indexes are unchanged, so speaker and section indexes still apply."""
    italic = set(italic or ())
    return [mark_italic(p, i in italic) for i, p in enumerate(paragraphs)]


async def _load_paragraphs(d1, job: Job) -> list[str]:
    rows = await d1.query(
        "SELECT r2_content_path, italic_paragraphs FROM chapters "
        "WHERE novel_id = ? AND chapter_number = ?",
        [job.novel_id, job.chapter_number],
    )
    if not rows or not rows[0].get("r2_content_path"):
        raise PermanentJobError("chapter not found")
    try:
        paragraphs = list(await asyncio.to_thread(_read_paragraphs, rows[0]["r2_content_path"]))
    except FileNotFoundError as e:
        raise PermanentJobError(str(e)) from e
    return with_italic_marks(paragraphs, italic_set(rows[0]))


def _read_paragraphs(r2_key: str):
    from app.services.cloudflare_service import get_chapter_paragraphs
    return get_chapter_paragraphs(r2_key)


# Tests swap this for canned text.
load_paragraphs: Callable[[Any, Job], Awaitable[list[str]]] = _load_paragraphs


# ── The job handler ───────────────────────────────────────────────────────────

def story_schema(n_sections: int, casting: bool = False) -> dict:
    """STORY_SCHEMA allowing at most as many section summaries as the text has
    [Section n] markers (none without markers). A small model otherwise
    invents sections for an unmarked chapter and writes until max tokens."""
    schema = json.loads(json.dumps(STORY_SCHEMA))
    schema["properties"]["sections"]["maxItems"] = n_sections
    if casting:
        item = schema["properties"]["characters"]["items"]
        item["properties"].update({"gender": {"type": "string", "enum": list(GENDERS)},
                                   "age": {"type": "string", "enum": list(AGES)}})
        item["required"] = [*item.get("required", []), "gender", "age"]
    return schema


async def analyse_story(rt: AIRuntime, paragraphs: list[str], cast: list[dict],
                        casting: bool = False) -> dict:
    """Summary, section summaries, characters and moods. Parts of a long
    chapter run concurrently; parts are made of whole sections. With
    `casting` (audio rendering), characters also get gender and age."""
    words = sum(len(p.split()) for p in paragraphs)
    if words < MIN_STORY_WORDS:
        # A title page, contents list or part title: nothing to summarise, and
        # a model asked to will invent a plot ("Holmes and Watson investigate
        # a missing letter" for "The Adventures of Sherlock Holmes / by ...").
        return {"summary": "", "sections": [], "characters": [], "mood_tags": [], "story": False}
    cast_line = _cast_line(cast)
    sections = split_sections(paragraphs)
    section_texts = ["\n\n".join(paragraphs[a:b + 1]) for a, b in sections]
    parts = split_parts(section_texts, PART_CHARS)  # lists of section indexes

    def prompt(n: int, part: list[int]) -> str:
        label = f"Part {n} of {len(parts)} of the chapter." if len(parts) > 1 else "The chapter."
        if len(part) == 1:  # one section: its summary is the part's summary
            text = section_texts[part[0]]
        else:
            text = "\n\n".join(f"[Section {k}]\n\n{section_texts[j]}"
                                for k, j in enumerate(part, 1))
        return f"{cast_line}\n\n{label}\n\n{text}"

    stories = await asyncio.gather(*(
        _call_validated(rt, STORY_SYSTEM + (CASTING_SYSTEM if casting else ""), prompt(n, part),
                        story_schema(len(part) if len(part) > 1 else 0, casting),
                        STORY_MAX_TOKENS + 60 * len(part),
                        lambda out, k=len(part): validate_story(out, k if k > 1 else 0))
        for n, part in enumerate(parts, 1)
    ))
    # "So far in this chapter" must be contiguous from the start: stop at the
    # first part whose section summaries didn't come back right.
    section_rows: list[dict] = []
    for part, st in zip(parts, stories):
        summaries = ([_trim_section(st["summary"])] if len(part) == 1
                     else st["sections"])
        if not summaries:
            break
        section_rows += [{"end": sections[j][1], "summary": t} for j, t in zip(part, summaries)]
    if len(stories) == 1:
        summary = stories[0]["summary"]
    else:
        joined = "\n".join(f"{i}. {s['summary']}" for i, s in enumerate(stories, 1))
        summary = await _call_validated(
            rt, SUMMARY_SYSTEM, joined, SUMMARY_SCHEMA, 250, validate_summary
        )
    is_story = any(s["story"] for s in stories)
    if not is_story:
        return {"summary": summary, "characters": [], "mood_tags": [], "story": False,
                "sections": []}
    # The known cast supplies names and aliases only: this chapter's row keeps
    # this chapter's facts (Ask joins them across chapters up to the reader).
    characters = merge_characters([[{**c, "facts": []} for c in cast],
                                   *[s["characters"] for s in stories]])
    # Keep only who the model saw in this chapter AND whose name is in its
    # text: models re-list the known cast, and invent labels ("The narrator").
    # The cast from earlier chapters only supplies canonical names and aliases.
    in_chapter = {c["name"].lower() for s in stories for c in s["characters"]}
    words = text_words(paragraphs)
    characters = [c for c in characters
                  if (c["name"].lower() in in_chapter
                      or any(a.lower() in in_chapter for a in c["aliases"]))
                  and any(grounded(n, words) for n in [c["name"], *c["aliases"]])]
    # This chapter's row keeps only aliases this chapter's text supports, so a
    # wrong alias from the known cast isn't re-stored chapter after chapter.
    characters = [{**c, "aliases": [a for a in c["aliases"] if alias_grounded(a, words)]}
                  for c in characters]
    characters = ground_characters(characters, words)
    characters = settle_names(guard_names(characters, words, cast), paragraphs)
    moods: list[str] = []
    for s in stories:
        moods += [m for m in s["mood_tags"] if m not in moods]
    return {"summary": summary, "characters": characters, "mood_tags": moods[:3],
            "story": True, "sections": section_rows}


async def analyse_speakers(
    rt: AIRuntime, paragraphs: list[str], cast: list[dict], characters: list[dict],
    delivery: dict[int, dict] | None = None,
) -> tuple[dict[int, str], int]:
    """Who speaks each quoted paragraph. Returns (speakers, parts that failed).
    With a `delivery` dict (audio rendering), the same call also says how
    each line is said and fills it: {paragraph: {emotion, intensity, volume}}.

    A part whose output stays invalid after the retry is skipped: missing
    speakers fall back to the default voice, which beats losing the chapter.
    """
    quoted = quoted_paragraphs(paragraphs)
    speakers: dict[int, str] = {}
    failed = 0
    if not quoted:
        return speakers, failed
    merged = merge_characters([cast, characters])
    speaker_cast = _cast_line(merged)
    system = SPEAKER_SYSTEM + (DELIVERY_SYSTEM if delivery is not None else "")
    per_line = SPEAKER_TOKENS_PER_LINE + (SPEAKER_DELIVERY_TOKENS if delivery is not None else 0)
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
                rt, system, f"{speaker_cast}\n\n{text}", speaker_schema(delivery is not None),
                min(1500 if delivery is None else 2200, per_line * len(part) + 100),
                lambda out, allowed=allowed: validate_speakers(out, allowed, delivery),
            ))
        except PermanentJobError:
            failed += 1
    # A speaker whose name isn't in this chapter is a leak from earlier
    # chapters; the default voice is better than the wrong one.
    words = text_words(paragraphs)
    allowed = _known_names(cast) | _known_names(characters)
    # "Huck" is the known Huck Finn, also where the text never names him.
    speakers = {i: canonical_speaker(n, merged) for i, n in name_narrator(speakers, merged).items()}
    teller = told_by(speakers, paragraphs, cast)
    regular = recurring_speakers(speakers, cast)
    speakers = {i: guard_speaker(n, words, allowed) for i, n in speakers.items()
                if n == teller or n in regular or speaker_here(n, words, merged)}
    speakers = {i: canonical_speaker(n, merged) for i, n in speakers.items() if n}
    speakers = {i: tagged_speaker(paragraphs[i], merged) or n for i, n in speakers.items()}
    speakers = bracket_speaker(fill_speech_runs(speakers, paragraphs), paragraphs)
    speakers = narrator_lines(speakers, paragraphs)
    return speakers, failed


async def analyse(rt: AIRuntime, paragraphs: list[str], cast: list[dict]) -> dict:
    """Everything in one pass: the app's insights and the voice studio's
    casting (gender, age) and per-line delivery."""
    story = await analyse_story(rt, paragraphs, cast, casting=True)
    speakers: dict[int, str] = {}
    delivery: dict[int, dict] = {}
    if story["story"]:
        speakers, _ = await analyse_speakers(rt, paragraphs, cast, story["characters"], delivery)
    return {**story, "speakers": speakers, "delivery": delivery}


# Every AI table holding rows of one book (ai_answers keys start "<novel_id>:").
NOVEL_TABLES = ("chapter_insights", "ai_jobs", "chunk_fts", "chunk_vec", "chunk_done",
                "note_vec", "story_nodes", "character_timeline")


async def forget_novel(ai_db, novel_id: str) -> list[str]:
    """A deleted book: drop its AI rows, so a new upload that reuses the slug
    never gets the old book's summaries, arcs or answers. Each table on its
    own (a database without the AI tables raises "no such table"). Returns
    the tables that failed."""
    failed = []
    statements = [(f"DELETE FROM {t} WHERE novel_id = ?", [novel_id]) for t in NOVEL_TABLES]
    statements.append(("DELETE FROM ai_answers WHERE key LIKE ? ESCAPE '\\'",
                       [answers_pattern(novel_id)]))
    for sql, params in statements:
        try:
            await ai_db.execute(sql, params)
        except Exception:  # noqa: BLE001
            failed.append(sql.split()[2])
    return failed


async def process_chapter(rt: AIRuntime, job: Job) -> None:
    paragraphs = await load_paragraphs(rt.d1, job)
    if not paragraphs:
        raise PermanentJobError("chapter is empty")
    cast = await known_cast(rt.ai_db, job.novel_id, job.chapter_number)
    result = await analyse(rt, paragraphs, cast)
    await rt.ai_db.execute(
        "INSERT OR REPLACE INTO chapter_insights (novel_id, chapter_number, summary, "
        "sections, characters, speakers, delivery, mood_tags, is_story, model, prompt_version) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            job.novel_id, job.chapter_number, result["summary"],
            json.dumps(result.get("sections") or [], ensure_ascii=False),
            json.dumps(result["characters"], ensure_ascii=False),
            json.dumps({str(k): v for k, v in sorted(result["speakers"].items())},
                       ensure_ascii=False),
            json.dumps({str(k): v for k, v in sorted((result.get("delivery") or {}).items())}),
            json.dumps(result["mood_tags"]), int(result["story"]),
            rt.provider.model, PROMPT_VERSION,
        ],
    )
    # Ask's searchable notes for this chapter came from the old sections.
    await rt.ai_db.execute("DELETE FROM note_vec WHERE novel_id = ? AND chapter_number = ?",
                           [job.novel_id, job.chapter_number])
    # Blocks, arcs and character timelines this chapter completed. Their
    # failure never fails the chapter: the next chapter retries them.
    from app.services.ai import arcs
    try:
        await arcs.forget_ending_at(rt.ai_db, job.novel_id, job.chapter_number)
        await arcs.build_ready(rt, job.novel_id, job.chapter_number)
    except Exception as e:  # noqa: BLE001  (budget too: the chapter itself is stored)
        arcs.logger.warning("story arcs not built", novel=job.novel_id,
                       chapter=job.chapter_number, error=f"{type(e).__name__}: {e}")
