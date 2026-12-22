"""AI step 2: the chapter insights pass and GET /ai/recap.

The model is a scripted fake (no network). D1 is SQLite with the real schema.
The spoiler test plants a secret in the summaries of the user's current and
next chapters and checks the recap never returns it.

Run: python -m pytest tests/test_ai_insights.py
"""

import json
import re
import sys
import types

import pytest
from fastapi import HTTPException

try:  # pragma: no cover — same stub as test_auth_endpoints
    import app.services.cloudflare_service  # noqa: F401
except Exception:  # pragma: no cover
    stub = types.ModuleType("app.services.cloudflare_service")
    stub.get_chapter_paragraphs = lambda *a, **k: []
    stub.upload_chapter_text_to_r2 = lambda *a, **k: ""
    stub._r2_client = lambda: None
    stub._r2_bucket = lambda: ""
    sys.modules["app.services.cloudflare_service"] = stub

from ai_fakes import SqliteD1, run  # noqa: E402

from app.api import ai as ai_api  # noqa: E402
from app.api import user as user_api  # noqa: E402
from app.api.deps import AuthenticatedUser  # noqa: E402
from app.core.settings import settings  # noqa: E402
from app.models.schemas import UserProgressRequest  # noqa: E402
from app.services.ai import insights, jobs  # noqa: E402

# Every analysis carries the voice studio's casting and delivery requests.
STORY_FULL = insights.STORY_SYSTEM + insights.CASTING_SYSTEM
SPEAKER_FULL = insights.SPEAKER_SYSTEM + insights.DELIVERY_SYSTEM
from app.services.ai.provider import WORKERS_AI, Usage  # noqa: E402

CHAPTER = [
    "The rain had not stopped for three days when Mara reached the city gate.",
    '"You\'re late," said the guard, Old Tomas, without looking up.',
    "She shrugged off her wet cloak.",
    '"The road flooded," Mara said.',
    "Somewhere a bell rang twice.",
]


class ScriptedProvider:
    """Answers each prompt kind with canned JSON and records what it was sent."""

    name = WORKERS_AI
    model = "fake-llama"

    def __init__(self, invalid_first=0, summary_words=20):
        self.calls = []
        self.invalid_left = invalid_first
        self.summary_words = summary_words

    async def complete(self, system, user, schema, max_tokens):
        self.calls.append({"system": system, "user": user, "max_tokens": max_tokens})
        usage = Usage(self.name, 100)
        if self.invalid_left:
            self.invalid_left -= 1
            return {"nonsense": True}, usage
        if system == SPEAKER_FULL:
            idx = [int(i) for i in re.findall(r"^\[(\d+)\]", user, re.M)]
            names = ["Old Tomas", "Mara"]
            out = [{"p": i, "name": names[n % 2]} for n, i in enumerate(idx)]
            out.append({"p": 999, "name": "Ghost"})  # not a quoted paragraph
            out.append({"p": 2, "name": "unknown"})
            return {"speakers": out}, usage
        if system == insights.SUMMARY_SYSTEM:
            return {"summary": "Combined summary."}, usage
        part = re.search(r"Part (\d+) of", user)
        tag = part.group(1) if part else "1"
        n_sections = len(re.findall(r"^\[Section \d+\]$", user, re.M))
        return {
            "summary": " ".join(["word"] * self.summary_words),
            "sections": [f"Section {tag}.{k} happened." for k in range(1, n_sections + 1)],
            "characters": [
                {"name": "Mara", "aliases": [], "role": "courier",
                 "voice_hint": "young woman, tired",
                 "facts": ["Tomas warned Mara", 7, "", "a", "b", "c", "d"]},
                {"name": "Tomas", "aliases": ["Old Tomas"], "role": "gate guard",
                 "voice_hint": "old man, gruff"},
                {"name": f"Part{tag} Person", "aliases": []},
                {"name": ""},
            ],
            "mood_tags": ["rain", "city", "disco", "rain"],
        }, usage


@pytest.fixture
def d1(monkeypatch):
    fake = SqliteD1()
    monkeypatch.setattr(user_api, "get_d1_client", lambda: fake)
    monkeypatch.setattr(ai_api, "get_d1_client", lambda: fake)
    monkeypatch.setattr(user_api, "get_ai_db", lambda: fake)
    monkeypatch.setattr(ai_api, "get_ai_db", lambda: fake)
    fake.db.execute("INSERT INTO users (id, username, password) VALUES ('u1', 'reader', 'x')")
    fake.db.execute("INSERT INTO users (id, username, password) VALUES ('u2', 'other', 'x')")
    fake.db.execute("INSERT INTO novels (id, title, is_public) VALUES ('book', 'Book', 1)")
    fake.db.execute(
        "INSERT INTO novels (id, title, user_id, is_public) VALUES ('private', 'Mine', 'u2', 0)")
    for novel in ("book", "private"):
        for n in range(1, 11):
            fake.db.execute(
                "INSERT INTO chapters (id, novel_id, chapter_number, title, r2_content_path) "
                "VALUES (?, ?, ?, ?, ?)",
                [f"{novel}_{n}", novel, n, f"Chapter title {n}", f"k/{novel}/{n}"],
            )
    fake.db.commit()
    return fake


@pytest.fixture(autouse=True)
def _setup(monkeypatch):
    monkeypatch.setattr(settings, "AI_FEATURES", "recap", raising=False)
    monkeypatch.setattr(settings, "AI_DAILY_NEURON_CAP", 9000, raising=False)
    chapters = {}

    async def fake_load(_d1, job):
        return chapters.get((job.novel_id, job.chapter_number), CHAPTER)

    monkeypatch.setattr(insights, "load_paragraphs", fake_load)
    jobs.set_handler(insights.process_chapter)
    yield chapters
    jobs.set_handler(None)


def _process(d1, provider, chapter, novel="book"):
    rt = jobs.AIRuntime(d1, provider)
    d1.db.execute(
        "INSERT OR IGNORE INTO ai_jobs (novel_id, chapter_number) VALUES (?, ?)", [novel, chapter])
    d1.db.commit()
    return run(jobs.run_once(rt))


def _row(d1, chapter, novel="book"):
    rows = d1.rows("SELECT * FROM chapter_insights WHERE novel_id = ? AND chapter_number = ?",
                   [novel, chapter])
    return rows[0] if rows else None


# ── Insights pass ─────────────────────────────────────────────────────────────

def test_chapter_insights_are_stored(d1):
    p = ScriptedProvider()
    assert _process(d1, p, 1) == "done"
    row = _row(d1, 1)
    assert row["summary"] == " ".join(["word"] * 20)
    names = [c["name"] for c in json.loads(row["characters"])]
    # "Part1 Person" isn't in the chapter text, so it's dropped.
    assert names == ["Mara", "Tomas"]
    # Only quoted paragraphs, backend indexes, invalid entries dropped.
    # "Old Tomas" is an alias of Tomas: stored under the character's name.
    assert json.loads(row["speakers"]) == {"1": "Tomas", "3": "Mara"}
    assert json.loads(row["mood_tags"]) == ["rain", "city"]
    assert row["model"] == "fake-llama" and row["prompt_version"] == insights.PROMPT_VERSION
    assert d1.rows("SELECT units FROM ai_usage")[0]["units"] == 200  # story + speakers


def test_speaker_pass_sends_only_quoted_paragraphs_with_context(d1):
    p = ScriptedProvider()
    _process(d1, p, 1)
    speaker_call = next(c for c in p.calls if c["system"] == SPEAKER_FULL)
    assert "[1]" in speaker_call["user"] and "[3]" in speaker_call["user"]
    assert "[0]" not in speaker_call["user"] and "[4]" not in speaker_call["user"]
    assert "Somewhere a bell" not in speaker_call["user"]
    assert "(context: She shrugged off her wet cloak.)" in speaker_call["user"]


def test_no_speaker_call_without_dialogue(d1, _setup):
    _setup[("book", 1)] = ["No one speaks here.", "Still nobody."]
    p = ScriptedProvider()
    _process(d1, p, 1)
    assert [c["system"] for c in p.calls] == [STORY_FULL]
    assert json.loads(_row(d1, 1)["speakers"]) == {}


def test_long_chapter_is_split_and_summaries_combined(d1, _setup, monkeypatch):
    monkeypatch.setattr(insights, "PART_CHARS", 200)  # one section per part
    # Sections of two paragraphs (~20 words each pair).
    monkeypatch.setattr(insights, "SECTION_WORDS", 15)
    monkeypatch.setattr(insights, "SECTION_MIN_WORDS", 10)
    monkeypatch.setattr(insights, "SECTION_MAX_LEN_WORDS", 25)
    _setup[("book", 1)] = [f"Paragraph {i}: Mara met Tomas and Part{i // 2 + 1} Person. "
                           + "x" * 40 for i in range(6)]
    p = ScriptedProvider()
    _process(d1, p, 1)
    systems = [c["system"] for c in p.calls]
    assert systems.count(STORY_FULL) == 3
    assert systems.count(insights.SUMMARY_SYSTEM) == 1
    row = _row(d1, 1)
    assert row["summary"] == "Combined summary."
    names = [c["name"] for c in json.loads(row["characters"])]
    assert names == ["Mara", "Tomas", "Part1 Person", "Part2 Person", "Part3 Person"]
    # One section per part: each section's summary is its part's summary.
    assert [x["end"] for x in json.loads(row["sections"])] == [1, 3, 5]
    assert all(x["summary"].startswith("word word") for x in json.loads(row["sections"]))


def test_dialogue_heavy_chapter_is_split_so_speaker_json_fits(d1, _setup, monkeypatch):
    monkeypatch.setattr(insights, "SPEAKER_PART_LINES", 3)
    _setup[("book", 1)] = [f'"Line {i}," Mara said to Old Tomas.' for i in range(7)]
    p = ScriptedProvider()
    assert _process(d1, p, 1) == "done"
    calls = [c for c in p.calls if c["system"] == SPEAKER_FULL]
    assert [c["user"].count("\n[") + c["user"].startswith("[") for c in calls] == [3, 3, 1]
    assert [c["max_tokens"] for c in calls] == [
        (insights.SPEAKER_TOKENS_PER_LINE + insights.SPEAKER_DELIVERY_TOKENS) * n + 100
        for n in (3, 3, 1)]
    assert len(json.loads(_row(d1, 1)["speakers"])) == 7


class _BadSpeakers(ScriptedProvider):
    async def complete(self, system, user, schema, max_tokens):
        if system == SPEAKER_FULL:
            self.calls.append({"system": system, "user": user, "max_tokens": max_tokens})
            return {"nonsense": True}, Usage(self.name, 100)  # e.g. truncated JSON
        return await super().complete(system, user, schema, max_tokens)


def test_speaker_failure_keeps_the_summary(d1):
    p = _BadSpeakers()
    assert _process(d1, p, 1) == "done"
    row = _row(d1, 1)
    assert row["summary"] and json.loads(row["speakers"]) == {}


class _Leaky(ScriptedProvider):
    """Re-lists earlier cast, invents a label, and names a generic one in the text."""

    async def complete(self, system, user, schema, max_tokens):
        out, usage = await super().complete(system, user, schema, max_tokens)
        if system == STORY_FULL:
            out["characters"] += [{"name": "Irene Adler", "aliases": []},
                                  {"name": "The narrator", "aliases": []},
                                  {"name": "The guard", "aliases": []}]
        if system == SPEAKER_FULL:
            out["speakers"] = [{"p": 1, "name": "Irene Adler"}, {"p": 3, "name": "Mara"}]
        return out, usage


def test_characters_and_speakers_must_appear_in_the_chapter_text(d1):
    assert _process(d1, _Leaky(), 1) == "done"
    row = _row(d1, 1)
    names = [c["name"] for c in json.loads(row["characters"])]
    assert "Irene Adler" not in names and "The narrator" not in names
    assert "The guard" in names  # generic, but the chapter says "the guard"
    assert json.loads(row["speakers"]) == {"3": "Mara"}


class _FrontMatter(ScriptedProvider):
    async def complete(self, system, user, schema, max_tokens):
        out, usage = await super().complete(system, user, schema, max_tokens)
        if system == STORY_FULL:
            out["story"] = False
        return out, usage


def test_front_matter_gets_no_speaker_call_and_is_flagged(d1):
    p = _FrontMatter()
    assert _process(d1, p, 1) == "done"
    assert [c["system"] for c in p.calls] == [STORY_FULL]
    row = _row(d1, 1)
    assert row["is_story"] == 0
    assert json.loads(row["characters"]) == [] and json.loads(row["speakers"]) == {}


def test_known_cast_from_earlier_chapters_is_in_the_prompt(d1):
    p = ScriptedProvider()
    _process(d1, p, 1)
    p2 = ScriptedProvider()
    _process(d1, p2, 2)
    story = next(c for c in p2.calls if c["system"] == STORY_FULL)
    assert "Known cast: Mara; Tomas (also Old Tomas)" in story["user"]
    first = next(c for c in p.calls if c["system"] == STORY_FULL)
    assert "Known cast: (none yet)" in first["user"]


def test_summary_is_capped_at_80_words(d1):
    _process(d1, ScriptedProvider(summary_words=120), 1)
    assert len(_row(d1, 1)["summary"].split()) == 80


def test_invalid_output_is_retried_once(d1):
    p = ScriptedProvider(invalid_first=1)
    assert _process(d1, p, 1) == "done"
    assert _row(d1, 1) is not None


def test_invalid_output_twice_fails_the_job_and_stores_nothing(d1):
    p = ScriptedProvider(invalid_first=2)
    assert _process(d1, p, 1) == "failed"
    assert _row(d1, 1) is None
    job = d1.rows("SELECT status, error FROM ai_jobs")[0]
    assert job["status"] == "failed" and "invalid model output" in job["error"]


def test_missing_chapter_fails_permanently(d1, monkeypatch):
    monkeypatch.setattr(insights, "load_paragraphs", insights._load_paragraphs)
    assert _process(d1, ScriptedProvider(), 99) == "failed"


# ── Recap ─────────────────────────────────────────────────────────────────────

def _reader():
    return AuthenticatedUser(id="u1", username="reader")


def _seed_insights(d1, upto=8):
    for n in range(1, upto + 1):
        summary = f"Summary of chapter {n}."
        if n >= 5:
            summary += " SECRET: the guard is the king."
        d1.db.execute(
            "INSERT INTO chapter_insights (novel_id, chapter_number, summary, characters, "
            "speakers, mood_tags, model, prompt_version) VALUES ('book', ?, ?, '[]', '{}', "
            "'[]', 'm', 1)", [n, summary])
    d1.db.commit()


def _set_progress(d1, chapter, user="u1"):
    d1.db.execute(
        "INSERT OR REPLACE INTO user_progress (user_id, novel_id, chapter_number) "
        "VALUES (?, 'book', ?)", [user, chapter])
    d1.db.commit()


def test_recap_returns_up_to_three_chapters_before_the_current_one(d1):
    _seed_insights(d1)
    _set_progress(d1, 5)
    out = run(ai_api.ai_recap("book", caller=_reader()))
    assert [c["chapterNumber"] for c in out["chapters"]] == [2, 3, 4]
    assert out["chapters"][0]["title"] == "Chapter title 2"
    assert out["currentChapter"] == 5


def test_recap_skips_front_matter_and_still_shows_three_chapters(d1):
    _seed_insights(d1)
    d1.db.execute("UPDATE chapter_insights SET is_story = 0 WHERE chapter_number IN (3, 4)")
    d1.db.commit()
    _set_progress(d1, 6)
    out = run(ai_api.ai_recap("book", caller=_reader()))
    assert [c["chapterNumber"] for c in out["chapters"]] == [1, 2, 5]


def test_recap_is_empty_when_only_front_matter_came_before(d1):
    _seed_insights(d1)
    d1.db.execute("UPDATE chapter_insights SET is_story = 0 WHERE chapter_number < 3")
    d1.db.commit()
    _set_progress(d1, 3)
    assert run(ai_api.ai_recap("book", caller=_reader())).status_code == 204


def test_recap_never_mentions_the_current_or_later_chapters(d1):
    _seed_insights(d1)
    for chapter in range(1, 9):
        # Plant the secret in the reader's current chapter and everything later.
        d1.db.execute(
            "UPDATE chapter_insights SET summary = CASE WHEN chapter_number >= ? "
            "THEN 'SECRET: the guard is the king.' ELSE 'Heard already.' END", [chapter])
        d1.db.commit()
        _set_progress(d1, chapter)
        out = run(ai_api.ai_recap("Book", caller=_reader()))  # title resolves too
        text = out.body.decode() if hasattr(out, "status_code") else json.dumps(out)
        assert "SECRET" not in text


def test_recap_uses_server_progress_only(d1):
    """The client can't ask for a later position: the endpoint takes no chapter."""
    import inspect
    assert list(inspect.signature(ai_api.ai_recap).parameters) == ["novel", "caller"]


def test_recap_is_empty_at_chapter_one_or_before_insights_exist(d1):
    _set_progress(d1, 1)
    _seed_insights(d1)
    assert run(ai_api.ai_recap("book", caller=_reader())).status_code == 204
    d1.db.execute("DELETE FROM chapter_insights")
    _set_progress(d1, 4)
    assert run(ai_api.ai_recap("book", caller=_reader())).status_code == 204


def test_recap_without_progress_is_empty(d1):
    _seed_insights(d1)
    assert run(ai_api.ai_recap("book", caller=_reader())).status_code == 204


def test_recap_is_hidden_when_the_flag_is_off(d1, monkeypatch):
    monkeypatch.setattr(settings, "AI_FEATURES", "ask", raising=False)
    with pytest.raises(HTTPException) as e:
        run(ai_api.ai_recap("book", caller=_reader()))
    assert e.value.status_code == 404


def test_recap_of_someone_elses_private_book_is_not_found(d1):
    with pytest.raises(HTTPException) as e:
        run(ai_api.ai_recap("private", caller=_reader()))
    assert e.value.status_code == 404


def test_end_to_end_progress_to_recap(d1):
    """Read chapter 1, analysis runs ahead, return at chapter 3: recap of 1-2."""
    run(user_api.save_user_progress(
        UserProgressRequest(novelName="book", lastChapterRead=1), caller=_reader()))
    rt = jobs.AIRuntime(d1, ScriptedProvider())
    while run(jobs.run_once(rt)) == "done":
        pass
    assert len(d1.rows("SELECT * FROM chapter_insights")) == 4
    run(user_api.save_user_progress(
        UserProgressRequest(novelName="book", lastChapterRead=3), caller=_reader()))
    out = run(ai_api.ai_recap("book", caller=_reader()))
    assert [c["chapterNumber"] for c in out["chapters"]] == [1, 2]


def test_ai_tables_in_a_separate_database(d1, monkeypatch):
    """AI_DB_PATH (local development): books and progress come from the main
    database, insights and jobs from a separate one."""
    ai_db = SqliteD1()
    monkeypatch.setattr(ai_api, "get_ai_db", lambda: ai_db)
    monkeypatch.setattr(user_api, "get_ai_db", lambda: ai_db)
    _seed_insights(ai_db)
    _set_progress(d1, 5)
    out = run(ai_api.ai_recap("book", caller=_reader()))
    assert [c["chapterNumber"] for c in out["chapters"]] == [2, 3, 4]
    assert out["chapters"][0]["title"] == "Chapter title 2"
    rt = jobs.AIRuntime(d1, ScriptedProvider(), ai_db)
    ai_db.db.execute("INSERT INTO ai_jobs (novel_id, chapter_number) VALUES ('book', 9)")
    ai_db.db.commit()
    assert run(jobs.run_once(rt)) == "done"
    assert ai_db.rows("SELECT count(*) AS n FROM chapter_insights WHERE chapter_number = 9")[0]["n"] == 1
    assert d1.rows("SELECT count(*) AS n FROM chapter_insights")[0]["n"] == 0


# ── Sections ──────────────────────────────────────────────────────────────────

def _words(n):
    return " ".join(["w"] * n)


def test_sections_cut_at_scene_breaks_and_by_length(monkeypatch):
    monkeypatch.setattr(insights, "SECTION_WORDS", 100)
    monkeypatch.setattr(insights, "SECTION_MIN_WORDS", 60)
    monkeypatch.setattr(insights, "SECTION_MAX_LEN_WORDS", 150)
    # 70 words then a break: ends before the break. Then 3 + 40 * 4 words and
    # no break in reach: cut once past 100 words.
    paras = [_words(70), "* * *", _words(40), _words(40), _words(40), _words(40)]
    assert insights.split_sections(paras) == [(0, 0), (1, 4), (5, 5)]
    # Past 100 words but a break is coming within 150: wait for it.
    paras = [_words(60), _words(50), _words(20), "#", _words(80)]
    assert insights.split_sections(paras) == [(0, 2), (3, 4)]
    # A short tail joins the previous section.
    assert insights.split_sections([_words(50)] * 4 + [_words(20)]) == [(0, 1), (2, 4)]
    assert insights.split_sections([]) == []
    assert insights.split_sections(["Short."]) == [(0, 0)]


def test_scene_break_detection():
    for t in ("* * *", "***", "#", "~", "—", "- - -", "• • •"):
        assert insights.is_scene_break(t), t
    for t in ("Chapter 2", "Mara left.", "", "I"):
        assert not insights.is_scene_break(t), t


def test_section_summaries_never_fail_the_chapter():
    base = {"summary": "s", "characters": [], "mood_tags": [], "story": True}
    v = insights.validate_story
    # Matched by number; extra or duplicate entries ignored (the model split a section).
    out = v({**base, "sections": [{"n": 2, "summary": "b"}, {"n": 1, "summary": "a"},
                                  {"n": 3, "summary": "extra"}, {"n": 1, "summary": "dup"}]}, 2)
    assert out["sections"] == ["a", "b"]
    assert v({**base, "sections": ["a", "b"]}, 2)["sections"] == ["a", "b"]
    # Wrong or missing: no sections, but the chapter is valid.
    assert v({**base, "sections": ["a", "b", "c"]}, 2)["sections"] is None
    assert v({**base, "sections": [{"n": 1, "summary": "a"}]}, 2)["sections"] is None
    assert v(base, 2)["sections"] is None and v(base, 2)["summary"] == "s"


def test_bad_sections_keep_the_chapter_and_the_sections_before(d1, _setup, monkeypatch):
    monkeypatch.setattr(insights, "PART_CHARS", 600)  # two sections per part
    monkeypatch.setattr(insights, "SECTION_WORDS", 15)
    monkeypatch.setattr(insights, "SECTION_MIN_WORDS", 10)
    monkeypatch.setattr(insights, "SECTION_MAX_LEN_WORDS", 25)
    # 12 paragraphs of 6 words: sections of 3 paragraphs, two sections per part.
    _setup[("book", 1)] = [f"Paragraph {i}: Mara met Tomas. " + "x" * 40 for i in range(12)]

    class SecondPartSplits(ScriptedProvider):
        async def complete(self, system, user, schema, max_tokens):
            out, usage = await super().complete(system, user, schema, max_tokens)
            if "Part 2 of" in user:
                out["sections"] = ["one", "two", "three"]  # split a section: unusable
            return out, usage

    assert _process(d1, SecondPartSplits(), 1) == "done"
    ends = [x["end"] for x in json.loads(_row(d1, 1)["sections"])]
    assert ends == [2, 5]  # part 1's sections kept, nothing from the bad part on


def _seed_sections(d1, chapter=5):
    sections = [{"end": 3, "summary": "Mara arrived."}, {"end": 7, "summary": "Tomas warned her."},
                {"end": 12, "summary": "SECRET: the gate fell."}]
    d1.db.execute("UPDATE chapter_insights SET sections = ? WHERE chapter_number = ?",
                  [json.dumps(sections), chapter])
    d1.db.commit()


def test_recap_so_far_stops_before_the_paragraph_being_heard(d1):
    _seed_insights(d1)
    _seed_sections(d1, 5)
    for paragraph, want in ((0, None), (3, None), (4, ["Mara arrived."]),
                            (7, ["Mara arrived."]), (8, ["Mara arrived.", "Tomas warned her."])):
        d1.db.execute("INSERT OR REPLACE INTO user_progress (user_id, novel_id, chapter_number, "
                      "paragraph_index) VALUES ('u1', 'book', 5, ?)", [paragraph])
        d1.db.commit()
        out = run(ai_api.ai_recap("book", caller=_reader()))
        got = out["soFar"]["sections"] if out["soFar"] else None
        assert got == want, paragraph
        assert "SECRET" not in json.dumps(out["soFar"] or {})


def test_recap_with_only_so_far_is_not_empty(d1):
    _seed_insights(d1, upto=1)
    d1.db.execute("UPDATE chapter_insights SET is_story = 1, summary = 'Ch1.' WHERE chapter_number = 1")
    _seed_sections(d1, 1)
    d1.db.execute("INSERT OR REPLACE INTO user_progress (user_id, novel_id, chapter_number, "
                  "paragraph_index) VALUES ('u1', 'book', 1, 5)")
    d1.db.commit()
    out = run(ai_api.ai_recap("book", caller=_reader()))
    assert out["chapters"] == [] and out["soFar"]["sections"] == ["Mara arrived."]
    assert out["soFar"]["title"] == "Chapter title 1"



def test_character_facts_are_validated_and_kept_per_chapter(d1):
    # Chapter 1 (stored earlier) knows an old fact about Mara.
    d1.db.execute(
        "INSERT INTO chapter_insights (novel_id, chapter_number, summary, characters, speakers, "
        "mood_tags, model, prompt_version) VALUES ('book', 1, 's', ?, '{}', '[]', 'm', 4)",
        [json.dumps([{"name": "Mara", "aliases": [], "role": "courier", "voice_hint": "",
                      "facts": ["OLD: Mara lost her ring"]}])])
    d1.db.commit()
    assert _process(d1, ScriptedProvider(), 2) == "done"
    mara = next(c for c in json.loads(_row(d1, 2)["characters"]) if c["name"] == "Mara")
    assert mara["facts"] == ["Tomas warned Mara", "a", "b", "c"]  # strings only, at most 4
    assert "OLD" not in json.dumps(mara)  # earlier chapters' facts aren't copied forward


def test_facts_naming_things_not_in_the_chapter_are_dropped():
    words = insights.text_words(["Darrow climbed out of the shaft with Kieran. The Lambda clan cheered."])
    chars = [{"name": "Darrow", "facts": ["Darrow escaped the Pits of Hathsin",  # other book
                                          "Darrow climbed out of the shaft", "Darrow is a Lambda"]}]
    assert insights.ground_characters(chars, words)[0]["facts"] == [
        "Darrow climbed out of the shaft", "Darrow is a Lambda"]


def test_italic_paragraphs_are_labelled_for_the_model_without_moving_indexes():
    from app.services.ai.insights import italic_set, with_italic_marks
    paras = ["Journal: the highlands of Terris.", "Vin hid.", "“Run,” said Kelsier."]
    marked = with_italic_marks(paras, italic_set({"italic_paragraphs": "[0]"}))
    assert marked == ["(italic) Journal: the highlands of Terris.", "Vin hid.", "“Run,” said Kelsier."]
    assert with_italic_marks(paras, italic_set({"italic_paragraphs": None})) == paras


def test_story_schema_allows_only_marked_sections():
    from app.services.ai.insights import STORY_SCHEMA, story_schema
    assert story_schema(0)["properties"]["sections"]["maxItems"] == 0
    assert story_schema(3)["properties"]["sections"]["maxItems"] == 3
    assert STORY_SCHEMA["properties"]["sections"]["maxItems"] == 12   # shared schema untouched


def test_tiny_chapters_are_front_matter_without_a_model_call(monkeypatch):
    import asyncio
    from app.services.ai import insights

    class NoModel:
        async def complete(self, *a, **k):
            raise AssertionError("no model call for a title page")

    monkeypatch.setattr(insights, "MIN_STORY_WORDS", 100)
    out = asyncio.run(insights.analyse_story(NoModel(), ["The Adventures of Sherlock Holmes",
                                                         "by Arthur Conan Doyle"], []))
    assert out["story"] is False and out["summary"] == "" and out["characters"] == []


@pytest.fixture(autouse=True)
def _short_test_chapters_are_analysed(monkeypatch):
    """The fixtures here are a few words long; the front-matter guard has its own test."""
    from app.services.ai import insights
    monkeypatch.setattr(insights, "MIN_STORY_WORDS", 0)


# ── GET /ai/cast ─────────────────────────────────────────────────────────────

def _seed_cast(d1):
    cast = {
        1: [{"name": "Vin", "role": "street thief", "facts": ["Hears a voice she calls Reen"]}],
        2: [{"name": "Vin", "role": "street thief", "facts": []},
            {"name": "Kelsier", "role": "crew leader", "aliases": ["the Survivor"],
             "facts": ["Survived the Pits of Hathsin"]}],
        3: [{"name": "Vin", "role": "street thief", "facts": []},
            {"name": "Sazed", "role": "Terrisman steward", "facts": ["SECRET: dies later"]}],
    }
    for n in range(1, 4):
        d1.db.execute(
            "INSERT INTO chapter_insights (novel_id, chapter_number, summary, characters, "
            "speakers, mood_tags, model, prompt_version) VALUES ('book', ?, 's', ?, '{}', "
            "'[]', 'm', 1)", [n, json.dumps(cast[n])])
    d1.db.commit()


def test_cast_lists_characters_from_earlier_chapters_most_present_first(d1):
    _seed_cast(d1)
    _set_progress(d1, 3)
    out = run(ai_api.ai_cast("book", caller=_reader()))
    names = [c["name"] for c in out["characters"]]
    assert names == ["Vin", "Kelsier"]           # Sazed is only in the current chapter
    kel = out["characters"][1]
    assert kel["aliases"] == ["the Survivor"]
    assert kel["facts"] == ["Survived the Pits of Hathsin"]
    assert kel["firstChapter"] == 2 and kel["firstChapterLabel"]
    assert "SECRET" not in json.dumps(out)


def test_cast_is_empty_without_progress_or_at_chapter_one(d1):
    _seed_cast(d1)
    assert run(ai_api.ai_cast("book", caller=_reader())).status_code == 204
    _set_progress(d1, 1)
    assert run(ai_api.ai_cast("book", caller=_reader())).status_code == 204


def test_cast_is_hidden_when_the_flag_is_off(d1, monkeypatch):
    monkeypatch.setattr(settings, "AI_FEATURES", "ask", raising=False)
    with pytest.raises(HTTPException) as e:
        run(ai_api.ai_cast("book", caller=_reader()))
    assert e.value.status_code == 404


def test_cast_of_someone_elses_private_book_is_not_found(d1):
    with pytest.raises(HTTPException) as e:
        run(ai_api.ai_cast("private", caller=_reader()))
    assert e.value.status_code == 404


def test_section_summaries_never_stop_in_mid_sentence():
    from app.services.ai import insights
    fifty = ("One two three four five. " * 10).strip()
    assert insights._trim_section(fifty) == fifty
    cut = insights._trim_section(("word " * 24 + "end. ") * 3)
    assert cut.endswith("end.") and len(cut.split()) == 50
