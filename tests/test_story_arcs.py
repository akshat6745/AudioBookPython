"""Big-picture memory: the summary pyramid, character timelines, their
spoiler safety in Ask, question routing, and the name spoiler guard."""

import json

import pytest

from app.services.ai import arcs, ask, insights, jobs
from app.services.ai.provider import Usage
from tests.ai_fakes import SqliteD1, run


# ── Boundaries ───────────────────────────────────────────────────────────────

def test_part_titles():
    for t in ["PART ONE", "Part I: Slave", "Book Three", "Volume 4 - The Gate", "part 2"]:
        assert arcs.is_part_title(t), t
    for t in ["Chapter 12", "Volume 3, Chapter 12", "The Book of Days", "Partners", None, ""]:
        assert not arcs.is_part_title(t), t


def test_long_summaries_are_cut_after_a_whole_sentence():
    text = "Yerin fought a leviathan. Lindon built defenses with Dross. " + "Then more words " * 20
    assert arcs.trim_sentences(text, 15) == "Yerin fought a leviathan. Lindon built defenses with Dross."
    assert arcs.trim_sentences("Short one.", 15) == "Short one."


def test_ranges_follow_parts_and_the_grid():
    assert arcs.arc_range(7, []) == (1, 50)
    assert arcs.arc_range(60, []) == (51, 100)
    # The Final Empire: PART ONE at 4, PART TWO at 13.
    assert arcs.arc_range(2, [4, 13]) == (1, 3)
    assert arcs.arc_range(9, [4, 13]) == (4, 12)
    assert arcs.arc_range(13, [4, 13]) == (13, 50)
    assert arcs.block_range(9, (4, 12)) == (4, 12)
    assert arcs.block_range(25, (13, 50)) == (23, 32)
    assert arcs.block_range(49, (13, 50)) == (43, 50)
    assert arcs.saga_range(3000) == (2501, 3000)


def test_arcs_also_close_by_words():
    rows = [{"chapter_number": n, "title": f"Chapter {n}", "word_count": 5000} for n in range(1, 51)]
    rows[19]["title"] = "PART TWO"                      # chapter 20
    starts = arcs.arc_starts(rows)
    # 16 x 5,000 words = 80,000: chapter 17 starts the next arc; part two
    # starts at 20 and restarts the count.
    assert starts == [17, 20, 36]
    assert arcs.arc_range(5, starts) == (1, 16)
    assert arcs.arc_range(18, starts) == (17, 19)
    assert arcs.arc_range(40, starts) == (36, 50)
    assert arcs.saga_range(3001) == (3001, 3500)


# ── Building during analysis ─────────────────────────────────────────────────

class PyramidProvider:
    """Summaries that name the chapters they were written from; timelines
    that name the character."""

    name = "self_hosted"
    model = "fake"

    def __init__(self):
        self.calls = []

    async def complete(self, system, user, schema, max_tokens):
        self.calls.append({"system": system, "user": user})
        props = schema["properties"]
        if "summary" in props:
            first = user.splitlines()[0].split(":")[0]
            last = user.splitlines()[-1].split(":")[0]
            return {"summary": f"Summary of {first} to {last}."}, Usage(self.name, 10)
        names = props["characters"]["items"]["properties"]["name"]["enum"]
        return {"characters": [{"name": n, "change": f"{n} grew."} for n in names]}, \
            Usage(self.name, 10)


def _book(d1, n_chapters, parts=()):
    d1.db.execute("INSERT INTO novels (id, title) VALUES ('book', 'Book')")
    for n in range(1, n_chapters + 1):
        title = f"PART {n}" if n in parts else f"Chapter {n}"
        d1.db.execute("INSERT INTO chapters (id, novel_id, chapter_number, title, r2_content_path) "
                      "VALUES (?, 'book', ?, ?, ?)", [f"c{n}", n, title, f"k{n}"])
    d1.db.commit()


def _insight(d1, n, story=True):
    chars = [{"name": "Mara", "aliases": [], "role": "courier", "facts": [f"did thing {n}"]},
             {"name": "Tomas", "aliases": [], "role": "guard", "facts": []}]
    d1.db.execute(
        "INSERT INTO chapter_insights (novel_id, chapter_number, summary, sections, characters, "
        "speakers, mood_tags, is_story, model, prompt_version) "
        "VALUES ('book', ?, ?, '[]', ?, '{}', '[]', ?, 'm', 6)",
        [n, f"Events of chapter {n}." if story else "", json.dumps(chars if story else []),
         int(story)])
    d1.db.commit()


def _nodes(d1):
    return [(r["level"], r["first_chapter"], r["last_chapter"]) for r in
            d1.rows("SELECT * FROM story_nodes ORDER BY level, first_chapter")]


def test_nodes_are_built_once_complete_and_never_for_a_growing_tail():
    d1 = SqliteD1()
    _book(d1, 25, parts={13})
    rt = jobs.AIRuntime(d1, PyramidProvider())
    for n in range(1, 26):
        _insight(d1, n)
        run(arcs.build_ready(rt, "book", n))
    # Arc 1-12 (part two starts at 13): blocks 1-10, 11-12, then the arc and
    # its timeline. Arc 13-50 isn't complete (the book stops at 25), but its
    # first block is.
    assert _nodes(d1) == [(1, 1, 10), (1, 11, 12), (1, 13, 22), (2, 1, 12)]
    arc = d1.rows("SELECT summary FROM story_nodes WHERE level = 2")[0]["summary"]
    assert arc == "Summary of Chapters 1-10 to Chapters 11-12."
    lines = d1.rows("SELECT character, first_chapter, last_chapter FROM character_timeline")
    assert {(r["character"], r["first_chapter"], r["last_chapter"]) for r in lines} == {
        ("Mara", 1, 12), ("Tomas", 1, 12)}
    # Re-running builds nothing new.
    calls = len(rt.provider.calls)
    run(arcs.build_ready(rt, "book", 25))
    assert len(rt.provider.calls) == calls


def test_a_node_waits_for_every_chapter_in_it():
    d1 = SqliteD1()
    _book(d1, 12)
    rt = jobs.AIRuntime(d1, PyramidProvider())
    for n in [1, 2, 3, 4, 5, 6, 7, 8, 10]:   # chapter 9 not analysed yet
        _insight(d1, n)
        run(arcs.build_ready(rt, "book", n))
    assert _nodes(d1) == []
    _insight(d1, 9)
    run(arcs.build_ready(rt, "book", 9))
    assert _nodes(d1) == [(1, 1, 10)]


def test_process_chapter_builds_arcs_and_survives_their_failure(monkeypatch):
    d1 = SqliteD1()
    _book(d1, 10)
    for n in range(1, 10):
        _insight(d1, n)

    async def boom(*a, **k):
        raise RuntimeError("model down")
    monkeypatch.setattr(arcs, "build_ready", boom)

    async def fake_analyse(rt, paragraphs, cast):
        return {"summary": "Ten.", "characters": [], "mood_tags": [], "story": True,
                "sections": [], "speakers": {}}

    async def fake_load(_d1, job):
        return ["Some text."]
    monkeypatch.setattr(insights, "analyse", fake_analyse)
    monkeypatch.setattr(insights, "load_paragraphs", fake_load)
    rt = jobs.AIRuntime(d1, PyramidProvider())
    run(insights.process_chapter(rt, jobs.Job("book", 10, 1)))   # no exception
    assert d1.rows("SELECT summary FROM chapter_insights WHERE chapter_number = 10")[0]["summary"] == "Ten."


# ── Ask: spoiler safety and routing ──────────────────────────────────────────

TEXT = ["Mara walked to the gate.", "Tomas waved.", "She hid the letter in her boot.",
        "The bell rang twice."]


class FakeChat:
    name = "self_hosted"
    model = "fake"

    def __init__(self):
        self.calls = []

    async def chat(self, system, messages, max_tokens):
        self.calls.append({"system": system, "messages": messages, "max_tokens": max_tokens})
        return "An answer.", Usage(self.name, 50)


@pytest.fixture
def book():
    d1 = SqliteD1()
    _book(d1, 30)
    for n in range(1, 31):
        _insight(d1, n)

    def node(level, a, b, text):
        d1.db.execute("INSERT INTO story_nodes (novel_id, level, first_chapter, last_chapter, "
                      "summary, model, prompt_version) VALUES ('book', ?, ?, ?, ?, 'm', 1)",
                      [level, a, b, text])

    def line(level, a, b, who, text):
        d1.db.execute("INSERT INTO character_timeline (novel_id, level, first_chapter, "
                      "last_chapter, character, text, model, prompt_version) "
                      "VALUES ('book', ?, ?, ?, ?, ?, 'm', 1)", [level, a, b, who, text])

    node(1, 1, 10, "BLOCK-1-10")
    node(1, 11, 20, "BLOCK-11-20")
    node(2, 1, 20, "ARC-ONE")
    node(1, 21, 30, "SECRET-BLOCK-21-30")
    node(2, 21, 30, "SECRET-ARC-TWO")       # ends after (or at) the listener's chapter
    line(2, 1, 20, "Mara", "MARA-ARC-ONE")
    line(2, 21, 30, "Mara", "SECRET-MARA-ARC-TWO")
    d1.db.commit()
    return d1


def _ask(d1, question, chapter=25, paragraph=1, **kw):
    chat = FakeChat()
    run(ask.ask(ai_db=d1, d1=d1, chat=chat, novel_id="book", user_id="u", pos=ask.Position(
        chapter, paragraph), question=question, history=[], read_paragraphs=lambda k: TEXT,
        daily_limit=99, use_cache=False, **kw))
    return chat.calls[-1]


def test_an_arc_ending_after_the_listeners_chapter_is_never_sent(book):
    for chapter in (25, 30):   # inside arc two, and at its last chapter
        sent = json.dumps(_ask(book, "Summarise the story so far", chapter)["messages"])
        # A book this short fits the packet chapter by chapter.
        assert "Events of chapter 1." in sent
        assert "SECRET" not in sent
        # The arc they're inside is told by chapter summaries up to their chapter only.
        assert f"Events of chapter {chapter - 1}." in sent
        assert f"Events of chapter {chapter}." not in sent


def test_the_story_is_told_finer_while_it_fits_the_budget(book):
    def texts(budget):
        return [i["summary"] for i in run(arcs.cover(book, "book", 25, budget_words=budget))]
    coarse = texts(0)
    assert coarse[0] == "ARC-ONE" and not any("SECRET" in t for t in coarse)
    assert texts(len(" ".join(coarse).split()))[0] == "ARC-ONE"   # no room: unchanged
    fine = texts(10_000)
    assert fine == [f"Events of chapter {n}." for n in range(1, 25)]


def test_big_picture_questions_route_to_the_timeline(book):
    call = _ask(book, "Give me Mara's entire character development")
    sent = call["messages"][-1]["content"]
    assert call["system"] == ask.BIG_SYSTEM
    assert "How Mara has changed so far" in sent and "MARA-ARC-ONE" in sent
    assert "SECRET" not in sent
    # The timeline tells chapters 1-20: the story is only told from chapter 21.
    assert "ARC-ONE" not in sent.replace("MARA-ARC-ONE", "")
    assert "Events of chapter 24." in sent
    # The latest facts are told oldest first, each with the chapter that stated it.
    facts = sent.split("Latest facts about Mara (oldest first):\n")[1].split("\n\n")[0]
    assert facts.splitlines() == [f"- Chapter {n}: did thing {n}" for n in range(17, 25)]


def test_needle_questions_still_use_search(book, monkeypatch):
    seen = []
    real = ask.retrieve

    async def spy(*a, **k):
        seen.append(a[2])
        return await real(*a, **k)
    monkeypatch.setattr(ask, "retrieve", spy)
    call = _ask(book, "Where did Mara hide the letter?")
    sent = call["messages"][-1]["content"]
    assert seen == ["Where did Mara hide the letter?"]
    assert call["system"] == ask.SYSTEM
    assert "How Mara has changed" not in sent and "ARC-ONE" not in sent
    assert "Earlier chapters:" in sent


@pytest.mark.parametrize("q", [
    "Give me Sunny's entire character development",
    "How has Vin changed so far?",
    "Summarise the story so far",
    "Tell me everything about Kelsier",
    "What has happened up to now?",
    "Describe Lindon's journey",
    "Catch me up",
])
def test_big_picture_detection(q):
    assert ask.is_big_picture(q)


@pytest.mark.parametrize("q", [
    "Where did Mara hide the letter?",
    "Who is Tomas?",
    "What happened to the earring?",
    "Why did the bell ring twice?",
    "What did Kelsier say to Vin on the roof?",
])
def test_needle_detection(q):
    assert not ask.is_big_picture(q)


# ── Spoiler guard ────────────────────────────────────────────────────────────

def test_names_from_outside_the_text_are_cut_down_or_dropped():
    words = insights.text_words(["A stranger came; he gave his name as Mason.",
                                 "Mr. Rochester frowned. Jane watched."])
    chars = [
        {"name": "Bertha Mason", "aliases": [], "role": "stranger", "facts": ["came from Jamaica"]},
        {"name": "Edward Fairfax Rochester", "aliases": ["Mr. Rochester"], "role": "master",
         "facts": []},
        {"name": "Grace Poole", "aliases": [], "role": "servant", "facts": []},
        {"name": "Jane Eyre", "aliases": [], "role": "narrator", "facts": []},
        {"name": "Mason", "aliases": [], "role": "visitor", "facts": ["arrived at dusk"]},
    ]
    out = insights.guard_names(chars, words, cast=[{"name": "Jane Eyre", "aliases": []}])
    by = {c["name"]: c for c in out}
    assert "Bertha Mason" not in by and "Grace Poole" not in by       # spoiler / not here
    assert by["Mason"]["facts"] == ["came from Jamaica", "arrived at dusk"]   # merged
    assert "Mr. Rochester" in by                                      # grounded alias
    assert "Jane Eyre" in by                                          # known cast
    assert insights.guard_speaker("Bertha Mason", words, set()) == "Mason"
    assert insights.guard_speaker("Grace Poole", words, set()) == ""
    assert insights.guard_speaker("Jane Eyre", words, {"jane eyre"}) == "Jane Eyre"


def test_analysis_never_stores_a_name_the_chapter_does_not_use():
    class Leaky:
        name = "self_hosted"
        model = "fake"

        async def complete(self, system, user, schema, max_tokens):
            if system == insights.SPEAKER_SYSTEM:
                return {"speakers": [{"p": 1, "name": "Bertha Mason"}]}, Usage(self.name, 1)
            return {"summary": "A stranger called Mason arrived.", "mood_tags": [], "story": True,
                    "sections": [], "characters": [
                        {"name": "Bertha Mason", "aliases": [], "role": "stranger",
                         "facts": ["arrived"]}]}, Usage(self.name, 1)

    paragraphs = ["A stranger came to the hall at dusk. " * 20,
                  '"I am Mason," the stranger said, "from Spanish Town."']
    rt = jobs.AIRuntime(SqliteD1(), Leaky())
    out = run(insights.analyse(rt, paragraphs, cast=[]))
    assert [c["name"] for c in out["characters"]] == ["Mason"]
    assert out["speakers"] == {1: "Mason"}
    assert "Bertha" not in json.dumps(out)


# ── Packet size on a very long book ──────────────────────────────────────────

def _words(n, tag):
    return " ".join([tag] + ["word"] * (n - 1))


@pytest.fixture(scope="module")
def shadow_slave():
    """3,000 chapters, every summary and timeline line at its maximum length."""
    d1 = SqliteD1()
    d1.db.execute("INSERT INTO novels (id, title) VALUES ('ss', 'Long')")
    chars = json.dumps([{"name": "Sunny", "aliases": [], "role": "protagonist",
                         "facts": [_words(15, "fact")] * 4},
                        {"name": "Nephis", "aliases": [], "role": "ally", "facts": []}])
    for n in range(1, 3001):
        d1.db.execute("INSERT INTO chapters (id, novel_id, chapter_number, title, r2_content_path) "
                      "VALUES (?, 'ss', ?, ?, ?)", [f"c{n}", n, f"Chapter {n}", f"k{n}"])
        d1.db.execute(
            "INSERT INTO chapter_insights (novel_id, chapter_number, summary, sections, characters, "
            "speakers, mood_tags, model, prompt_version) VALUES ('ss', ?, ?, ?, ?, '{}', '[]', 'm', 6)",
            [n, _words(insights.SUMMARY_MAX_WORDS, f"ch{n}"),
             json.dumps([{"end": 3, "summary": _words(insights.SECTION_MAX_WORDS, "sec")}]), chars])
    node = ("INSERT INTO story_nodes (novel_id, level, first_chapter, last_chapter, summary, model, "
            "prompt_version) VALUES ('ss', ?, ?, ?, ?, 'm', 1)")
    line = ("INSERT INTO character_timeline (novel_id, level, first_chapter, last_chapter, character, "
            "text, model, prompt_version) VALUES ('ss', ?, ?, ?, 'Sunny', ?, 'm', 1)")
    for a in range(1, 3001, 10):
        d1.db.execute(node, [1, a, a + 9, _words(arcs.SUMMARY_WORDS[1], "block")])
    for a in range(1, 3001, 50):   # the most arcs a saga can hold: 10 of 50 chapters
        d1.db.execute(node, [2, a, a + 49, _words(arcs.SUMMARY_WORDS[2], "arc")])
        d1.db.execute(line, [2, a, a + 49, _words(arcs.TIMELINE_WORDS, "tl-arc")])
    for a in range(1, 3001, 500):
        d1.db.execute(node, [3, a, a + 499, _words(arcs.SUMMARY_WORDS[3], "saga")])
        d1.db.execute(line, [3, a, a + 499, _words(arcs.TIMELINE_WORDS, "tl-saga")])
    d1.db.commit()
    return d1


@pytest.mark.parametrize("q", ["Give me Sunny's entire character development",
                               "Summarise the story so far"])
def test_big_picture_packet_at_chapter_3000_stays_small(shadow_slave, q):
    para = " ".join(["Sunny ran through the dark hall."] * 8)   # ~50 words per paragraph
    chat = FakeChat()
    run(ask.ask(ai_db=shadow_slave, d1=shadow_slave, chat=chat, novel_id="ss", user_id="u",
                pos=ask.Position(3000, 30), question=q, history=[],
                read_paragraphs=lambda k: [para] * 40, daily_limit=99, use_cache=False))
    sent = chat.calls[-1]["messages"][-1]["content"]
    n = len(sent.split())
    print(f"\n{q!r} at chapter 3000: {n} words: " + ", ".join(
        f"{part.splitlines()[0][:28]!r} {len(part.split())}" for part in sent.split("\n\n")
        if len(part.split()) > 60))
    assert chat.calls[-1]["system"] == ask.BIG_SYSTEM
    assert n <= 3000
    assert "ch3000" not in sent   # nothing from the chapter being heard but what was heard


def test_needle_packet_at_chapter_3000_for_comparison(shadow_slave):
    para = " ".join(["Sunny ran through the dark hall."] * 8)
    chat = FakeChat()
    run(ask.ask(ai_db=shadow_slave, d1=shadow_slave, chat=chat, novel_id="ss", user_id="u",
                pos=ask.Position(3000, 30), question="Where did Sunny hide the knife?", history=[],
                read_paragraphs=lambda k: [para] * 40, daily_limit=99, use_cache=False))
    sent = chat.calls[-1]["messages"][-1]["content"]
    print(f"\nneedle question at chapter 3000: {len(sent.split())} words")
    assert chat.calls[-1]["system"] == ask.SYSTEM


@pytest.mark.parametrize("fact,vague", [
    ("was taught by Lindon", True),
    ("Was told by the Sage of Red Faith.", True),
    ("was taught to read by Lindon", False),
    ("Lindon taught her to read", False),
    ("was beaten by Camon", False),
    ("is being examined by the Sage of Red Faith", False),
])
def test_facts_that_only_say_who_are_dropped(fact, vague):
    assert insights.fact_vague(fact) is vague
    kept = insights.ground_characters([{"name": "Yerin", "facts": [fact]}],
                                      {"lindon", "sage", "red", "faith", "camon", "was"})
    assert (kept[0]["facts"] == []) is vague
