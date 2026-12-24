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
            if system.startswith(insights.SPEAKER_SYSTEM):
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


def test_british_single_quoted_dialogue_counts_as_dialogue():
    british = ["Mrs Pemberton set down the teapot. ‘Well, I shan’t pretend.’",
               "‘It wasn’t my fault,’ said Aoife.", "She looked at the garden.", "‘And the roses?’",
               "'Gone,' said Aoife."]
    assert insights.quoted_paragraphs(british) == [0, 1, 3, 4]
    # Single quotes inside a double-quoted book are nested or scare quotes.
    american = ["“He said, ‘The ship leaves at dawn.’ That’s all.”", "Dross made a disappointed ‘tch.’",
                "No, not just ‘powerful.’ Overwhelming.", "“Fine,” Ines said.", "“Go,” he said."]
    assert insights.quoted_paragraphs(american) == [0, 3, 4]
    # Apostrophes alone are not dialogue.
    assert insights.quoted_paragraphs(["Eithan’s void key was empty.", "It's late."]) == []


def test_a_reanalysed_last_chapter_rebuilds_the_nodes_ending_there():
    d1 = SqliteD1()
    _book(d1, 25, parts={13})
    rt = jobs.AIRuntime(d1, PyramidProvider())
    for n in range(1, 26):
        _insight(d1, n)
        run(arcs.build_ready(rt, "book", n))
    built = {r["first_chapter"]: r["created_at"] for r in d1.rows("SELECT * FROM story_nodes")}
    d1.db.execute("UPDATE story_nodes SET summary = 'OLD'")
    d1.db.execute("UPDATE character_timeline SET text = 'OLD'")
    d1.db.commit()
    # A chapter in the middle of block 1-10: nothing is rebuilt yet (a pass
    # in order would otherwise rebuild the block once per chapter).
    run(arcs.forget_ending_at(d1, "book", 5))
    run(arcs.build_ready(rt, "book", 5))
    assert {r["summary"] for r in d1.rows("SELECT summary FROM story_nodes")} == {"OLD"}
    # Chapter 12 ends block 11-12 and arc 1-12: both rebuilt, and the arc's
    # timeline; block 1-10 keeps its summary until chapter 10 is re-analysed.
    run(arcs.forget_ending_at(d1, "book", 12))
    run(arcs.build_ready(rt, "book", 12))
    got = {(r["level"], r["first_chapter"]): r["summary"] for r in d1.rows("SELECT * FROM story_nodes")}
    assert got[(1, 1)] == "OLD" and got[(1, 13)] == "OLD"
    assert got[(1, 11)] != "OLD" and got[(2, 1)] != "OLD"
    assert {r["text"] for r in d1.rows("SELECT text FROM character_timeline")} == {
        "Mara grew.", "Tomas grew."}
    assert set(built) == {r["first_chapter"] for r in d1.rows("SELECT * FROM story_nodes")}


def test_deleting_a_book_forgets_its_ai_rows_only():
    d1 = SqliteD1()
    for book in ("book", "other_book"):
        for t in ("story_nodes", "character_timeline"):
            cols = "character, text" if t == "character_timeline" else "summary"
            vals = "'Mara', 'x'" if t == "character_timeline" else "'x'"
            d1.db.execute(f"INSERT INTO {t} (novel_id, level, first_chapter, last_chapter, {cols}, "
                          f"model, prompt_version) VALUES (?, 2, 1, 10, {vals}, 'm', 1)", [book])
        d1.db.execute("INSERT INTO chapter_insights (novel_id, chapter_number, summary, sections, "
                      "characters, speakers, mood_tags, is_story, model, prompt_version) "
                      "VALUES (?, 1, 's', '[]', '[]', '{}', '[]', 1, 'm', 7)", [book])
        d1.db.execute("INSERT INTO ai_answers (key, answer) VALUES (?, 'a')",
                      [ask.cache_key(book, ask.Position(3, 1), "who is Mara?")])
    d1.db.commit()
    # "book_" must not match "book" via LIKE's "_" wildcard (keys are "<id>:<hash>").
    assert run(insights.forget_novel(d1, "book")) == []
    for t in ("story_nodes", "character_timeline", "chapter_insights"):
        assert [r["novel_id"] for r in d1.rows(f"SELECT novel_id FROM {t}")] == ["other_book"], t
    assert [r["key"].split(":")[0] for r in d1.rows("SELECT key FROM ai_answers")] == ["other_book"]


def test_forgetting_a_book_where_the_ai_tables_dont_exist_only_reports_them():
    class NoTables:
        async def execute(self, sql, params=None):
            raise RuntimeError("no such table")
    assert len(run(insights.forget_novel(NoTables(), "book"))) == len(insights.NOVEL_TABLES) + 1


SPEECH = [
    "“I went down to the harbour,” said Holmes. “There I saw a man with a limp, and",   # 0 open
    "“he was carrying a parcel. ‘Leave it,’ he told the boy. I followed him",          # 1 open (nested ‘’)
    "“as far as the inn. That is all.”",                                               # 2 closes
    "“And then?” asked Watson.",                                                       # 3 own line
    "Holmes lit his pipe.",                                                            # 4 narration
    "“Nothing more,” he said.",                                                        # 5
]


def test_a_speech_over_several_paragraphs_is_one_run():
    assert insights.speech_runs(SPEECH) == [[0, 1, 2]]
    straight = ['"It began at dawn,', '"and ended at dusk."', '"Well?" said Ann.']
    assert insights.speech_runs(straight) == [[0, 1]]
    british = ["‘It was late,’ said Aoife. ‘We walked home and", "‘the Hendersons’ dog followed us.’",
               "‘Did it?’", "‘It did,’ she said."]
    assert insights.speech_runs(british) == [[0, 1]]
    italic = ["“The letter said: come at once, and", "(italic) “bring the papers.”"]
    assert insights.speech_runs(italic) == [[0, 1]]
    assert insights.speech_runs(["“Closed,” he said.", "“Another,” she said."]) == []


def test_lines_left_blank_inside_a_speech_take_its_speaker():
    got = insights.fill_speech_runs({0: "Holmes", 3: "Watson", 5: "Holmes"}, SPEECH)
    assert got == {0: "Holmes", 1: "Holmes", 2: "Holmes", 3: "Watson", 5: "Holmes"}
    # The tag can come late in the speech too.
    assert insights.fill_speech_runs({2: "Holmes"}, SPEECH)[0] == "Holmes"


TOLD = [
    "“I was shown into the office. A stout man sat there.",      # 0 the teller
    "“‘As governess?’ he asked.",                                # 1 retold
    "“‘Yes, sir.’",                                              # 2 retold
    "“‘What salary?’ he asked.",                                 # 3 retold
    "“I could hardly believe my ears.”",                         # 4 the teller
]


def test_retold_lines_never_give_their_speaker_to_the_tellers_narration():
    # Sherlock Holmes, The Copper Beeches: Miss Hunter's narration went to Mr. Rucastle.
    got = insights.fill_speech_runs({0: "Hunter", 1: "Rucastle", 3: "Rucastle"}, TOLD)
    assert got == {0: "Hunter", 1: "Rucastle", 2: "Hunter", 3: "Rucastle", 4: "Hunter"}
    # Only retold lines answered: the teller is unknown, so the blanks stay blank.
    only = {1: "Rucastle", 3: "Rucastle"}
    assert insights.fill_speech_runs(only, TOLD) == only
    # Narration that ends in a quote doesn't name the teller either (Monte Cristo ch 45).
    mixed = ["“The jeweller drew out a box. ‘Take your choice.’", "“The woman chose a gold chain."]
    assert insights.fill_speech_runs({0: "Joannes"}, mixed) == {0: "Joannes"}


def test_a_known_character_speaks_under_another_of_their_names():
    words = insights.text_words(["“You have it!” cried the King of Bohemia to the woman."])
    cast = [{"name": "Wilhelm von Ormstein", "aliases": ["the King of Bohemia"]},
            {"name": "Irene Adler", "aliases": ["the woman"]}, {"name": "Godfrey Norton"}]
    assert insights.speaker_here("Wilhelm von Ormstein", words, cast)
    assert not insights.speaker_here("Wilhelm von Ormstein", words, [])
    assert not insights.speaker_here("Irene Adler", words, cast)      # no name of hers here
    assert not insights.speaker_here("Godfrey Norton", words, cast)


def test_the_narrator_a_chapter_never_names_keeps_their_lines():
    paras = ["“What is it, then?” I asked.", "“A patient,” he said.", "“You horrify me.”",
             "“Stop it!” I cried."]
    cast = [{"name": "Dr. Watson", "aliases": ["Watson"]}, {"name": "Lestrade", "aliases": []}]
    said = {0: "Dr. Watson", 2: "Dr. Watson", 3: "Dr. Watson"}
    assert insights.told_by(said, paras, cast) == "Dr. Watson"
    assert insights.told_by(said, paras, []) == ""                          # not a known character
    assert insights.told_by({0: "Dr. Watson"}, paras, cast) == ""           # one line proves little
    assert insights.told_by({**said, 3: "Lestrade"}, paras, cast) == ""     # the model wavers
    slip = {**dict.fromkeys(range(5), "Dr. Watson"), 5: "Lestrade"}
    assert insights.told_by(slip, ["“No,” I said."] * 6, cast) == "Dr. Watson"   # one slip in six


def test_a_character_known_only_by_title_keeps_their_lines():
    cast = [{"name": "King of Hearts", "aliases": []},
            {"name": "Elise", "aliases": ["the woman"]}]
    words = insights.text_words(["“Read them,” said the King.", "The woman wept."])
    assert insights.speaker_here("King of Hearts", words, cast)
    assert not insights.speaker_here("Elise", words, cast)
    assert not insights.speaker_here("King of Hearts", {"alice"}, cast)


def test_a_character_telling_a_whole_chapter_keeps_it():
    paras = ["“So I travelled on.", "“I stopped, and I looked round.", "“The sun was red."]
    cast = [{"name": "Time Traveller", "aliases": []}]
    said = dict.fromkeys(range(3), "Time Traveller")
    assert insights.told_by(said, paras, cast) == "Time Traveller"
    assert insights.told_by({**said, 2: "Filby"}, paras, cast) == ""


def test_a_character_already_met_keeps_three_or_more_lines():
    cast = [{"name": "Billy Bones", "aliases": ["the captain"]}]
    said = {1: "Billy Bones", 2: "Billy Bones", 3: "Billy Bones", 4: "Flint", 5: "Flint", 6: "Flint"}
    assert insights.recurring_speakers(said, cast) == {"Billy Bones"}
    assert insights.recurring_speakers({1: "Billy Bones", 2: "Billy Bones"}, cast) == set()


def test_the_texts_own_said_tag_wins():
    cast = [{"name": "Alice", "aliases": []}, {"name": "The Gryphon", "aliases": ["Gryphon"]},
            {"name": "Sherlock Holmes", "aliases": ["Holmes"]}, {"name": "Mycroft Holmes", "aliases": []}]
    tag = insights.tagged_speaker
    assert tag("“Oh, a song,” Alice replied, so eagerly that the Gryphon said, “Hm!”", cast) == "Alice"
    assert tag("“Come on!” cried the Gryphon.", cast) == "The Gryphon"
    assert tag("“Quite so,” said Holmes.", cast) == ""              # two Holmeses
    assert tag("“Quite so,” said the stranger.", cast) == ""
    assert tag("“Under the sea—” (“I haven't,” said Alice)", cast) == ""
    assert tag("“Hello,” he said to Alice.", cast) == ""


def test_a_cut_name_never_ends_in_a_small_word():
    words = insights.text_words(["the youth and the time in the garden"])
    assert insights.name_in_text("the youth in the poem", words) == "the youth"
    assert insights.guard_speaker("The Time Traveller", words,
                                  insights._known_names([{"name": "Time Traveller"}])) == "The Time Traveller"


def test_a_missing_closing_quote_never_moves_the_next_speakers_line():
    # Monte Cristo ch 9: Villefort's speech lacks its closing quote in the book.
    paras = ["“Ah,” said Villefort, “go and rejoin your friends.",
             "“I am free, then, sir?” cried Dantès joyfully."]
    assert insights.speech_runs(paras) == [[0, 1]]
    got = insights.fill_speech_runs({0: "Villefort", 1: "Edmond Dantès"}, paras)
    assert got == {0: "Villefort", 1: "Edmond Dantès"}


# ── Audio rendering (studio) ─────────────────────────────────────────────────

def test_one_name_per_character_for_the_voice():
    cast = [{"name": "Yerin Arelius", "aliases": []}, {"name": "Wei Shi Lindon", "aliases": ["Lindon"]},
            {"name": "Ron Weasley", "aliases": []}, {"name": "Arthur Weasley", "aliases": []},
            {"name": "Yerin", "aliases": []}]
    assert insights.canonical_speaker("Yerin", cast) == "Yerin Arelius"
    assert insights.canonical_speaker("Lindon", cast) == "Wei Shi Lindon"        # alias
    assert insights.canonical_speaker("Weasley", cast) == "Weasley"              # two candidates
    assert insights.canonical_speaker("Dross", cast) == "Dross"
    # Monte Cristo: the father is not the son.
    family = [{"name": "Edmond Dantès", "aliases": []}, {"name": "Old Dantès", "aliases": []}]
    assert insights.canonical_speaker("Old Dantès", family) == "Old Dantès"
    assert insights.canonical_speaker("Dantès", family) == "Dantès"
    # Great Expectations: Joe is not Mrs. Joe; Lord Renoux is Renoux.
    assert insights.canonical_speaker("Joe Gargery", [{"name": "Mrs. Joe Gargery"}]) == "Joe Gargery"
    assert insights.canonical_speaker("Renoux", [{"name": "Lord Renoux"}]) == "Lord Renoux"


def test_bracketed_mind_speech_is_dialogue_but_footnotes_are_not():
    paras = ["[I like her,] Dross said. [Lots of eyes.]", "He read note [1] again.", "[sic]"]
    assert insights.quoted_paragraphs(paras) == [0]


def test_a_first_person_narrators_own_lines_get_the_narrator():
    paras = ["“The bus broke down,” I said. “I walked the last two miles.”",
             "“I said no!” he shouted.",                         # "I said" inside the quote
             "“You're late,” said Mrs Hale.",
             "“I didn't quit,” said I."]
    got = insights.narrator_lines({2: "Mrs Hale"}, paras)
    assert got == {0: "Narrator", 2: "Mrs Hale", 3: "Narrator"}


def test_delivery_and_casting_fields_are_only_asked_for_when_wanted():
    assert insights.speaker_schema() is insights.SPEAKER_SCHEMA
    item = insights.speaker_schema(True)["properties"]["speakers"]["items"]
    assert "tone" in item["required"] and "angry 3 shout" in item["properties"]["tone"]["enum"]
    assert "neutral 2" not in insights.TONES and "neutral whisper" in insights.TONES
    assert "gender" not in json.dumps(insights.story_schema(0))
    assert "gender" in json.dumps(insights.story_schema(0, casting=True))
    d = {}
    out = {"speakers": [{"p": 2, "name": "Ines", "tone": "angry 3 shout"},
                        {"p": 4, "name": "Ines", "tone": "fear whisper"},
                        {"p": 5, "name": "Rafael", "tone": "weird"},
                        {"p": 6, "name": "Rafael", "tone": "neutral"}]}
    assert insights.validate_speakers(out, {2, 4, 5, 6}, d) == {
        2: "Ines", 4: "Ines", 5: "Rafael", 6: "Rafael"}
    assert d == {2: {"emotion": "angry", "intensity": 3, "volume": "shout"},
                 4: {"emotion": "fear", "intensity": 1, "volume": "whisper"},
                 6: {"emotion": "neutral", "intensity": 1, "volume": "normal"}}
    story = insights.validate_story({"summary": "s", "mood_tags": [], "characters": [
        {"name": "Ines", "gender": "female", "age": "young"}, {"name": "Bo", "gender": "x"}]})
    assert story["characters"][0]["gender"] == "female" and "gender" not in story["characters"][1]
    merged = insights.merge_characters([[{"name": "Ines", "gender": "unknown"}],
                                        [{"name": "Ines", "gender": "female", "age": "young"}]])
    assert merged[0]["gender"] == "female" and merged[0]["age"] == "young"


def test_untagged_bracket_speech_gets_the_chapters_one_bracket_speaker():
    paras = ["[Safe?] Dross whispered.", "[At about twenty percent.]", "“We’ll be safe,” Lindon said.",
             "Dross shrugged. [The Dreadgod didn’t mention him.]", "[Or maybe it’s a trick.]"]
    got = insights.bracket_speaker({0: "Dross", 2: "Lindon", 3: "Dross"}, paras)
    assert got == {0: "Dross", 1: "Dross", 2: "Lindon", 3: "Dross", 4: "Dross"}
    # Two bracket speakers, or only one attributed line: left alone.
    assert insights.bracket_speaker({0: "Dross", 3: "Suriel"}, paras) == {0: "Dross", 3: "Suriel"}
    assert insights.bracket_speaker({0: "Dross"}, paras) == {0: "Dross"}


def test_a_chapter_that_failed_for_good_does_not_block_its_block():
    d1 = SqliteD1()
    _book(d1, 12)
    rt = jobs.AIRuntime(d1, PyramidProvider())
    for n in [1, 2, 3, 4, 5, 6, 7, 8, 10, 11]:   # chapter 9 failed
        _insight(d1, n)
    d1.db.execute("INSERT INTO ai_jobs (novel_id, chapter_number, priority, status, attempts) "
                  "VALUES ('book', 9, 0, 'failed', 3)")
    d1.db.commit()
    run(arcs.build_ready(rt, "book", 11))
    assert (1, 1, 10) in _nodes(d1)
    block = d1.rows("SELECT summary FROM story_nodes WHERE level = 1")[0]["summary"]
    assert "Chapter 9" not in block


def test_a_described_speaker_never_turns_into_the_person_described():
    words = {"hurrah", "camerfield", "crowd"}
    assert insights.name_in_text("a supporter of Camerfield", words) == ""
    assert insights.name_in_text("Mr. Camerfield", words) == "Mr. Camerfield"


def test_a_described_character_takes_the_real_name_once_it_is_given():
    early = [{"name": "the submarine commander", "aliases": ["the Unknown"], "facts": []}]
    now = [{"name": "Captain Nemo", "aliases": ["the submarine commander", "Nemo"], "facts": []}]
    (c,) = insights.merge_characters([early, now])
    assert c["name"] == "Captain Nemo" and "the submarine commander" in c["aliases"]
    beggar = [{"name": "the blind beggar", "aliases": ["Pew"], "facts": []}]
    (c,) = insights.settle_names(beggar, ["“Pew! That were a man,” said Silver. Pew was dead."])
    assert c["name"] == "Pew"
    assert insights.canonical_speaker("the blind beggar", [c]) == "Pew"


def test_a_title_or_a_name_already_there_is_not_a_better_name():
    assert insights.proper_name("the old man", ["Professor", "the stranger"]) == ""
    assert insights.proper_name("the engineer Forster", ["Forster"]) == ""
    assert insights.proper_name("The Time Traveller", ["Filby"]) == ""
    assert insights.proper_name("the magistrate", ["Genevan magistrate"]) == ""


def test_a_man_and_a_woman_under_the_same_description_stay_apart():
    victor = {"name": "the stranger", "aliases": [], "gender": "male", "role": "rescued traveller"}
    safie = {"name": "Safie", "aliases": ["the stranger"], "gender": "female", "role": "Felix's beloved"}
    out = insights.merge_characters([[victor], [safie]])
    assert [(c["name"], c["role"]) for c in out] == [
        ("the stranger", "rescued traveller"), ("Safie", "Felix's beloved")]


def test_a_grand_name_said_once_does_not_replace_the_duke():
    duke = [{"name": "the duke", "aliases": ["Bridgewater"], "facts": []}]
    text = ["“I am the rightful Bridgewater,” he said.", "The duke cried. Jim pitied the duke."]
    assert insights.settle_names(duke, text)[0]["name"] == "the duke"
    assert insights.merge_characters([duke])[0]["name"] == "the duke"


def test_the_narrator_as_a_speaker_gets_their_name():
    cast = [{"name": "Pierre Aronnax", "role": "narrator; professor"}, {"name": "Ned Land", "role": "harpooner"}]
    assert insights.name_narrator({1: "the narrator", 2: "Ned Land"}, cast) == {
        1: "Pierre Aronnax", 2: "Ned Land"}
    assert insights.name_narrator({1: "the narrator"}, cast[1:]) == {1: "the narrator"}


def test_a_short_first_name_is_the_known_character():
    cast = [{"name": "Huck Finn", "aliases": []}, {"name": "Tom Sawyer", "aliases": []}]
    assert insights.canonical_speaker("Huckleberry Finn", cast) == "Huck Finn"
    assert insights.canonical_speaker("Huck", cast) == "Huck Finn"
    assert insights.canonical_speaker("Mary Finn", cast) == "Mary Finn"
    (c,) = insights.guard_names([{"name": "Huckleberry Finn", "facts": []}], {"huckleberry"}, cast)
    assert c["name"] == "Huck Finn"


def test_a_speaker_known_only_by_title_is_kept():
    words = insights.text_words(["“No,” says the king."])
    assert insights.speaker_here("the king", words, [])
    assert insights.guard_speaker("the king", words, set()) == "the king"
    assert not insights.speaker_here("the queen", words, [])


def test_a_failed_timeline_is_built_with_the_next_chapter(monkeypatch):
    """The arc's row says "done": stored before its timeline, a failure in
    between left the arc without one for good."""
    d1, provider = SqliteD1(), PyramidProvider()
    _book(d1, 25, parts={13})
    rt = jobs.AIRuntime(d1, provider)
    real, broken = provider.complete, [True]

    async def complete(system, user, schema, max_tokens):
        if "characters" in schema["properties"] and broken:
            broken.clear()
            raise RuntimeError("Workers AI HTTP 502")
        return await real(system, user, schema, max_tokens)

    monkeypatch.setattr(provider, "complete", complete)
    for n in range(1, 13):
        _insight(d1, n)
    with pytest.raises(RuntimeError):
        run(arcs.build_ready(rt, "book", 12))
    _insight(d1, 13)
    run(arcs.build_ready(rt, "book", 13))
    assert (arcs.ARC, 1, 12) in _nodes(d1)
    assert d1.rows("SELECT DISTINCT first_chapter, last_chapter FROM character_timeline") == [
        {"first_chapter": 1, "last_chapter": 12}]


def test_a_name_starting_with_an_accented_capital_has_a_timeline():
    """SQLite's lower() only knows A-Z."""
    d1 = SqliteD1()
    d1.db.execute("INSERT INTO character_timeline (novel_id, level, first_chapter, last_chapter, character, "
                  "text, model, prompt_version) VALUES ('book', 2, 1, 12, 'Éowyn', 'She rode.', 'm', 1)")
    d1.db.commit()
    for name in ("Éowyn", "éowyn", "ÉOWYN"):
        assert [r["text"] for r in run(arcs.timeline(d1, "book", [name], 13))] == ["She rode."], name


@pytest.mark.parametrize("level", [arcs.ARC, arcs.SAGA])
def test_a_timeline_the_model_cannot_write_does_not_cost_the_summary(monkeypatch, level):
    """Unusable answers twice in a row: the recap still gets its summary, and
    the next chapters don't pay for the same calls again."""
    d1, provider = SqliteD1(), PyramidProvider()
    last = 12 if level == arcs.ARC else arcs.SAGA_CHAPTERS
    _book(d1, last + 1, parts={13} if level == arcs.ARC else set())
    rt = jobs.AIRuntime(d1, provider)
    real = provider.complete

    async def complete(system, user, schema, max_tokens):
        out, usage = await real(system, user, schema, max_tokens)
        broken = arcs.TIMELINE_SYSTEM if level == arcs.ARC else arcs.SAGA_TIMELINE_SYSTEM
        return ({"characters": "none"} if system == broken else out), usage

    monkeypatch.setattr(provider, "complete", complete)
    for n in range(1, last + 1):
        _insight(d1, n)
        run(arcs.build_ready(rt, "book", n))
    assert (level, 1, last) in _nodes(d1)
