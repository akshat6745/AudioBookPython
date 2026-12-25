""""Contents" pages and repeated headings are left out of new books; books
already stored keep their chapter and paragraph numbers. (Synthetic books, a
real SQLite database, no network.)"""

import asyncio
import json
import sys
from pathlib import Path

import pytest
from ebooklib import epub

from app.core.local_d1 import LocalD1Client
from app.services import novel_store
from app.services.epub_parser import parse_epub_content
from tests.test_epub_toc_spans import _build, _raw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

PROSE = ("She went down to the harbour before it was light and waited there for the boat, "
         "though nobody had told her when it would come or who would be aboard.")
NAMES = ["CHAPTER I JONATHAN HARKER'S JOURNAL", "CHAPTER II THE LOCKED DOOR", "CHAPTER III THE SEA"]


def _book(contents_html, chapters=None, contents_title="Contents"):
    """A Gutenberg-like book: the list of chapters, then one file per chapter."""
    chapters = chapters or [
        (n, f"<h2>{n[:n.index(' ', 8)]}<br/>{n[n.index(' ', 8) + 1:].replace(chr(39), chr(8217))}</h2>"
            f"<p>{PROSE}</p>")
        for n in NAMES]
    pages = [_raw("p0", contents_html)] + [_raw(f"p{i}", h) for i, (_, h) in enumerate(chapters, 1)]
    toc = [epub.Link("p0.xhtml", contents_title, "c")] + [
        epub.Link(f"p{i}.xhtml", t, str(i)) for i, (t, _) in enumerate(chapters, 1)]
    return _build(pages, toc)


CONTENTS = "<h2>CONTENTS</h2>" + "".join(f"<p>{n} {i}</p>" for i, n in enumerate(NAMES, 1))


@pytest.fixture
def d1(monkeypatch):
    db, texts = LocalD1Client(":memory:"), {}
    db.texts = texts

    def store_text(slug, number, text):
        texts[number] = text.split("\n\n")
        return f"{slug}/{number}"

    monkeypatch.setattr(novel_store, "get_d1_client", lambda: db)
    monkeypatch.setattr(novel_store, "upload_chapter_text_to_r2", store_text)
    return db


def _store(d1, data):
    novel, chapters, _, _ = parse_epub_content(data)
    slug = asyncio.run(novel_store.store_novel(novel, chapters, None, user_id=None, is_public=True))
    rows = d1.rows("SELECT chapter_number, title FROM chapters ORDER BY chapter_number")
    return slug, [(r["chapter_number"], r["title"], d1.texts[r["chapter_number"]]) for r in rows]


def _content(d1, title, html):
    """What is stored of one chapter."""
    return _store(d1, _build([_raw("p1", html)], [epub.Link("p1.xhtml", title, "1")]))[1][0][2]


@pytest.mark.parametrize("title", ["Contents", "CONTENTS.", "Table of Contents"])
def test_contents_page_is_not_a_chapter(d1, title):
    slug, got = _store(d1, _book(CONTENTS, contents_title=title))
    assert [(n, t) for n, t, _ in got] == list(enumerate(NAMES, 1))
    assert d1.rows("SELECT total_chapters AS n FROM novels")[0]["n"] == 3


def test_contents_table_is_not_a_chapter(d1):
    table = "<h2>Contents</h2><table>" + "".join(
        f"<tr><td>{n}</td><td>Page {i}</td></tr>" for i, n in enumerate(NAMES * 8, 1)) + "</table>"
    assert [t for _, t, _ in _store(d1, _book(table))[1]] == NAMES


def test_contents_page_that_runs_into_the_story_is_kept(d1):
    # The TOC skips the prologue, so its text is part of the "Contents" entry.
    got = _store(d1, _book(CONTENTS + f"<h2>Prologue</h2><p>{PROSE}</p>"))[1]
    assert [t for _, t, _ in got] == ["Contents", *NAMES]
    assert PROSE in got[0][2]


def test_a_chapter_about_contents_is_kept(d1):
    html = f"<h2>Contents</h2><p>{PROSE}</p>"
    assert _content(d1, "Contents", html) == [PROSE]


def test_repeated_heading_is_left_out(d1):
    got = _store(d1, _book(CONTENTS))[1]
    assert [c for _, _, c in got] == [[PROSE]] * 3


@pytest.mark.parametrize("title,html,want", [
    ("The Sea", "<h2>THE SEA.</h2>", []),
    ("Chapter 4: The Sea", "<h2>Chapter 4</h2>", []),
    ("The Sea", "<p>4</p><p>The Sea</p>", ["4"]),                     # the number is new, the title isn't
    ("Chapter 4", "<h2>Chapter 4</h2><h3>The Sea</h3>", ["The Sea"]),   # so is a subtitle
    ("अध्याय १: सागर", "<h2>अध्याय १</h2><h2>सागर</h2>", []),
    ("The Sea", "<p>The Sea was calm.</p>", ["The Sea was calm."]),
    ("The Sea", "<p>The</p>", ["The"]),
    ("No, No, No", "<p>No.</p>", ["No."]),
    ("Chapter 4", "<h2>Chapter 14</h2>", ["Chapter 14"]),
])
def test_only_the_repeat_of_the_title_goes(d1, title, html, want):
    assert _content(d1, title, f"{html}<p>{PROSE}</p>") == [*want, PROSE]


def test_italic_marks_follow_their_paragraph(d1):
    _content(d1, "The Sea", f"<h2>The Sea</h2><p><i>{PROSE}</i></p><p>{PROSE}</p>")
    assert json.loads(d1.rows("SELECT italic_paragraphs AS i FROM chapters")[0]["i"]) == [0]


def test_a_stored_book_keeps_its_numbers(d1):
    """Stored by the old code with a chapter missing, and already being read:
    adding it again completes it without moving the reader's place."""
    novel, chapters, _, _ = parse_epub_content(_book(CONTENTS))
    d1.db.execute("INSERT INTO novels (id, title, total_chapters, updated_at) "
                  "VALUES ('test-book', 'Test Book', 4, datetime('now', '-1 day'))")
    d1.db.commit()
    slug, got = _store(d1, _book(CONTENTS))
    assert slug == "test-book"
    assert [(n, t) for n, t, _ in got] == list(enumerate(["Contents", *NAMES], 1))
    assert got[1][2][:2] == ["CHAPTER I", "JONATHAN HARKER’S JOURNAL"]

    _, again = _store(d1, _book(CONTENTS))   # complete now: left alone
    assert again == got


def _cut_off(d1, stored, total):
    """Being read, with only these chapters of it stored (by an older parser)."""
    d1.db.execute("INSERT INTO novels (id, title, total_chapters, updated_at) "
                  "VALUES ('test-book', 'Test Book', ?, datetime('now', '-1 day'))", [total])
    for n, (title, content) in enumerate(stored, 1):
        d1.texts[n] = content
        d1.db.execute("INSERT INTO chapters (id, novel_id, chapter_number, title, r2_content_path) "
                      "VALUES (?, 'test-book', ?, ?, 'k')", [f"test-book_ch_{n}", n, title])
    d1.db.commit()


def test_completing_a_stored_book_leaves_the_chapters_it_has(d1):
    """The parser may split their paragraphs differently by now."""
    stored = [("Contents", ["Stored", "as", "it was."]), (NAMES[0], ["Heading", "Two", "halves."])]
    _cut_off(d1, stored, 4)
    _, got = _store(d1, _book(CONTENTS))
    assert [(t, c) for _, t, c in got[:2]] == stored
    assert [t for _, t, _ in got] == ["Contents", *NAMES] and PROSE in got[3][2]


@pytest.mark.parametrize("stored,total", [
    ([("Part One", ["Twice."]), ("Contents", ["List."])], 5),   # the old parser told a part's start twice
    ([("Contents", ["List."])], 9),
])
def test_a_stored_book_that_is_numbered_differently_now_is_left_alone(d1, stored, total):
    _cut_off(d1, stored, total)
    slug, got = _store(d1, _book(CONTENTS))
    assert slug is None and [(t, c) for _, t, c in got] == stored
    assert d1.rows("SELECT total_chapters AS n FROM novels")[0]["n"] == total


@pytest.mark.parametrize("chapters_html", [
    None,
    [("Chapter 1", f"<h2>Chapter 1</h2><h2>Chapter 1</h2><p>{PROSE}</p>")],   # one of the two goes
])
def test_reupload_compares_with_the_book_as_it_was_stored(chapters_html):
    reupload = pytest.importorskip("reupload_novels")
    _, chapters, _, _ = parse_epub_content(_book(CONTENTS, chapters_html))
    for stored in (chapters, reupload.tidy_chapters(chapters)):
        rows = [{"chapter_number": c["chapterNumber"], "title": c["chapterTitle"]} for c in stored]
        old = {c["chapterNumber"]: [p.strip() for p in c["content"]] for c in stored}
        same = reupload.parsed_like_stored(chapters, rows, old)
        assert reupload.compare(same, old)["same"]


def test_upload_reports_the_stored_chapter_count(d1, monkeypatch):
    from app.api import epub as epub_api
    from tests.test_upload_hardening import _upload

    d1.db.execute("INSERT INTO users (id, username, password) VALUES ('u1', 'reader', 'x')")
    d1.db.commit()
    monkeypatch.setattr(epub_api, "get_d1_client", lambda: d1)
    assert asyncio.run(_upload(_book(CONTENTS))).chapterCount == 3
