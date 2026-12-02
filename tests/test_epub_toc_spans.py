"""TOC entries that span several spine files keep all their text."""
import os
import tempfile

from ebooklib import epub

from app.services.epub_parser import parse_epub_content


def _page(name, *paras):
    item = epub.EpubHtml(title=name, file_name=f"{name}.xhtml", lang="en")
    item.content = "<html><body>" + "".join(
        f'<p id="{p.split()[0].lower()}">{p}</p>' for p in paras
    ) + "</body></html>"
    return item


def _build(pages, toc, spine=None):
    book = epub.EpubBook()
    book.set_identifier("t")
    book.set_title("Test Book")
    book.add_author("A")
    for p in pages:
        book.add_item(p)
    book.toc = toc
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    book.spine = ["nav", *(spine or pages)]
    fd, path = tempfile.mkstemp(suffix=".epub")
    os.close(fd)
    try:
        epub.write_epub(path, book)
        return open(path, "rb").read()
    finally:
        os.remove(path)


def _chapters(data):
    _, chapters, _, _ = parse_epub_content(data)
    return [(c["chapterTitle"], c["content"]) for c in chapters]


LONG = "x" * 60  # past the parser's 50-character minimum


def test_entry_takes_following_files_until_next_entry():
    pages = [
        _page("p1", f"Alpha one {LONG}"), _page("p2", "Alpha two"), _page("p3", "Alpha three"),
        _page("p4", f"Beta one {LONG}"), _page("p5", "Beta two"),
    ]
    toc = [epub.Link("p1.xhtml", "Alpha", "a"), epub.Link("p4.xhtml", "Beta", "b")]
    got = _chapters(_build(pages, toc))
    assert [t for t, _ in got] == ["Alpha", "Beta"]
    assert got[0][1] == [f"Alpha one {LONG}", "Alpha two", "Alpha three"]
    # The last entry runs to the end of the spine.
    assert got[1][1] == [f"Beta one {LONG}", "Beta two"]


def test_one_file_per_entry_is_unchanged():
    pages = [_page("p1", f"Alpha {LONG}"), _page("p2", f"Beta {LONG}")]
    toc = [epub.Link("p1.xhtml", "Alpha", "a"), epub.Link("p2.xhtml", "Beta", "b")]
    got = _chapters(_build(pages, toc))
    assert got == [("Alpha", [f"Alpha {LONG}"]), ("Beta", [f"Beta {LONG}"])]


def test_files_before_the_first_entry_are_not_pulled_in():
    pages = [_page("cover", f"Cover blurb {LONG}"), _page("p1", f"Alpha {LONG}")]
    toc = [epub.Link("p1.xhtml", "Alpha", "a")]
    got = _chapters(_build(pages, toc))
    assert got == [("Alpha", [f"Alpha {LONG}"])]


def test_entries_sharing_a_file_take_no_extra_files():
    pages = [_page("p1", f"Alpha {LONG}", f"Beta {LONG}"), _page("p2", "Tail")]
    toc = [epub.Link("p1.xhtml#alpha", "Alpha", "a"), epub.Link("p1.xhtml#beta", "Beta", "b")]
    got = _chapters(_build(pages, toc))
    # Each stops at the next anchor; the last one runs on to the end.
    assert got[0][1] == [f"Alpha {LONG}"]
    assert got[1][1] == [f"Beta {LONG}", "Tail"]


def test_out_of_order_toc_does_not_duplicate_text():
    pages = [_page("p1", f"Alpha {LONG}"), _page("p2", "Alpha two"), _page("p3", f"Beta {LONG}")]
    toc = [epub.Link("p3.xhtml", "Beta", "b"), epub.Link("p1.xhtml", "Alpha", "a")]
    got = dict(_chapters(_build(pages, toc)))
    assert got["Beta"] == [f"Beta {LONG}"]
    assert got["Alpha"] == [f"Alpha {LONG}", "Alpha two"]


def _raw(name, html):
    item = epub.EpubHtml(title=name, file_name=f"{name}.xhtml", lang="en")
    item.content = f"<html><body>{html}</body></html>"
    return item


def test_anchored_chapters_in_one_file_stop_at_the_next_anchor():
    # Gutenberg style: headings straight under <body>.
    page = _raw("p1", f'<h2 id="c1">One</h2><p>First {LONG}</p>'
                      f'<h2 id="c2">Two</h2><p>Second {LONG}</p>'
                      f'<h2 id="c3">Three</h2><p>Third {LONG}</p>')
    toc = [epub.Link("p1.xhtml#c1", "One", "1"), epub.Link("p1.xhtml#c2", "Two", "2"),
           epub.Link("p1.xhtml#c3", "Three", "3")]
    got = dict(_chapters(_build([page], toc)))
    assert got["One"] == ["One", f"First {LONG}"]
    assert got["Two"] == ["Two", f"Second {LONG}"]
    assert got["Three"] == ["Three", f"Third {LONG}"]


def test_last_anchor_inside_a_wrapper_does_not_take_earlier_parts():
    # Nested TOC: a story wrapper div holding parts I and II.
    page = _raw("p1", f'<div><h2 id="s">A Story</h2><h3 id="i">I.</h3><p>Part one {LONG}</p>'
                      f'<h3 id="ii">II.</h3><p>Part two {LONG}</p></div><p>After {LONG}</p>')
    toc = [epub.Link("p1.xhtml#i", "I.", "1"), epub.Link("p1.xhtml#ii", "II.", "2")]
    got = dict(_chapters(_build([page], toc)))
    assert got["I."] == ["I.", f"Part one {LONG}"]
    assert got["II."] == ["II.", f"Part two {LONG}", f"After {LONG}"]


def test_anchor_on_body_means_the_whole_file():
    # Calibre style: the TOC points at <body id=...>; paragraphs stay separate.
    item = epub.EpubHtml(title="p1", file_name="p1.xhtml", lang="en")
    item.content = (f'<html><body id="start"><div><h1>One</h1><p>First {LONG}</p>'
                    f'<p>Second {LONG}</p></div></body></html>')
    toc = [epub.Link("p1.xhtml#start", "One", "1")]
    got = dict(_chapters(_build([item], toc)))
    assert got["One"] == ["One", f"First {LONG}", f"Second {LONG}"]


BODY = " ".join(["word"] * 120)  # a chapter's worth of text before a marker


def test_trailing_anchor_at_end_of_previous_file_starts_at_the_next_file():
    # Calibre split: the TOC points at an empty marker at the END of the file
    # before the chapter's own file.
    pages = [
        _raw("f0", f'<p>Front matter {BODY}</p><p><a id="c1"></a></p>'),
        _raw("f1", f'<h2>One</h2><p>First {BODY}</p><p><a id="c2"></a></p>'),
        _raw("f2", f'<h2>Two</h2><p>Second {LONG}</p>'),
    ]
    toc = [epub.Link("f0.xhtml#c1", "Chapter 1", "1"), epub.Link("f1.xhtml#c2", "Chapter 2", "2")]
    got = dict(_chapters(_build(pages, toc)))
    assert got["Chapter 1"] == ["One", f"First {BODY}"]
    assert got["Chapter 2"] == ["Two", f"Second {LONG}"]


def test_short_title_page_anchor_is_not_moved():
    # A part-title page (little text either side of its anchor) stays put, so
    # it doesn't swallow the next chapter's file.
    pages = [
        _raw("part1", '<h1 id="pt1">Part One</h1>'),
        _raw("ch1", f'<h2>One</h2><p>First {LONG}</p>'),
    ]
    toc = [epub.Link("part1.xhtml#pt1", "Part One", "p"), epub.Link("ch1.xhtml", "Chapter 1", "1")]
    got = _chapters(_build(pages, toc))
    assert [t for t, _ in got] == ["Chapter 1"]  # Part One is under 50 chars, skipped
    assert got[0][1] == ["One", f"First {LONG}"]


def test_toc_covering_too_little_falls_back_to_reading_order(monkeypatch):
    # A TOC this parser misreads returns a sliver of the book; reading order wins.
    from app.services import epub_parser
    big = " ".join(["word"] * 900)
    pages = [_raw(f"c{i}", f"<h2>Chapter {i}</h2><p>Text {i} {big}</p>") for i in (1, 2, 3)]
    toc = [epub.Link(f"c{i}.xhtml", f"Chapter {i}", str(i)) for i in (1, 2, 3)]
    monkeypatch.setattr(epub_parser, "extract_chapters_from_toc", lambda book: [
        {"chapterNumber": 1, "chapterTitle": "Sliver", "content": ["Text 1 only"], "images": []}])
    got = _chapters(_build(pages, toc))
    assert [t for t, _ in got] == ["Chapter 1", "Chapter 2", "Chapter 3"]
    assert sum(len(p.split()) for _, c in got for p in c) >= 3 * 900
