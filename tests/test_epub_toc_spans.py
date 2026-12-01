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
