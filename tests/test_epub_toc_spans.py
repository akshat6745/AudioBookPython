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
    # First entry stops at the shared file; the last one runs on to the end.
    assert "Tail" not in got[0][1]
    assert got[1][1][-1] == "Tail"


def test_out_of_order_toc_does_not_duplicate_text():
    pages = [_page("p1", f"Alpha {LONG}"), _page("p2", "Alpha two"), _page("p3", f"Beta {LONG}")]
    toc = [epub.Link("p3.xhtml", "Beta", "b"), epub.Link("p1.xhtml", "Alpha", "a")]
    got = dict(_chapters(_build(pages, toc)))
    assert got["Beta"] == [f"Beta {LONG}"]
    assert got["Alpha"] == [f"Alpha {LONG}", "Alpha two"]
