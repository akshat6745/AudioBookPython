"""Layouts found in real EPUBs, as small hand-made files (not written by
ebooklib, which tidies them): no text lost, repeated or run together."""

import io
import random
import re
import zipfile
from urllib.parse import unquote
from xml.sax.saxutils import escape

import pytest

from app.services.epub_parser import parse_epub_content

PROSE = ("She went down to the harbour before it was light and waited there for the boat, though "
         "nobody had told her when it would come, day")


def _entries(toc=()):
    return "".join(
        f'<navPoint id="n"><navLabel><text>{escape(title)}</text></navLabel><content src="{href}"/>'
        f'{_entries(*children)}</navPoint>' for title, href, *children in toc)


def _chapters(files, toc=None, title="T", author="A", ncx="toc.ncx", media_type="application/xhtml+xml"):
    """[(title, paragraphs)] of a book with these (name, body) files."""
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        z.writestr("mimetype", "application/epub+zip")
        z.writestr("META-INF/container.xml",
                   '<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container" version="1.0"><rootfiles>'
                   '<rootfile full-path="O/c.opf" media-type="application/oebps-package+xml"/></rootfiles></container>')
        items = "".join(f'<item id="i{i}" href="{name}" media-type="{media_type}"/>'
                        for i, (name, _) in enumerate(files))
        for name, body in files:
            z.writestr("O/" + unquote(name),
                       '<html xmlns="http://www.w3.org/1999/xhtml"><head><title/></head>\n'
                       f'<body>\n{body}\n</body></html>')
        if toc is not None:
            items += f'<item id="ncx" href="{ncx}" media-type="application/x-dtbncx+xml"/>'
            z.writestr("O/" + ncx, '<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" version="2005-1">'
                                   f'<navMap>{_entries(toc)}</navMap></ncx>')
        spine = "".join(f'<itemref idref="i{i}"/>' for i in range(len(files)))
        z.writestr("O/c.opf",
                   '<package xmlns="http://www.idpf.org/2007/opf" version="2.0"><metadata '
                   f'xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>{title}</dc:title><dc:creator>{author}</dc:creator>'
                   f'</metadata><manifest>{items}</manifest><spine{" toc=" + chr(34) + "ncx" + chr(34) if toc is not None else ""}>'
                   f'{spine}</spine></package>')
    novel, chapters, _, _ = parse_epub_content(out.getvalue())
    _chapters.novel = novel
    return [(c["chapterTitle"], [str(p) for p in c["content"]]) for c in chapters]


def _part(n):
    return f'<h2 id="c{n}">Head {n}</h2><p>{PROSE} {n}.</p>'


def _text(n):
    return [f"Head {n}", f"{PROSE} {n}."]


# ── Words ────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("html,want", [
    ("<p>He spoke to\n<i>Mina</i>\nabout <b>very</b>\n<i>old</i> things.</p>", ["He spoke to Mina about very old things."]),
    ("<p><i>Line one<br/>Line two</i></p>", ["Line one", "Line two"]),
    ("<h2><a>CHAPTER I.<br/>The Boy</a></h2>", ["CHAPTER I.", "The Boy"]),
    ("<div><table><tr><td>Mr. Darcy</td><td>Owner</td></tr>\n<tr><td>Jane</td><td>Guest</td></tr></table></div>",
     ["Mr. Darcy Owner", "Jane Guest"]),
    ("<div><center><p>First.</p><p>Second.</p></center></div>", ["First.", "Second."]),
    ("<div><dl><dt>Term</dt><dd>Meaning</dd></dl></div>", ["Term", "Meaning"]),
    ("<p>Before<?page 3?><!-- 3 --> after.</p>", ["Before after."]),
    ("Bare <i>text</i> in the body.", ["Bare text in the body."]),
])
def test_words_and_paragraphs_do_not_run_together(html, want):
    assert _chapters([("a.html", html + f"<p>{PROSE}.</p>")], [("A", "a.html")]) == [("A", [*want, f"{PROSE}."])]


# ── Which text belongs to which entry ────────────────────────────────────────

def test_a_part_and_its_first_chapter_at_the_same_place_give_the_text_once():
    files = [("a.html", _part(1)), ("b.html", _part(2))]
    toc = [("Part One", "a.html", [("One", "a.html"), ("Two", "b.html")])]
    assert _chapters(files, toc) == [("One", _text(1)), ("Two", _text(2))]


def test_a_part_stops_at_the_first_chapter_in_its_file():
    files = [("a.html", f"<p>Intro. {PROSE}.</p>" + _part(1) + _part(2))]
    toc = [("Part One", "a.html", [("One", "a.html#c1"), ("Two", "a.html#c2")])]
    assert _chapters(files, toc) == [("Part One", [f"Intro. {PROSE}."]), ("One", _text(1)), ("Two", _text(2))]


def test_an_anchor_the_file_does_not_have_repeats_nothing():
    files = [("a.html", _part(1) + _part(2)), ("b.html", _part(3))]
    assert _chapters(files, [("One", "a.html#gone"), ("Two", "a.html#c2"), ("Three", "b.html#gone")]) == [
        ("One", _text(1)), ("Two", _text(2)), ("Three", _text(3))]
    assert _chapters(files, [("One", "a.html#c1"), ("Two", "a.html#gone"), ("Three", "b.html")]) == [
        ("One", _text(1) + _text(2)), ("Three", _text(3))]


def test_chapters_spread_over_wrappers():
    files = [("a.html", f"<div>{_part(1)}{_part(2)}</div><div><p>End of two.</p>{_part(3)}</div>"),
             ("b.html", f'<div><a id="c4"/><h2>Head 4</h2><p>{PROSE} 4.</p><a id="c5"/><h2>Head 5</h2><p>{PROSE} 5.</p></div>')]
    toc = [(str(n), f"{'a' if n < 4 else 'b'}.html#c{n}") for n in range(1, 6)]
    assert _chapters(files, toc) == [("1", _text(1)), ("2", _text(2) + ["End of two."]),
                                     ("3", _text(3)), ("4", _text(4)), ("5", _text(5))]


def test_anchors_inside_header_tags_still_mark_the_chapters():
    page = "".join(f'<section><header><h2 id="c{n}">Head {n}</h2></header><p>{PROSE} {n}.</p></section>' for n in (1, 2))
    assert _chapters([("a.html", page)], [("One", "a.html#c1"), ("Two", "a.html#c2")]) == [
        ("One", [f"{PROSE} 1."]), ("Two", [f"{PROSE} 2."])]


def test_every_word_once_and_in_order_whatever_the_nesting():
    """Random pages: from the first anchor on, each word comes out exactly once."""
    for seed in range(25):
        rng, words, anchors = random.Random(seed), iter(range(10**6)), []

        def text():
            a, b, c = (f"w{next(words)}{'y' * 30}" for _ in range(3))
            return rng.choice([f"{a} <i>{b}</i>\n{c}", f"{a}\n<b>{b}</b> {c}", f"<span>{a}<br/>{b}</span> {c}"])

        def blocks(depth):
            out = ""
            for _ in range(rng.randint(2, 5)):
                if rng.random() < 0.25:
                    i = f"c{len(anchors)}"
                    anchors.append(i)
                    out += rng.choice([f'<h2 id="{i}">{text()}</h2>', f'<p><a id="{i}"></a></p><h2>{text()}</h2>',
                                       f'<a id="{i}"></a><h2>{text()}</h2>', f'<h2><a id="{i}">{text()}</a></h2>'])
                kind = rng.choice(["div", "section", "p", "p", "table"]) if depth else "p"
                out += {"p": lambda: f"<p>{text()}</p>",
                        "table": lambda: f"<table><tr><td>{text()}</td><td>{text()}</td></tr></table>",
                        }.get(kind, lambda: f"<{kind}>{blocks(depth - 1)}</{kind}>")()
            return out

        files, toc = [], []
        for f in range(rng.randint(1, 4)):
            before = len(anchors)
            files.append((f"f{f}.html", blocks(3)))
            toc += [(a, f"f{f}.html#{a}") for a in anchors[before:]]
        if not toc:
            continue
        got = [w for _, paras in _chapters(files, toc) for p in paras for w in p.split()]
        everything = re.findall(r"w\d+y+", " ".join(html for _, html in files))
        assert got and got == everything[everything.index(got[0]):], seed


# ── Finding the files ────────────────────────────────────────────────────────

def test_a_file_name_that_ends_like_another():
    files = [("11.html", _part(11)), ("1.html", _part(1))]
    assert _chapters(files, [("One", "1.html"), ("Eleven", "11.html")]) == [("One", _text(1)), ("Eleven", _text(11))]


@pytest.mark.parametrize("names,hrefs,ncx", [
    (["ch%2010.html", "ch%202.html"], ["ch%2010.html", "ch%202.html"], "toc.ncx"),
    (["Text/10.html", "Text/2.html"], ["../Text/10.html", "../Text/2.html"], "nav/toc.ncx"),
])
def test_the_toc_is_used_however_it_writes_file_names(names, hrefs, ncx):
    got = _chapters([(names[0], _part(1)), (names[1], _part(2))], [("One", hrefs[0]), ("Two", hrefs[1])], ncx=ncx)
    assert got == [("One", _text(1)), ("Two", _text(2))]


def test_pages_marked_as_plain_html_are_read():
    files = [("a.html", _part(1)), ("b.html", _part(2))]
    assert _chapters(files, [("One", "a.html"), ("Two", "b.html")], media_type="text/html") == [
        ("One", _text(1)), ("Two", _text(2))]


@pytest.mark.parametrize("toc", [None, []])
def test_without_a_toc_the_books_own_order_counts(toc):
    files = [("cover.html", _part(0)), ("title-page.html", _part(0)), ("ch9.html", _part(9)),
             ("ch10.html", _part(10)), ("discovery.html", _part(11))]   # not a "cover"
    assert _chapters(files, toc) == [("Head 9", _text(9)), ("Head 10", _text(10)), ("Head 11", _text(11))]


def test_blank_title_author_and_entry_name():
    got = _chapters([("a.html", _part(1)), ("b.html", _part(2))], [("", "a.html"), ("Two", "b.html")], title="", author=" ")
    assert got == [("Head 1", _text(1)), ("Two", _text(2))]
    assert (_chapters.novel.title, _chapters.novel.author) == ("Unknown Title", "Unknown Author")
