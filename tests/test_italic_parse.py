"""The parser marks wholly italic paragraphs (epigraphs, letters, journals)
and store_novel saves their indexes next to the chapter."""
import json
import threading

from bs4 import BeautifulSoup

from app.services import epub_parser
from app.services.epub_parser import extract_content_from_soup
from app.services.novel_store import italic_indexes


def _parse(html, italic=(), normal=()):
    epub_parser._STYLE.italic, epub_parser._STYLE.normal = set(italic), set(normal)
    try:
        return extract_content_from_soup(BeautifulSoup(f"<body>{html}</body>", "html.parser"))
    finally:
        epub_parser._STYLE.italic, epub_parser._STYLE.normal = set(), set()


def test_wholly_italic_paragraphs_are_marked():
    paras = _parse(
        '<blockquote><p class="first"><em><span>Apparently, the next stage of my quest '
        'will take us up into the highlands of Terris.</span></em></p></blockquote>'
        '<p>Kelsier leaned forward. “You are even <em>more</em> powerful.”</p>'
        '<p>“<i>Run</i>,” </p>'
        '<p class="epigraph">The Lord Ruler is God.</p>'
        '<p style="font-style: italic">Dear Lucy,</p>'
        '<p class="epigraph"><span class="upright">Not italic.</span></p>',
        italic={"epigraph"}, normal={"upright"})
    assert [p.italic for p in paras] == [True, False, True, True, True, False]
    assert paras[0].startswith("Apparently, the next stage")
    assert json.loads(italic_indexes(paras)) == [0, 2, 3, 4]


def test_css_classes_that_italicise():
    class Item:
        def __init__(self, css):
            self.css = css

        def get_content(self):
            return self.css.encode()

    class Book:
        def get_items_of_type(self, _):
            return [Item("/* x */ p.epi, .letter em { font-style: italic }\n"
                         ".calibre3 { font-style: oblique; }\n.norm { font-style: normal }\n"
                         ".bold { font-weight: bold }")]

    italic, normal = epub_parser._font_style_classes(Book())
    assert italic == {"epi", "calibre3"} and normal == {"norm"}


def test_plain_strings_have_no_italics():
    assert json.loads(italic_indexes(["plain", "text"])) == []
    assert isinstance(epub_parser._STYLE, threading.local)
