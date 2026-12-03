"""Chapter boundaries found from TOC anchors (Gutenberg layouts that lost
text in production copies)."""
from types import SimpleNamespace

from bs4 import BeautifulSoup

from app.services.epub_parser import _lead_in_of_next_file, extract_content_from_soup


def test_chapter_div_holding_the_next_entrys_anchor_keeps_its_text():
    """Great Expectations ch. XIX: the chapter <div> carries the chapter's id
    and ends with the "END OF THE FIRST STAGE" heading, the next TOC entry."""
    soup = BeautifulSoup(
        '<body><div class="chapter" id="c19"><h2>Chapter XIX.</h2>'
        '<p>Morning made a considerable difference.</p><p>The mists had risen.</p>'
        '<h4 id="end1">THIS IS THE END OF THE FIRST STAGE.</h4></div></body>', "html.parser")
    assert extract_content_from_soup(soup, "c19", "end1") == [
        "Chapter XIX.", "Morning made a considerable difference.", "The mists had risen."]


def test_text_before_the_next_chapters_anchor_ends_the_previous_chapter():
    """Moby-Dick: a file opens with the end of chapter 16, then chapter 17's anchor."""
    files = [
        SimpleNamespace(file_name="f3.html",
                        content=b'<body><h2 id="c16">CHAPTER 16.</h2><p>Peleg spoke.</p></body>'),
        SimpleNamespace(file_name="f4.html",
                        content=b'<body><p>"Come hither to me," said Peleg.</p><p>I walked away.</p>'
                                b'<p><a id="c17"></a></p><h2>CHAPTER 17.</h2><p>Ramadan.</p></body>'),
    ]
    entries = [SimpleNamespace(href="f3.html#c16"), SimpleNamespace(href="f4.html#c17")]
    starts = [0, 1]
    assert _lead_in_of_next_file(files, starts, entries, 0) == [
        '"Come hither to me," said Peleg.', "I walked away."]
    assert _lead_in_of_next_file(files, starts, entries, 1) == []   # last entry


def test_no_lead_in_when_the_next_chapter_starts_its_file():
    files = [SimpleNamespace(file_name="a.html", content=b"<body><p>One.</p></body>"),
             SimpleNamespace(file_name="b.html",
                             content=b'<body><div id="c2"><h2>Two</h2><p>Text.</p></div></body>')]
    entries = [SimpleNamespace(href="a.html"), SimpleNamespace(href="b.html#c2")]
    assert _lead_in_of_next_file(files, [0, 1], entries, 0) == []
