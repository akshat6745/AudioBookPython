"""Chapter titles written as plain paragraphs, in books without headings."""

import pytest
from bs4 import BeautifulSoup

from app.services.epub_parser import extract_chapter_title


@pytest.mark.parametrize("first, title", [
    ("Chapter 3 The Storm", "Chapter 3 The Storm"),
    ("Prologue", "Prologue"),
    ("PART TWO", "PART TWO"),
    ("Partly cloudy, he thought.", ""),
    ("Part of him knew the way.", ""),
    ("Chapter and verse, " + "she told them all of it, " * 6, ""),
])
def test_a_title_in_a_paragraph_is_found(first, title):
    soup = BeautifulSoup(f"<body><p>{first}</p><p>It rained.</p></body>", "html.parser")
    assert extract_chapter_title(soup) == title
