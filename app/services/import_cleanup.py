"""Tidy a parsed book before it is stored for the first time.

- A "Contents" page is not a chapter: it is dropped and the rest renumbered.
- A chapter that opens by repeating its own title loses that repeat (the apps
  already read the title out).

Both change chapter numbers or paragraph indexes, which reading progress, saved
passages and the AI tables point at. So this is only for new books: one that is
already stored keeps its numbering (see store_novel and reupload_novels.py).
When unsure, keep the text.
"""

import re
import unicodedata

_CONTENTS_TITLE = re.compile(r"(the |table of |list of )?contents( page)?")
# "Chapter IV", "Part 2", "BOOK THE FIRST"
_LABEL = re.compile(
    r"(chapter|part|book|volume|act|scene|letter|stave|section) (the )?(\d+|[ivxlcdm]+|"
    r"one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|last)\b"
)
_ENTRY_NUMBER = re.compile(r"\s*(\d+|[ivxlcdm]+)\s*[.:)]", re.I)
_PAGE_NUMBER = re.compile(r"\s\d+\s*$")
_ENTRY_WORDS = 60     # the longest numbered line still taken for a list entry
_OTHER_WORDS = 20     # words on a contents page that are not part of the list
_TITLE_SHARE = 0.7    # of a line's words found in the chapter titles


def _words(text: str) -> list[str]:
    """Lower-case words without punctuation; combining marks (Hindi) stay."""
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"['\u2019]", "", text)
    return "".join(c if unicodedata.category(c)[0] in "LMN" else " " for c in text).split()


def _is_contents_page(chapter: dict, title_words: set[str]) -> bool:
    """Titled "Contents" and holding nothing but the list: a TOC entry can also
    take in the pages after it, and those may be story."""
    if not _CONTENTS_TITLE.fullmatch(" ".join(_words(chapter.get("chapterTitle") or ""))):
        return False
    other = 0
    for para in chapter["content"]:
        words = _words(para)
        if len(words) <= _ENTRY_WORDS and (
            _LABEL.match(" ".join(words)) or _ENTRY_NUMBER.match(para) or _PAGE_NUMBER.search(para)
        ):
            continue
        known = sum(w in title_words or w.isdigit() for w in words)
        if known < _TITLE_SHARE * len(words):
            other += len(words)
    return other <= _OTHER_WORDS


def _is_label(words: list[str]) -> bool:
    """"Chapter IV", or just the number."""
    text = " ".join(words)
    return bool(_LABEL.fullmatch(text) or re.fullmatch(r"\d+|[ivxlcdm]+", text))


def _repeat_length(title: list[str], content: list) -> int:
    """How many paragraphs from the start of `content` spell out the title,
    or its "Chapter IV" part."""
    whole, said = "".join(title), ""
    for n, para in enumerate(content, start=1):
        words = _words(para)
        said += "".join(words)
        if said and said == whole:
            return n
        if not whole.startswith(said):
            break
    first = _words(content[0]) if content else []
    if first and title[:len(first)] == first and _is_label(first):
        return 1
    return 0


def _without_repeated_title(title: str, content: list) -> list:
    words = _words(title)
    if not words:
        return content
    # "Chapter One" / "The Boy": a label the title lacks stays, the title goes.
    skip = 1 if content and _is_label(_words(content[0])) else 0
    for start in dict.fromkeys((0, skip)):
        n = _repeat_length(words, content[start:])
        if n:
            rest = content[:start] + content[start + n:]
            return rest if any(p.strip() for p in rest[start:]) else content
    return content


def tidy_chapters(chapters: list[dict]) -> list[dict]:
    """The chapters to store for a new book. The input is not changed."""
    title_words = {
        w for c in chapters for w in _words(c.get("chapterTitle") or "")
    } | {"contents", "table", "of", "chapter", "page"}
    kept = [c for c in chapters if not _is_contents_page(c, title_words)] or chapters
    return [
        {**c, "chapterNumber": n,
         "content": _without_repeated_title(c.get("chapterTitle") or "", c["content"])}
        for n, c in enumerate(kept, start=1)
    ]
