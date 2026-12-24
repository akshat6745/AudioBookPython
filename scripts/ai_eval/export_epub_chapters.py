"""Export local EPUBs to chapters.jsonl for the model eval (no production access).

Uses the same parser as uploads. Paragraph indexes match books stored before
app/services/import_cleanup.py existed; a newer upload also loses its "Contents"
page and repeated headings, so export that one from where it is stored
(export_cloud_chapters.py, export_local_chapters.py). One line per chapter: {book, title, chapter, chapter_title, paragraphs}.

    PYTHONPATH=. python scripts/ai_eval/export_epub_chapters.py OUT.jsonl a.epub b.epub
"""
import json
import re
import sys

from app.services.epub_parser import parse_epub_content
from app.services.novel_store import italic_indexes


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:40]


def main(out: str, paths: list[str]) -> None:
    with open(out, "w", encoding="utf-8") as f:
        for path in paths:
            novel, chapters, _, _ = parse_epub_content(open(path, "rb").read())
            book = slug(novel.title)
            n = 0
            for c in chapters:
                paras = [p for p in c["content"] if p and p.strip()]
                if not paras:
                    continue
                f.write(json.dumps({
                    "book": book, "title": novel.title,
                    "chapter": c["chapterNumber"], "chapter_title": c["chapterTitle"],
                    # As novel_store stores them: stripped text, and the
                    # wholly italic paragraphs (marked in the prompts).
                    "paragraphs": [p.strip() for p in paras],
                    "italic": json.loads(italic_indexes(paras)),
                }, ensure_ascii=False) + "\n")
                n += 1
            print(f"{book}: {n} chapters")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
