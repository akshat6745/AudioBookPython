"""Build chapters.jsonl for the Qwen 4 vs Qwen 3 comparison from the free
Project Gutenberg EPUBs on disk, with the production parser. No D1/R2 reads.

Picks a run of consecutive chapters from the middle of each book (none of the
earlier eval runs went past chapter 21), so the known cast carries forward
inside a book the way production does.

    python make_chapters.py OUT_DIR [--books 10] [--per-book 4] [--list]

Writes OUT_DIR/chapters.jsonl rows {book, title, chapter, chapter_title,
paragraphs, italic}, the same shape as export_cloud_chapters.py.
"""
import argparse
import glob
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, ROOT)

from app.services.epub_parser import parse_epub_content  # noqa: E402
from app.services.novel_store import generate_slug  # noqa: E402

GUTENBERG = os.path.join(ROOT, "downloads", "gutenberg")
MIN_WORDS = 800      # skip short/structural chapters when choosing the window
MIN_CHAPTERS = 12    # books shorter than this have no real "middle"


def load(path):
    novel, chapters, _, _ = parse_epub_content(open(path, "rb").read())
    return novel.title, chapters


def pick_window(chapters, n):
    """n consecutive story-sized chapters starting at the middle of the book."""
    words = [sum(len(p.split()) for p in c["content"]) for c in chapters]
    mid = len(chapters) // 2
    for start in list(range(mid, len(chapters) - n + 1)) + list(range(mid - 1, -1, -1)):
        if all(w >= MIN_WORDS for w in words[start:start + n]):
            return start
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--books", type=int, default=10)
    ap.add_argument("--per-book", type=int, default=4)
    ap.add_argument("--list", action="store_true", help="only list books and chapter counts")
    a = ap.parse_args()

    rows, used = [], []
    for path in sorted(glob.glob(os.path.join(GUTENBERG, "*.epub"))):
        title, chapters = load(path)
        slug = generate_slug(title)
        start = pick_window(chapters, a.per_book) if len(chapters) >= MIN_CHAPTERS else None
        print(f"{os.path.basename(path):14} {slug[:40]:40} {len(chapters):4} ch  "
              f"window={'-' if start is None else chapters[start]['chapterNumber']}", flush=True)
        if a.list or start is None or len(used) >= a.books:
            continue
        used.append(slug)
        for c in chapters[start:start + a.per_book]:
            paras = c["content"]
            rows.append({"book": slug, "title": title, "chapter": c["chapterNumber"],
                         "chapter_title": c["chapterTitle"] or f"Chapter {c['chapterNumber']}",
                         "paragraphs": [str(p) for p in paras],
                         "italic": [i for i, p in enumerate(paras) if getattr(p, "italic", False)]})
    if a.list:
        return
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "chapters.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    words = sum(len(p.split()) for r in rows for p in r["paragraphs"])
    print(f"wrote {len(rows)} chapters from {len(used)} books, {words} words", flush=True)


if __name__ == "__main__":
    main()
