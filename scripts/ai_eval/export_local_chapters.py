"""Export chapters from the local snapshot (local/dev.sqlite + local/r2) to
chapters.jsonl. No network: reads the gzip files on disk directly, split into
paragraphs exactly as cloudflare_service.get_chapter_paragraphs does.

    python3 scripts/ai_eval/export_local_chapters.py OUT.jsonl way-of-kings:1-22
"""
import gzip
import json
import os
import sqlite3
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
DB = os.path.join(ROOT, "local", "dev.sqlite")
R2 = os.path.join(ROOT, "local", "r2", "local")


def parse_spec(spec: str) -> tuple[str, list[int]]:
    slug, _, rng = spec.partition(":")
    nums: list[int] = []
    for piece in (rng or "1-100000").split(","):
        lo, _, hi = piece.partition("-")
        nums += list(range(int(lo), int(hi or lo) + 1))
    return slug, sorted(set(nums))


def paragraphs(raw: bytes) -> list[str]:
    try:
        text = gzip.decompress(raw).decode("utf-8")
    except (gzip.BadGzipFile, OSError):
        text = raw.decode("utf-8")
    return [p.strip() for p in text.split("\n\n") if p.strip()]


def main(out: str, specs: list[str]) -> None:
    db = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    cols = {r[1] for r in db.execute("PRAGMA table_info(chapters)")}
    with open(out, "w", encoding="utf-8") as f:
        for spec in specs:
            slug, nums = parse_spec(spec)
            title = (db.execute("SELECT title FROM novels WHERE id = ?", [slug]).fetchone()
                     or [slug])[0]
            words = 0
            for n in nums:
                row = db.execute("SELECT * FROM chapters WHERE novel_id = ? AND chapter_number = ?",
                                 [slug, n]).fetchone()
                if not row:
                    continue
                paras = paragraphs(open(os.path.join(R2, row["r2_content_path"]), "rb").read())
                italic = json.loads(row["italic_paragraphs"] or "[]") \
                    if "italic_paragraphs" in cols else []
                words += sum(len(p.split()) for p in paras)
                f.write(json.dumps({"book": slug, "title": title, "chapter": n,
                                    "chapter_title": row["title"] or "", "paragraphs": paras,
                                    "italic": italic}, ensure_ascii=False) + "\n")
            print(f"{slug}: {len(nums)} chapters asked, {words} words")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
