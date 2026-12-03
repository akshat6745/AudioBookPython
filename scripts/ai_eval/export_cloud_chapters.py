"""Export chapters exactly as stored in Cloudflare to chapters.jsonl, for an
analysis run whose results import 1:1 (speaker and section paragraph indexes
match what the app serves). Read-only: D1 SELECTs and R2 GETs.

    PYTHONPATH=. python scripts/ai_eval/export_cloud_chapters.py OUT.jsonl \
        the-final-empire:1-20 dreadgod-cradle-book-11:1,3,8-9

Run from the repo root (credentials come from the real .env). One line per
chapter: {book, title, chapter, chapter_title, paragraphs}. Prints the word
count per book so the GPU run can be sized.
"""
import asyncio
import json
import sys

from app.core.d1_client import get_d1_client
from app.services.cloudflare_service import get_chapter_paragraphs


def parse_spec(spec: str) -> tuple[str, list[int]]:
    """'slug:1-20' or 'slug:1,3,8-9' -> (slug, chapter numbers)."""
    slug, _, rng = spec.partition(":")
    nums: list[int] = []
    for piece in (rng or "1-100000").split(","):
        lo, _, hi = piece.partition("-")
        nums += list(range(int(lo), int(hi or lo) + 1))
    return slug, sorted(set(nums))


async def export(out: str, specs: list[str]) -> None:
    d1 = get_d1_client()
    with open(out, "w", encoding="utf-8") as f:
        for spec in specs:
            slug, nums = parse_spec(spec)
            lo, hi = nums[0], nums[-1]
            novel = await d1.query("SELECT id, title FROM novels WHERE id = ?", [slug])
            if not novel:
                sys.exit(f"no novel {slug!r}")
            rows = await d1.query(
                "SELECT chapter_number, title, r2_content_path, italic_paragraphs FROM chapters WHERE novel_id = ? "
                "AND chapter_number BETWEEN ? AND ? ORDER BY chapter_number", [slug, lo, hi])
            words = 0
            rows = [r for r in rows if r["chapter_number"] in set(nums)]
            for r in rows:
                paras = list(await asyncio.to_thread(get_chapter_paragraphs, r["r2_content_path"]))
                words += sum(len(p.split()) for p in paras)
                f.write(json.dumps({
                    "book": slug, "title": novel[0]["title"], "chapter": r["chapter_number"],
                    "chapter_title": r.get("title") or f"Chapter {r['chapter_number']}",
                    "paragraphs": paras,
                    "italic": json.loads(r.get("italic_paragraphs") or "[]"),
                }, ensure_ascii=False) + "\n")
            print(f"{slug}: {len(rows)} chapters, {words:,} words")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    asyncio.run(export(sys.argv[1], sys.argv[2:]))
