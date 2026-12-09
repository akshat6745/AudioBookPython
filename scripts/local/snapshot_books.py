"""One-off local snapshot of some books, so tests never read production D1.

    PYTHONPATH=. python scripts/local/snapshot_books.py OUT_DIR slug:last_chapter ...

Reads production once: one D1 query for the novels, one for their chapters,
and each chapter's text from R2 (once). Writes OUT_DIR/dev.sqlite (local D1
schema) and OUT_DIR/r2/ in the layout LOCAL_DATA_DIR mode reads. Then run
tests with LOCAL_DATA_DIR=OUT_DIR (and AI_DB_PATH for the AI tables).
Production D1 is for the live app only (2026-12-06: test reads took the
library over its daily limits).
"""
import asyncio
import sqlite3
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(".env")


async def main(out: str, specs: list[str]) -> None:
    from app.core.d1_client import get_d1_client
    from app.core.local_d1 import apply_schema
    from app.services.cloudflare_service import _r2_bucket, _r2_client
    from app.services.local_r2 import LocalR2

    wanted = {s.partition(":")[0]: int(s.partition(":")[2] or 10**6) for s in specs}
    d1 = get_d1_client()
    marks = ", ".join(["?"] * len(wanted))
    novels = await d1.query(f"SELECT * FROM novels WHERE id IN ({marks})", list(wanted))
    chapters = await d1.query(
        f"SELECT * FROM chapters WHERE novel_id IN ({marks}) ORDER BY novel_id, chapter_number",
        list(wanted))
    chapters = [c for c in chapters if c["chapter_number"] <= wanted[c["novel_id"]]]
    await d1.close()

    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(out_dir / "dev.sqlite")
    apply_schema(db)
    for table, rows in (("novels", novels), ("chapters", chapters)):
        cols = [c[1] for c in db.execute(f"PRAGMA table_info({table})")]
        for r in rows:
            keep = {k: v for k, v in r.items() if k in cols}
            db.execute(f"INSERT OR REPLACE INTO {table} ({', '.join(keep)}) "
                       f"VALUES ({', '.join('?' * len(keep))})", list(keep.values()))
    db.commit()

    prod, local = _r2_client(), LocalR2(out_dir / "r2")
    bucket = _r2_bucket()

    def copy(key: str) -> None:
        body = prod.get_object(Bucket=bucket, Key=key)["Body"].read()
        local.put_object(Bucket="local", Key=key, Body=body)

    await asyncio.gather(*(asyncio.to_thread(copy, c["r2_content_path"]) for c in chapters))
    print(f"{len(novels)} novels, {len(chapters)} chapters -> {out_dir.resolve()}")
    missing = set(wanted) - {n["id"] for n in novels}
    if missing:
        print("not found:", ", ".join(sorted(missing)))


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1], sys.argv[2:]))
