"""Merge exported analysis from R2 into the live AI database. Runs on the server:

    sudo docker compose -f docker-compose.prod.yml exec api \\
        python scripts/ai_db/merge_ai_db.py KEY --book the-final-empire            # dry run
        ... --apply                                                                 # writes

KEY is what export_ai_db.py printed. The download is checked (SHA-256, SQLite
integrity) before the live file is opened; each book is one transaction. Books
missing in production and chapters whose text differs are skipped and listed.
Only the analysis tables and what is derived from them change: question quotas
and spending are never touched. Exit code 0 = everything asked for was merged
(or would be); skipped chapters are listed but don't fail the run.
"""
from __future__ import annotations

import argparse
import asyncio
import os
import sqlite3
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.services.ai import db_transfer as transfer  # noqa: E402


def describe(plan: transfer.BookPlan) -> str:
    if not plan.in_production:
        return f"{plan.novel_id}: SKIPPED, not in production"
    n = len(plan.rows["chapter_insights"])
    text = (f"{plan.novel_id}: {n} of {plan.chapters_in_production} chapters, "
            f"{len(plan.rows['story_nodes'])} story summaries, "
            f"{len(plan.rows['character_timeline'])} character timelines")
    why = defaultdict(list)
    for chapter, reason in plan.skipped.items():
        why[reason].append(chapter)
    for reason, chapters in why.items():
        text += f"\n  skipped, {reason}: {', '.join(map(str, chapters))}"
    return text if n else text + "\n  SKIPPED, nothing to merge"


async def run(key: str, books: list[str] | None, apply: bool, *, r2, bucket: str, d1,
              read_paragraphs, live_path: str) -> int:
    from app.core.local_d1 import LocalD1Client
    from app.services.ai.insights import forget_novel
    with tempfile.TemporaryDirectory(prefix="ai-merge-") as tmp:
        path = os.path.join(tmp, "export.sqlite")
        try:
            transfer.download(r2, bucket, key, path)
            export = transfer.open_export(path)
        except transfer.TransferError as e:
            print(f"ABORTED, live database unchanged: {e}")
            return 1
        try:
            available = transfer.books_in(export)
            wanted = books or available
            failed = [b for b in wanted if b not in available]
            for b in failed:
                print(f"{b}: SKIPPED, not in this file")
            # Every read from production happens before the first write.
            try:
                plans = [await transfer.plan_book(export, d1, b, read_paragraphs)
                         for b in wanted if b in available]
            except Exception as e:  # noqa: BLE001
                print(f"ABORTED, live database unchanged: can't read production: {type(e).__name__}: {e}")
                return 1
        finally:
            export.close()
    ready = [p for p in plans if p.mergeable]
    for p in plans:
        print(describe(p))
    if books:
        failed += [p.novel_id for p in plans if not p.mergeable]
    if not apply:
        print("dry run: nothing written (add --apply)")
        return 1 if failed or not ready else 0
    if not ready:
        print("nothing to merge: live database unchanged")
        return 1
    try:
        client = LocalD1Client(live_path)
    except (OSError, sqlite3.Error) as e:
        print(f"ABORTED: can't open the live database: {type(e).__name__}: {e}")
        return 1
    try:
        client.db.isolation_level = None  # merge_book controls the transaction
        for p in ready:
            try:
                transfer.merge_book(client.db, p)
            except sqlite3.Error as e:
                failed.append(p.novel_id)
                print(f"{p.novel_id}: FAILED, rolled back: {e}")
                continue
            # Deleted in the app since it was checked: don't leave its rows behind.
            if not await d1.query("SELECT id FROM novels WHERE id = ?", [p.novel_id]):
                await forget_novel(client, p.novel_id)
                print(f"{p.novel_id}: deleted from production meanwhile, removed again")
                continue
            total = client.rows("SELECT COUNT(*) AS n FROM chapter_insights WHERE novel_id = ?",
                                [p.novel_id])[0]["n"]
            print(f"{p.novel_id}: MERGED, {total} chapters in the live database")
    finally:
        await client.close()
    return 1 if failed or not ready else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("key")
    ap.add_argument("--book", action="append", help="only this novel id (repeatable)")
    ap.add_argument("--apply", action="store_true", help="write (default: dry run)")
    a = ap.parse_args()
    from app.core.d1_client import get_d1_client
    from app.core.settings import settings
    from app.services.cloudflare_service import _r2_bucket, _r2_client, get_chapter_paragraphs
    if not settings.AI_DB_PATH:
        print("ABORTED: AI_DB_PATH is not set, so the API isn't using a database file")
        return 1
    return asyncio.run(run(a.key, a.book, a.apply, r2=_r2_client(), bucket=_r2_bucket(),
                           d1=get_d1_client(), read_paragraphs=get_chapter_paragraphs,
                           live_path=settings.AI_DB_PATH))


if __name__ == "__main__":
    sys.exit(main())
