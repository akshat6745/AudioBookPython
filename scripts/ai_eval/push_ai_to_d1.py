"""Copy finished analysis of chosen books from local/ai.sqlite to production D1.

    PYTHONPATH=. python scripts/ai_eval/push_ai_to_d1.py NOVEL_ID [NOVEL_ID ...]           # dry run
    PYTHONPATH=. python scripts/ai_eval/push_ai_to_d1.py NOVEL_ID [NOVEL_ID ...] --apply   # writes

local/ai.sqlite must come from import_insights.py in AI_DB_PATH mode, which
matches each chapter against production's own text (speakers are paragraph
indexes). A book is refused if production doesn't have it, or if one of its
chapters changed after it was analysed. Writes only the AI tables below, one
row per key (reruns replace), then reads the counts back.
Run from the repo root so .env supplies the Cloudflare credentials.
"""
from __future__ import annotations

import argparse
import asyncio
import sqlite3

TABLES = ("chapter_insights", "story_nodes", "character_timeline")
MAX_PARAMS = 100  # D1's limit on bound parameters per statement


def insert_batches(table: str, rows: list[dict]):
    """-> (sql, params) statements that each stay under D1's parameter limit."""
    if not rows:
        return
    cols = list(rows[0])
    per = MAX_PARAMS // len(cols)
    for i in range(0, len(rows), per):
        part = rows[i:i + per]
        marks = ", ".join(["(" + ", ".join("?" * len(cols)) + ")"] * len(part))
        yield (f"INSERT OR REPLACE INTO {table} ({', '.join(cols)}) VALUES {marks}",
               [r[c] for r in part for c in cols])


async def push(local: sqlite3.Connection, d1, novel_id: str, apply: bool) -> bool:
    rows = {t: [dict(r) for r in local.execute(f"SELECT * FROM {t} WHERE novel_id = ?", [novel_id])]
            for t in TABLES}
    insights = rows["chapter_insights"]
    if not insights:
        print(f"{novel_id}: no local analysis, skipped")
        return False
    stored = {int(r["chapter_number"]): r["updated_at"] or "" for r in await d1.query(
        "SELECT chapter_number, updated_at FROM chapters WHERE novel_id = ?", [novel_id])}
    missing = [r["chapter_number"] for r in insights if r["chapter_number"] not in stored]
    # Same "YYYY-MM-DD HH:MM:SS" UTC text on both sides (datetime('now')).
    changed = [r["chapter_number"] for r in insights
               if stored.get(r["chapter_number"], "") > (r["created_at"] or "")]
    if missing or changed:
        print(f"{novel_id}: REFUSED, not in production {missing[:10]}, changed since analysis {changed[:10]}")
        return False
    counts = ", ".join(f"{t} {len(rows[t])}" for t in TABLES)
    print(f"{novel_id}: {len(insights)} of {len(stored)} chapters analysed; rows: {counts}")
    if not apply:
        return True
    for t in TABLES:
        for sql, params in insert_batches(t, rows[t]):
            await d1.execute(sql, params)
    ok = True
    for t in TABLES:
        n = (await d1.query(f"SELECT COUNT(*) AS n FROM {t} WHERE novel_id = ?", [novel_id]))[0]["n"]
        ok = ok and n >= len(rows[t])
        print(f"  production {t}: {n} rows")
    print("  OK" if ok else "  MISMATCH: rerun")
    return ok


async def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("novels", nargs="+")
    ap.add_argument("--db", default="local/ai.sqlite")
    ap.add_argument("--apply", action="store_true", help="write to production (default: dry run)")
    a = ap.parse_args()
    from app.core.d1_client import D1Client
    local = sqlite3.connect(f"file:{a.db}?mode=ro", uri=True)
    local.row_factory = sqlite3.Row
    d1 = D1Client()
    results = [await push(local, d1, n, a.apply) for n in a.novels]
    if not a.apply:
        print("dry run: nothing written (add --apply)")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
