"""Build a clean SQLite file of finished analysis and upload it for the server.

    PYTHONPATH=. python scripts/ai_db/export_ai_db.py                 # build and check only
    PYTHONPATH=. python scripts/ai_db/export_ai_db.py --upload        # and put it in R2 (private)

Reads local/ai.sqlite; the file gets chapter_insights, story_nodes and
character_timeline, nothing else. A chapter goes in only when the text its run
analysed (downloads/ai_eval/<run>/chapters.jsonl) is exactly what production
stores now; its hash goes with it, and the server checks it again when merging.
Reads production (chapter list and text), never writes to it.
"""
from __future__ import annotations

import argparse
import asyncio
import glob
import json
import os
import re
import sqlite3
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from app.services.ai.db_transfer import (COLUMNS, HASH_COLUMN, RANGE_TABLES, download, file_sha256,
                                         object_key, open_export, text_digest)

MAX_LEADING = 4  # the importer allows a few title paragraphs before the analysed text


class Runs:
    """The text each analysis run worked from, loaded when first needed."""

    def __init__(self, folders: list[str], named: dict[str, str] | None = None):
        self.paths: dict[str, list[str]] = defaultdict(list)
        for f in folders:  # two runs of one book can have folders of the same name
            for p in glob.glob(f"{f}/**/chapters.jsonl", recursive=True):
                self.paths[os.path.basename(os.path.dirname(p))].append(p)
        self.paths.update({name: [p] for name, p in (named or {}).items()})
        self.loaded: dict[str, dict[str, list]] = {}

    def analysed(self, model: str, stored) -> bool | None:
        """Did this run analyse exactly this text? None: its files aren't here."""
        name = re.search(r"\(([^()]*)\)$", model)
        if not name or name.group(1) not in self.paths:
            return None
        run = name.group(1)
        if run not in self.loaded:
            texts = defaultdict(list)
            for path in self.paths[run]:
                for line in open(path, encoding="utf-8"):
                    clean = [p.strip() for p in json.loads(line)["paragraphs"] if p and p.strip()]
                    if clean:
                        texts[clean[0]].append(clean)
            self.loaded[run] = texts
        stored = list(stored)
        return any(stored[i:i + len(t)] == t for i in range(min(MAX_LEADING, len(stored)))
                   for t in self.loaded[run].get(stored[i], []))


async def build(local: sqlite3.Connection, d1, read_paragraphs, runs: Runs, out: Path,
                books: list[str] | None = None) -> dict[str, Counter]:
    out.unlink(missing_ok=True)
    db = sqlite3.connect(out)
    for table, cols in COLUMNS.items():
        extra = [f"{HASH_COLUMN} TEXT NOT NULL"] if table == "chapter_insights" else []
        db.execute(f"CREATE TABLE {table} ({', '.join([*cols, *extra])})")
    report: dict[str, Counter] = {}
    gate = asyncio.Semaphore(10)  # the storage client's connection limit

    async def read(path):
        async with gate:
            return await asyncio.to_thread(read_paragraphs, path)

    async def load(book):
        async with gate:
            chapters = {int(r["chapter_number"]): r for r in await d1.query(
                "SELECT chapter_number, r2_content_path, updated_at FROM chapters WHERE novel_id = ?",
                [book])}
        rows = local.execute("SELECT * FROM chapter_insights WHERE novel_id = ? ORDER BY chapter_number",
                             [book]).fetchall()
        known = [r["chapter_number"] for r in rows
                 if chapters.get(r["chapter_number"], {}).get("r2_content_path")]
        texts = await asyncio.gather(*(read(chapters[n]["r2_content_path"]) for n in known))
        return book, chapters, rows, dict(zip(known, texts))

    names = books or [r[0] for r in local.execute(
        "SELECT DISTINCT novel_id FROM chapter_insights ORDER BY 1")]
    for book, chapters, rows, texts in await asyncio.gather(*(load(b) for b in names)):
        count = report[book] = Counter()
        left_out = set()
        for r in rows:
            n = r["chapter_number"]
            if n not in texts:
                why = "not_in_production"
            elif (chapters[n]["updated_at"] or "") > (r["created_at"] or ""):
                why = "uploaded_again_since"
            else:
                same = runs.analysed(r["model"], texts[n])
                why = None if same else "text_differs" if same is False else "analysed_text_not_found"
            if why:
                count[why] += 1
                left_out.add(n)
                continue
            count["exported"] += 1
            values = [r[c] for c in COLUMNS["chapter_insights"]] + [text_digest(texts[n])]
            db.execute(f"INSERT INTO chapter_insights VALUES ({', '.join('?' * len(values))})", values)
        for table in RANGE_TABLES:
            for r in local.execute(f"SELECT * FROM {table} WHERE novel_id = ?", [book]):
                if any(r["first_chapter"] <= n <= r["last_chapter"] for n in left_out):
                    count[f"{table}_left_out"] += 1
                    continue
                count[table] += 1
                values = [r[c] for c in COLUMNS[table]]
                db.execute(f"INSERT INTO {table} VALUES ({', '.join('?' * len(values))})", values)
    db.commit()
    db.execute("VACUUM")
    db.close()
    return report


async def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--db", default="local/ai.sqlite")
    ap.add_argument("--runs", action="append", help="folder searched for the runs' chapters.jsonl")
    ap.add_argument("--run", action="append", default=[], metavar="NAME=CHAPTERS.JSONL",
                    help="where a run's text is, when its folder has another name")
    ap.add_argument("--book", action="append", help="only this novel id (repeatable)")
    ap.add_argument("--out", default="local/ai-export.sqlite")
    ap.add_argument("--upload", action="store_true")
    a = ap.parse_args()
    from app.core.d1_client import get_d1_client
    from app.services.cloudflare_service import _r2_bucket, _r2_client, get_chapter_paragraphs
    local = sqlite3.connect(f"file:{a.db}?mode=ro", uri=True)
    local.row_factory = sqlite3.Row
    out = Path(a.out)
    if out.exists() and out.samefile(a.db):
        sys.exit(f"--out is the database being read ({a.db}): give another file")
    report = await build(local, get_d1_client(), get_chapter_paragraphs,
                         Runs(a.runs or ["downloads/ai_eval"], dict(r.split("=", 1) for r in a.run)), out, a.book)
    for book, count in report.items():
        print(f"{book}: " + ", ".join(f"{k} {v}" for k, v in count.items()))
    open_export(out).close()
    sha = file_sha256(out)
    print(f"{out}: {out.stat().st_size / 1e6:.1f} MB, sha256 {sha}")
    if not a.upload:
        print("not uploaded (add --upload)")
        return 0
    key = object_key(datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"), sha)
    with open(out, "rb") as f:
        _r2_client().put_object(Bucket=_r2_bucket(), Key=key, Body=f,
                                ContentType="application/vnd.sqlite3", Metadata={"sha256": sha})
    check = out.with_suffix(".check")
    try:
        download(_r2_client(), _r2_bucket(), key, check)
    finally:
        check.unlink(missing_ok=True)
    print(f"uploaded and read back: {key}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
