"""Moving finished analysis from the Mac to the server's AI database file.

scripts/ai_db/export_ai_db.py builds a small SQLite file (three tables) and
uploads it to R2; scripts/ai_db/merge_ai_db.py runs on the server and merges it
into the live file (AI_DB_PATH). Each exported chapter carries the hash of the
text it was analysed from: speaker labels are paragraph indexes, so a chapter
whose stored text is different must not be merged.
"""

from __future__ import annotations

import asyncio
import hashlib
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

COLUMNS = {
    "chapter_insights": ("novel_id", "chapter_number", "summary", "sections", "characters",
                         "speakers", "delivery", "mood_tags", "is_story", "model",
                         "prompt_version", "created_at"),
    "story_nodes": ("novel_id", "level", "first_chapter", "last_chapter", "summary", "model",
                    "prompt_version", "created_at"),
    "character_timeline": ("novel_id", "level", "first_chapter", "last_chapter", "character",
                           "text", "model", "prompt_version", "created_at"),
}
RANGE_TABLES = ("story_nodes", "character_timeline")
HASH_COLUMN = "text_sha256"  # chapter_insights, in the exported file only
KEY_PREFIX = "private/ai-analysis/"
_KEY_SHA = re.compile(r"-([0-9a-f]{64})\.sqlite$")
READS_AT_ONCE = 8


class TransferError(Exception):
    """The file can't be used; nothing was written."""


def text_digest(paragraphs) -> str:
    """Exact paragraph list -> hash (a moved paragraph changes every index after it)."""
    return hashlib.sha256("\n\x00".join(paragraphs).encode("utf-8")).hexdigest()


def file_sha256(path: str | Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def object_key(version: str, sha256: str) -> str:
    return f"{KEY_PREFIX}{version}-{sha256}.sqlite"


def download(r2, bucket: str, key: str, dest: str | Path) -> None:
    """R2 object -> dest, in pieces, checked against the hash in its key."""
    m = _KEY_SHA.search(key)
    if not m:
        raise TransferError("the key doesn't end in -<sha256>.sqlite")
    try:
        body = r2.get_object(Bucket=bucket, Key=key)["Body"]
        with open(dest, "wb") as f:
            while piece := body.read(1 << 20):
                f.write(piece)
    except Exception as e:  # noqa: BLE001  (network, missing key, disk full)
        raise TransferError(f"download failed: {type(e).__name__}: {e}") from e
    if file_sha256(dest) != m.group(1):
        raise TransferError("checksum doesn't match: the download is corrupt")


def open_export(path: str | Path) -> sqlite3.Connection:
    """The downloaded file, read-only, after an integrity and layout check."""
    db = sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=ro&immutable=1", uri=True)
    db.row_factory = sqlite3.Row
    try:
        result = db.execute("PRAGMA integrity_check").fetchone()[0]
        if result != "ok":
            raise TransferError(f"integrity check failed: {result}")
        for table, cols in COLUMNS.items():
            have = {r[1] for r in db.execute(f"PRAGMA table_info({table})")}
            want = set(cols) | ({HASH_COLUMN} if table == "chapter_insights" else set())
            if not want <= have:
                raise TransferError(f"{table}: missing columns {sorted(want - have)}")
    except sqlite3.DatabaseError as e:
        db.close()
        raise TransferError(f"not a usable database: {e}") from e
    except TransferError:
        db.close()
        raise
    return db


@dataclass
class BookPlan:
    novel_id: str
    in_production: bool = True
    chapters_in_production: int = 0
    rows: dict[str, list[tuple]] = field(default_factory=dict)
    skipped: dict[int, str] = field(default_factory=dict)  # chapter -> why

    @property
    def mergeable(self) -> bool:
        return self.in_production and bool(self.rows.get("chapter_insights"))


def books_in(export: sqlite3.Connection) -> list[str]:
    return [r[0] for r in export.execute(
        "SELECT DISTINCT novel_id FROM chapter_insights ORDER BY novel_id")]


async def plan_book(export: sqlite3.Connection, d1, novel_id: str,
                    read_paragraphs: Callable[[str], Any]) -> BookPlan:
    """What may be merged for one book. Reads production, writes nothing. A
    storage error is raised (never taken for "text differs")."""
    plan = BookPlan(novel_id)
    if not await d1.query("SELECT id FROM novels WHERE id = ?", [novel_id]):
        plan.in_production = False
        return plan
    paths = {int(r["chapter_number"]): r["r2_content_path"] for r in await d1.query(
        "SELECT chapter_number, r2_content_path FROM chapters WHERE novel_id = ?", [novel_id])}
    plan.chapters_in_production = len(paths)
    insights = export.execute("SELECT * FROM chapter_insights WHERE novel_id = ? "
                              "ORDER BY chapter_number", [novel_id]).fetchall()
    gate = asyncio.Semaphore(READS_AT_ONCE)

    async def problem(row) -> str | None:
        path = paths.get(int(row["chapter_number"]))
        if not path:
            return "chapter not in production"
        async with gate:
            try:
                stored = await asyncio.to_thread(read_paragraphs, path)
            except FileNotFoundError:
                return "chapter text missing in storage"
        return None if text_digest(stored) == row[HASH_COLUMN] else "text differs"

    problems = await asyncio.gather(*(problem(r) for r in insights))
    plan.skipped = {int(r["chapter_number"]): p for r, p in zip(insights, problems) if p}
    cols = COLUMNS["chapter_insights"]
    plan.rows["chapter_insights"] = [tuple(r[c] for c in cols)
                                     for r, p in zip(insights, problems) if not p]
    for table in RANGE_TABLES:
        # A summary over several chapters is only as good as all of them.
        plan.rows[table] = [
            tuple(r[c] for c in COLUMNS[table])
            for r in export.execute(f"SELECT * FROM {table} WHERE novel_id = ?", [novel_id])
            if not any(r["first_chapter"] <= n <= r["last_chapter"] for n in plan.skipped)]
    return plan


def answers_pattern(novel_id: str) -> str:
    """LIKE pattern (ESCAPE '\\') for a book's cached answers."""
    escaped = novel_id.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return escaped + ":%"


def merge_book(live: sqlite3.Connection, plan: BookPlan) -> None:
    """One book in one transaction: all of it or nothing. `live` must be in
    autocommit mode (isolation_level=None). Never touches quotas or usage."""
    live.execute("BEGIN IMMEDIATE")
    try:
        for table, cols in COLUMNS.items():
            live.executemany(
                f"INSERT OR REPLACE INTO {table} ({', '.join(cols)}) "
                f"VALUES ({', '.join('?' * len(cols))})", plan.rows[table])
        # Built from the previous analysis: rebuilt when next needed.
        live.execute("DELETE FROM note_vec WHERE novel_id = ?", [plan.novel_id])
        live.execute("DELETE FROM ai_answers WHERE key LIKE ? ESCAPE '\\'",
                     [answers_pattern(plan.novel_id)])
        live.execute("COMMIT")
    except BaseException:
        if live.in_transaction:
            live.execute("ROLLBACK")
        raise
