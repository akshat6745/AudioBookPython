"""Local development database: the D1Client interface over a SQLite file.

Used when settings.LOCAL_DATA_DIR is set (never in production). D1 is SQLite,
so the app's SQL runs unchanged. The schema is created on first open from the
same files production uses: sql/d1_schema.sql + sql/add_ai.sql + sql/add_story_arcs.sql.
"""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path

SQL_DIR = Path(__file__).resolve().parents[2] / "sql"


def apply_schema(db: sqlite3.Connection) -> None:
    """Create every table (idempotent: all statements are IF NOT EXISTS)."""
    db.executescript((SQL_DIR / "d1_schema.sql").read_text())
    cols = {r[1] for r in db.execute("PRAGMA table_info(user_progress)")}
    if "paragraph_index" not in cols:  # older schema files lack it
        db.execute("ALTER TABLE user_progress ADD COLUMN paragraph_index INTEGER")
    cols = {r[1] for r in db.execute("PRAGMA table_info(chapters)")}
    if "italic_paragraphs" not in cols:  # local files made before italic marking
        db.execute("ALTER TABLE chapters ADD COLUMN italic_paragraphs TEXT")
    cols = {r[1] for r in db.execute("PRAGMA table_info(users)")}
    if "plan" not in cols:  # local files made before the Pro plan
        db.execute("ALTER TABLE users ADD COLUMN plan TEXT NOT NULL DEFAULT 'free'")
    db.executescript((SQL_DIR / "add_ai.sql").read_text())
    db.executescript((SQL_DIR / "add_story_arcs.sql").read_text())
    cols = {r[1] for r in db.execute("PRAGMA table_info(chapter_insights)")}
    if "sections" not in cols:  # local files made before section summaries
        db.execute("ALTER TABLE chapter_insights ADD COLUMN sections TEXT NOT NULL DEFAULT '[]'")
    if "delivery" not in cols:  # local files made before per-line delivery
        db.execute("ALTER TABLE chapter_insights ADD COLUMN delivery TEXT NOT NULL DEFAULT '{}'")
    db.commit()


MAX_PARAMS = 100


def _check_params(params) -> None:
    """D1 refuses more than 100 bound parameters per query; plain SQLite
    doesn't. Fail here too, so tests catch it before production does."""
    if len(params or []) > MAX_PARAMS:
        raise ValueError(f"{len(params)} bound parameters: D1 allows {MAX_PARAMS}")


class LocalD1Client:
    """Same async query/execute interface as app.core.d1_client.D1Client."""

    def __init__(self, path: str | Path = ":memory:"):
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.path = str(path)
        self.db = sqlite3.connect(self.path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        if self.path != ":memory:":
            self.db.execute("PRAGMA journal_mode=WAL")
        self._lock = threading.Lock()
        apply_schema(self.db)

    async def query(self, sql: str, params: list | None = None) -> list[dict]:
        _check_params(params)
        with self._lock:
            cur = self.db.execute(sql, params or [])
            rows = [dict(r) for r in cur.fetchall()]
            self.db.commit()  # SELECT ... RETURNING / UPDATE ... RETURNING
            return rows

    async def execute(self, sql: str, params: list | None = None) -> dict:
        _check_params(params)
        with self._lock:
            cur = self.db.execute(sql, params or [])
            self.db.commit()
            return {"changes": cur.rowcount, "last_row_id": cur.lastrowid}

    def rows(self, sql: str, params: tuple | list = ()) -> list[dict]:
        """Synchronous helper for scripts and tests."""
        with self._lock:
            return [dict(r) for r in self.db.execute(sql, params).fetchall()]

    async def close(self) -> None:
        self.db.close()
