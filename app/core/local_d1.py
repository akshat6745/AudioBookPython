"""The D1Client interface over a SQLite file.

Used for everything in local development (settings.LOCAL_DATA_DIR) and for the
AI tables wherever settings.AI_DB_PATH is set, production included. D1 is
SQLite, so the app's SQL runs unchanged. The schema is created on first open from the
same files production uses: sql/d1_schema.sql + sql/add_ai.sql + sql/add_story_arcs.sql.
"""

from __future__ import annotations

import asyncio
import fcntl
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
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
# How long a statement waits for another process's write to finish.
BUSY_SECONDS = 10


@contextmanager
def _setup_lock(path: str):
    """One process at a time creates or upgrades the schema: switching to WAL
    and ALTER TABLE don't wait for each other the way ordinary writes do."""
    with open(path + ".lock", "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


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
        self.db = sqlite3.connect(self.path, check_same_thread=False, timeout=BUSY_SECONDS)
        self.db.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        self._thread = None
        if self.path == ":memory:":
            apply_schema(self.db)
            return
        try:
            with _setup_lock(self.path):
                self.db.execute("PRAGMA journal_mode=WAL")
                apply_schema(self.db)
        except BaseException:
            self.db.close()
            raise
        # File access (and any wait for another process) happens on its own
        # thread, so it never holds up the requests that don't need it.
        self._thread = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sqlite")

    async def _run(self, fn, *args):
        if self._thread is None:
            return fn(*args)
        return await asyncio.get_running_loop().run_in_executor(self._thread, fn, *args)

    def _statement(self, sql: str, params, fetch: bool):
        with self._lock:
            try:
                cur = self.db.execute(sql, params or [])
                out = ([dict(r) for r in cur.fetchall()] if fetch
                       else {"changes": cur.rowcount, "last_row_id": cur.lastrowid})
                self.db.commit()  # reads too: UPDATE ... RETURNING comes through query()
                return out
            except BaseException:
                self.db.rollback()  # e.g. disk full: don't keep the write lock
                raise

    async def query(self, sql: str, params: list | None = None) -> list[dict]:
        _check_params(params)
        return await self._run(self._statement, sql, params, True)

    async def execute(self, sql: str, params: list | None = None) -> dict:
        _check_params(params)
        return await self._run(self._statement, sql, params, False)

    def rows(self, sql: str, params: tuple | list = ()) -> list[dict]:
        """Synchronous helper for scripts and tests."""
        with self._lock:
            return [dict(r) for r in self.db.execute(sql, params).fetchall()]

    async def close(self) -> None:
        if self._thread is not None:
            self._thread.shutdown(wait=True)
        self.db.close()
