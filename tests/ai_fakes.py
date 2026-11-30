"""Shared fakes for the AI tests: D1 as an in-memory SQLite database running
the real schema + AI migration, so SQL is tested exactly as written."""

import asyncio
import sqlite3
from pathlib import Path

SQL = Path(__file__).resolve().parent.parent / "sql"


def run(coro):
    return asyncio.new_event_loop().run_until_complete(coro)


class SqliteD1:
    """The D1Client interface over a local SQLite database."""

    def __init__(self):
        self.db = sqlite3.connect(":memory:")
        self.db.row_factory = sqlite3.Row
        self.db.executescript((SQL / "d1_schema.sql").read_text())
        cols = {r["name"] for r in self.db.execute("PRAGMA table_info(user_progress)")}
        if "paragraph_index" not in cols:
            self.db.execute("ALTER TABLE user_progress ADD COLUMN paragraph_index INTEGER")
        self.db.executescript((SQL / "add_ai.sql").read_text())

    async def query(self, sql, params=None):
        cur = self.db.execute(sql, params or [])
        rows = [dict(r) for r in cur.fetchall()]
        self.db.commit()
        return rows

    async def execute(self, sql, params=None):
        cur = self.db.execute(sql, params or [])
        self.db.commit()
        return {"changes": cur.rowcount}

    def rows(self, sql, params=()):
        return [dict(r) for r in self.db.execute(sql, params).fetchall()]
