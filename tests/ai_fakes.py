"""Shared fakes for the AI tests: D1 as an in-memory SQLite database running
the real schema + AI migration, so SQL is tested exactly as written."""

import asyncio
from pathlib import Path

from app.core.local_d1 import LocalD1Client

SQL = Path(__file__).resolve().parent.parent / "sql"


def run(coro):
    return asyncio.new_event_loop().run_until_complete(coro)


class SqliteD1(LocalD1Client):
    """The D1Client interface over an in-memory SQLite database (the same
    client local development uses, without a file)."""

    def __init__(self):
        super().__init__(":memory:")
