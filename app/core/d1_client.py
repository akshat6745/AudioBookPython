"""
Singleton D1 client for FastAPI.
Uses the Cloudflare D1 REST API via httpx.AsyncClient.
"""

import httpx
from typing import Optional
from app.core.settings import settings


def _first_result(resp: httpx.Response) -> dict:
    """The statement's result. A refused statement comes back as HTTP 400 with
    the reason in the body ("UNIQUE constraint failed: ..."), which callers
    check for, so that is read before the status."""
    try:
        data = resp.json()
    except ValueError:
        data = {}
    if not data.get("success"):
        if not data.get("errors"):
            resp.raise_for_status()
        raise RuntimeError(f"D1 error: {data.get('errors')}")
    return data["result"][0]


class D1Client:
    """Async wrapper around the Cloudflare D1 REST API."""

    def __init__(self):
        self._http = httpx.AsyncClient(
            timeout=30,
            limits=httpx.Limits(
                max_connections=100,
                max_keepalive_connections=20,
                keepalive_expiry=30.0,
            ),
        )
        self._url = (
            f"https://api.cloudflare.com/client/v4/accounts/{settings.CF_ACCOUNT_ID}"
            f"/d1/database/{settings.D1_DATABASE_ID}/query"
        )
        self._headers = {
            "Authorization": f"Bearer {settings.CF_API_TOKEN}",
            "Content-Type": "application/json",
        }

    async def query(self, sql: str, params: list = None) -> list[dict]:
        """Run a SELECT — returns list of row dicts."""
        resp = await self._http.post(
            self._url,
            headers=self._headers,
            json={"sql": sql, "params": params or []},
        )
        return _first_result(resp).get("results", [])

    async def execute(self, sql: str, params: list = None) -> dict:
        """Run INSERT / UPDATE / DELETE — returns meta dict."""
        resp = await self._http.post(
            self._url,
            headers=self._headers,
            json={"sql": sql, "params": params or []},
        )
        return _first_result(resp).get("meta", {})

    async def close(self):
        await self._http.aclose()


# ── Singleton ─────────────────────────────────────────────────────────────────
_d1: Optional[D1Client] = None


def get_d1_client() -> D1Client:
    global _d1
    if _d1 is None:
        if settings.LOCAL_DATA_DIR:
            # Local development: SQLite file, never Cloudflare.
            from pathlib import Path
            from app.core.local_d1 import LocalD1Client
            _d1 = LocalD1Client(Path(settings.LOCAL_DATA_DIR) / "dev.sqlite")
        else:
            _d1 = D1Client()
    return _d1


_ai_db = None


def get_ai_db():
    """Where the AI tables live: the SQLite file at AI_DB_PATH when set (the
    production server, or local development against real Cloudflare data),
    otherwise the same database as everything else. Raises when the file can't
    be opened; the next call tries again."""
    global _ai_db
    if not settings.AI_DB_PATH:
        return get_d1_client()
    if _ai_db is None:
        from app.core.local_d1 import LocalD1Client
        _ai_db = LocalD1Client(settings.AI_DB_PATH)
    return _ai_db
