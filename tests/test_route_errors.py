"""What the API does when something behind it fails (no network)."""

import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest
from botocore.exceptions import ClientError
from fastapi import HTTPException

from app.api import epub, novels, tts, user
from app.api.deps import AuthenticatedUser
from app.core import d1_client, rate_limit
from app.core.local_d1 import LocalD1Client
from app.core.passwords import hash_password
from app.models.schemas import TTSDualVoiceRequest, UserLoginRequest, UserRegisterRequest
from app.services import cloudflare_service

ME = AuthenticatedUser(id="u1", username="reader")


@pytest.fixture
def d1(monkeypatch):
    db = LocalD1Client(":memory:")
    db.db.execute("INSERT INTO users (id, username, password) VALUES ('u1', 'reader', ?)",
                  [hash_password("long enough")])
    db.db.execute("INSERT INTO novels (id, title, author, total_chapters, is_public) "
                  "VALUES ('dune', 'Dune', 'A', 1, 1)")
    db.db.execute("INSERT INTO chapters (id, novel_id, chapter_number, title, r2_content_path, updated_at) "
                  "VALUES ('dune_ch_1', 'dune', 1, 'One', 'novels/dune/chapter_1.txt.gz', '2026-01-01 00:00:00')")
    db.db.commit()
    for module in (epub, novels, user):
        monkeypatch.setattr(module, "get_d1_client", lambda: db)
    rate_limit.limiter.clear()
    cloudflare_service.get_chapter_paragraphs.cache_clear()
    yield db
    rate_limit.limiter.clear()
    cloudflare_service.get_chapter_paragraphs.cache_clear()


def _fails(coro):
    with pytest.raises(HTTPException) as exc:
        asyncio.run(coro)
    return exc.value


# ── Accounts ─────────────────────────────────────────────────────────────────

def _cloudflare(status, body):
    client = d1_client.D1Client()
    client._http = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(status, json=body)))
    return client


def test_database_errors_keep_their_reason():
    """Cloudflare answers a refused statement with HTTP 400 and the reason in
    the body; callers look for UNIQUE in it."""
    refused = _cloudflare(400, {"success": False, "result": [], "errors": [
        {"code": 7500, "message": "UNIQUE constraint failed: users.username: SQLITE_CONSTRAINT"}]})
    for call in (refused.execute, refused.query):
        with pytest.raises(RuntimeError, match="UNIQUE"):
            asyncio.run(call("INSERT INTO users ..."))


def test_a_name_taken_during_sign_up_is_reported_as_taken(d1, monkeypatch):
    """Double tap: both requests saw the name as free."""
    async def nobody(_):
        return None

    monkeypatch.setattr(user, "_get_user", nobody)
    error = _fails(user.register_user(UserRegisterRequest(username="reader", password="long enough")))
    assert (error.status_code, error.detail) == (400, "Username already exists")


def test_the_name_typed_at_sign_up_also_signs_in(d1):
    """Phone keyboards add a space after a word; sign-up drops it."""
    asyncio.run(user.register_user(UserRegisterRequest(username="ann ", password="long enough")))
    request = UserLoginRequest(username="ann ", password="long enough")
    assert asyncio.run(user.user_login(request, address="1.1.1.1"))["username"] == "ann"


def test_unexpected_errors_are_not_shown_to_callers():
    """A failed Cloudflare call names the account and database in its text."""
    from app.main import global_exception_handler
    request = SimpleNamespace(url=SimpleNamespace(path="/user/progress"))
    reply = asyncio.run(global_exception_handler(
        request, RuntimeError("Server error for url https://api.cloudflare.com/client/v4/accounts/abc123")))
    assert reply.status_code == 500 and b"abc123" not in reply.body
    assert json.loads(reply.body)["detail"]
