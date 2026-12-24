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


# ── Stored files ─────────────────────────────────────────────────────────────

class Storage:
    def __init__(self, error=None):
        self.files, self.error = {}, error

    def get_object(self, Bucket, Key):
        code = self.error or ("NoSuchKey" if Key not in self.files else None)
        if code:
            raise ClientError({"Error": {"Code": code, "Message": ""}}, "GetObject")
        return {"Body": SimpleNamespace(read=lambda: self.files[Key])}

    def put_object(self, Bucket, Key, Body, **_):
        self.files[Key] = Body


@pytest.fixture
def storage(monkeypatch):
    r2 = Storage()
    for module in (epub, cloudflare_service):
        monkeypatch.setattr(module, "_r2_client", lambda: r2)
        monkeypatch.setattr(module, "_r2_bucket", lambda: "b")
    return r2


@pytest.mark.parametrize("width", [None, 240])
def test_a_storage_hiccup_does_not_replace_a_books_cover(d1, storage, width):
    epub._thumb_cache.clear()
    storage.files["covers/dune.png"] = b"the real cover"
    storage.error = "InternalError"
    error = _fails(epub.get_novel_cover("dune", w=width, if_none_match=None))
    assert error.status_code == 500
    assert storage.files == {"covers/dune.png": b"the real cover"}


def test_a_missing_cover_is_still_generated(d1, storage):
    assert asyncio.run(epub.get_novel_cover("dune", w=None, if_none_match=None)).status_code == 200
    assert "covers/dune.png" in storage.files


def test_a_chapter_stored_again_is_read_again(d1, storage):
    """The text is cached per server process; the one that stored the new text
    can't clear the others' caches."""
    def read():
        return asyncio.run(novels.fetch_chapter(1, "dune", caller=ME))["content"]

    storage.files["novels/dune/chapter_1.txt.gz"] = b"Old text."
    assert read() == ("Old text.",)
    storage.files["novels/dune/chapter_1.txt.gz"] = b"New text."
    assert read() == ("Old text.",)   # still cached: the chapter row has not changed
    d1.db.execute("UPDATE chapters SET updated_at = '2026-01-02 00:00:00'")
    d1.db.commit()
    assert read() == ("New text.",)


# ── Speech ───────────────────────────────────────────────────────────────────

def _voice(monkeypatch, *attempts):
    """edge-tts, giving these chunks (or raising the exception) per attempt."""
    left = list(attempts)

    class Communicate:
        def __init__(self, text, voice):
            self.script = left.pop(0) if left else []

        async def stream(self):
            for item in self.script:
                if isinstance(item, Exception):
                    raise item
                yield {"type": "audio", "data": item}

    async def no_wait(_):
        pass

    monkeypatch.setattr(tts.edge_tts, "Communicate", Communicate)
    monkeypatch.setattr(tts.asyncio, "sleep", no_wait)


async def _speak():
    reply = await tts.text_to_speech_dual_voice_post(TTSDualVoiceRequest(text="Hello there."), ME)
    return b"".join([chunk async for chunk in reply.body_iterator])


def test_speech_that_fails_is_an_error_not_an_empty_file(monkeypatch):
    _voice(monkeypatch, *[[ConnectionError("down")]] * 3)
    assert _fails(_speak()).status_code == 502
    _voice(monkeypatch)   # answers, but without any audio
    assert _fails(_speak()).status_code == 502


def test_a_retry_does_not_repeat_the_start_of_the_speech(monkeypatch):
    _voice(monkeypatch, [b"Hel", ConnectionError("cut off")], [b"Hel", b"lo"])
    assert asyncio.run(_speak()) == b"Hello"


def test_a_missing_chapter_is_not_found_when_read_aloud(d1):
    error = _fails(novels.novel_with_tts("dune", 99, "a", "b", caller=ME))
    assert error.status_code == 404


def test_leaving_a_chapter_download_stops_its_speech(d1, monkeypatch):
    """The rest of the chapter would keep every speech slot busy for others."""
    async def chapter(*_, **__):
        return {"chapterTitle": "One", "content": [f"Paragraph {i}" for i in range(5)]}

    running = set()

    async def speech(text, *_):
        running.add(text)
        try:
            if text != "One":
                await asyncio.Event().wait()   # still being made
            yield b"audio"
        finally:
            running.discard(text)

    monkeypatch.setattr(novels, "fetch_chapter", chapter)
    monkeypatch.setattr(novels, "text_to_speech_dual_voice", speech)

    async def flow():
        reply = await novels.novel_with_tts("dune", 1, "a", "b", caller=ME)
        body = reply.body_iterator
        assert await anext(body) == b"audio"
        assert len(running) == 5
        await body.aclose()   # the listener is gone
        for _ in range(5):
            await asyncio.sleep(0)
        assert running == set()

    asyncio.run(flow())


# ── Two first Google sign-ins at once ────────────────────────────────────────

def _cloudflare_with(db):
    """D1 over HTTP: a refused statement is a 400, and every reply takes a
    moment, so requests made together really overlap."""
    async def answer(request):
        body = json.loads(request.content)
        await asyncio.sleep(0.01)
        try:
            if body["sql"].lstrip().startswith("SELECT"):
                result = {"results": db.rows(body["sql"], body["params"])}
            else:
                result = {"meta": await db.execute(body["sql"], body["params"])}
        except Exception as exc:
            return httpx.Response(400, json={"success": False, "errors": [
                {"code": 7500, "message": f"{exc}: SQLITE_CONSTRAINT"}]})
        return httpx.Response(200, json={"success": True, "result": [result]})

    client = d1_client.D1Client()
    client._http = httpx.AsyncClient(transport=httpx.MockTransport(answer))
    return client


@pytest.mark.parametrize("head_start", [0, 0.015, 0.025, 0.035])
def test_a_double_first_google_sign_in_gives_one_account(d1, monkeypatch, head_start):
    from app.core.google_identity import GoogleIdentity
    from app.core.settings import settings
    from app.models.schemas import GoogleSignInRequest

    client = _cloudflare_with(d1)
    monkeypatch.setattr(user, "get_d1_client", lambda: client)
    monkeypatch.setattr(user, "verify_google_id_token",
                        lambda token, client_id: GoogleIdentity(subject="g1", email="new@example.com"))
    monkeypatch.setattr(settings, "GOOGLE_CLIENT_ID", "id")
    monkeypatch.setattr(settings, "JWT_SECRET", "x" * 40)

    async def sign_in(wait):
        await asyncio.sleep(wait)
        return await user.google_sign_in(GoogleSignInRequest(idToken="t"))

    async def both():
        return await asyncio.gather(sign_in(0), sign_in(head_start))

    replies = asyncio.run(both())
    assert [r["username"] for r in replies] == ["new@example.com"] * 2
    assert all(r["googleLinked"] for r in replies)
    assert len(d1.rows("SELECT id FROM users WHERE google_sub = 'g1'")) == 1


def test_leaving_before_the_first_sound_stops_the_speech(monkeypatch):
    """The apps drop their requests when the listener skips ahead or changes
    the voice; the speech for them must not keep the slots busy."""
    from app.main import app

    running = []

    class Communicate:
        def __init__(self, *_):
            pass

        async def stream(self):
            running.append(1)
            try:
                await asyncio.Event().wait()   # still being made
                yield
            finally:
                running.pop()

    monkeypatch.setattr(tts.edge_tts, "Communicate", Communicate)
    monkeypatch.setitem(app.dependency_overrides, tts._tts_rate_limit, lambda: ME)

    async def flow():
        gone = asyncio.Event()
        messages = [{"type": "http.request", "body": b'{"text": "Hello there."}'}]

        async def receive():
            if messages:
                return messages.pop()
            await gone.wait()
            return {"type": "http.disconnect"}

        async def send(_):
            pass

        scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST",
                 "path": "/tts-dual-voice", "raw_path": b"/tts-dual-voice", "query_string": b"",
                 "headers": [(b"content-type", b"application/json")], "client": ("1.1.1.1", 1),
                 "server": ("test", 80), "scheme": "http", "root_path": ""}
        request = asyncio.create_task(app(scope, receive, send))
        while not running:
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.1)   # a listener who waits is served
        assert running == [1]
        gone.set()
        await asyncio.wait({request}, timeout=3)
        assert running == [] and request.done()

    asyncio.run(flow())
