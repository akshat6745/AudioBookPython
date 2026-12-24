"""Numbers no book has are the caller's mistake (422), not a server error.
SQLite and D1 refuse anything past 64 bits. (No network.)"""

import asyncio

import httpx
import pytest

from app.api import deps, download_v2, epub, novels, user
from app.core import rate_limit
from app.core.local_d1 import LocalD1Client
from app.core.settings import settings
from app.core.tokens import create_access_token
from app.main import app


@pytest.fixture
def d1(monkeypatch):
    db = LocalD1Client(":memory:")
    db.db.executescript(
        """
        INSERT INTO users (id, username, password) VALUES ('u1', 'ann', 'x');
        INSERT INTO novels (id, title, total_chapters, is_public) VALUES ('dune', 'Dune', 1, 1);
        INSERT INTO chapters (id, novel_id, chapter_number, title, r2_content_path)
            VALUES ('c1', 'dune', 1, 'One', 'k');
        """)
    for module in (deps, epub, novels, user):
        monkeypatch.setattr(module, "get_d1_client", lambda: db)
    monkeypatch.setattr(settings, "JWT_SECRET", "x" * 40, raising=False)
    monkeypatch.setattr(settings, "AI_FEATURES", "", raising=False)
    monkeypatch.setattr(novels, "get_chapter_paragraphs", lambda *a: ("Text.",))
    deps._seen_accounts.clear()
    rate_limit.limiter.clear()
    yield db
    deps._seen_accounts.clear()
    rate_limit.limiter.clear()


def _send(method, path, **kwargs):
    async def send():
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        token = create_access_token(user_id="u1", username="ann")
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.request(method, path, headers={
                "Authorization": f"Bearer {token}", "Content-Type": "application/json"}, **kwargs)

    return asyncio.run(send())


HUGE = "1" + "0" * 30
TOO_BIG = [HUGE, "-" + HUGE, str(2**63), "9" * 5000]


@pytest.mark.parametrize("n", TOO_BIG)
@pytest.mark.parametrize("path", [
    "/chapter?novelName=dune&chapterNumber={n}",
    "/chapters-with-pages/dune?page={n}",
    "/novel-with-tts?novelName=dune&voice=a&dialogueVoice=b&chapterNumber={n}",
    "/download-chapter/dune/{n}?voice=a&dialogue_voice=b",
])
def test_a_huge_number_in_the_address(d1, path, n):
    assert _send("GET", path.format(n=n)).status_code == 422


@pytest.mark.parametrize("n", TOO_BIG[:3] + ["1e30", "1e400", "Infinity", "NaN"])
@pytest.mark.parametrize("path,body", [
    ("/user/progress", '{"novelName": "dune", "lastChapterRead": %s}'),
    ("/user/progress", '{"novelName": "dune", "lastChapterRead": 1, "paragraphIndex": %s}'),
    ("/user/passages", '{"novelName": "dune", "chapterNumber": %s, "paragraphIndex": 0, "text": "t"}'),
    ("/user/passages", '{"novelName": "dune", "chapterNumber": 1, "paragraphIndex": %s, "text": "t"}'),
    ("/download/chapter", '{"novel_name": "dune", "chapter_number": %s, "narrator_voice": "a", "dialogue_voice": "b"}'),
])
def test_a_huge_number_in_a_request(d1, path, body, n):
    reply = _send("POST", path, content=body % n)
    assert reply.status_code == 422, reply.text
    assert d1.rows("SELECT * FROM user_progress") == d1.rows("SELECT * FROM saved_passages") == []


@pytest.mark.parametrize("hours", TOO_BIG)
def test_a_huge_age_when_clearing_downloads(d1, hours):
    assert _send("DELETE", f"/download/cleanup/old?max_age_hours={hours}").status_code == 422


def test_ordinary_numbers_still_work(d1):
    assert _send("GET", "/chapter?novelName=dune&chapterNumber=1").json()["content"] == ["Text."]
    assert _send("GET", "/chapter?novelName=dune&chapterNumber=999999").status_code == 404
    assert len(_send("GET", "/chapters-with-pages/dune").json()["chapters"]) == 1
    assert _send("GET", "/chapters-with-pages/dune?page=9999").json()["chapters"] == []
    assert _send("DELETE", "/download/cleanup/old").status_code == 200
    saved = _send("POST", "/user/progress",
                  content='{"novelName": "dune", "lastChapterRead": 1, "paragraphIndex": 3}')
    assert (saved.json()["lastChapterRead"], saved.json()["lastParagraphIndex"]) == (1, 3)
