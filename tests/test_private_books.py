"""Private uploads stay private: covers, pictures and the list of analysed
books. Public books work without signing in. (No network.)"""

import asyncio
from types import SimpleNamespace

import httpx
import pytest

from app.api import ai, deps, epub, novels, user
from app.core.local_d1 import LocalD1Client
from app.core.settings import settings
from app.core.tokens import create_access_token
from app.main import app


class Storage:
    """Every book has a stored cover, with its id in it."""

    def get_object(self, Bucket, Key):
        return {"Body": SimpleNamespace(read=lambda: Key.encode()), "ContentType": "image/webp"}


@pytest.fixture
def d1(monkeypatch):
    db = LocalD1Client(":memory:")
    db.db.executescript(
        """
        INSERT INTO users (id, username, password) VALUES ('u1', 'ann', 'x'), ('u2', 'bob', 'x');
        INSERT INTO novels (id, title, total_chapters, user_id, is_public) VALUES
            ('dune', 'Dune', 1, NULL, 1), ('anns-diary', 'Ann''s Diary', 1, 'u1', 0),
            ('gift', 'Gift', 1, 'u1', 1);
        INSERT INTO chapter_insights (novel_id, chapter_number, summary, characters, speakers,
                                      mood_tags, model, prompt_version)
            VALUES ('dune', 1, 's', '[]', '{}', '[]', 'm', 1), ('anns-diary', 1, 's', '[]', '{}', '[]', 'm', 1),
                   ('deleted-book', 1, 's', '[]', '{}', '[]', 'm', 1);
        INSERT INTO ai_jobs (novel_id, chapter_number, status) VALUES ('anns-diary', 2, 'queued');
        """)
    for module in (ai, deps, epub, novels, user):
        monkeypatch.setattr(module, "get_d1_client", lambda: db)
    monkeypatch.setattr(ai, "get_ai_db", lambda: db)
    monkeypatch.setattr(settings, "AI_FEATURES", "recap", raising=False)
    monkeypatch.setattr(settings, "JWT_SECRET", "x" * 40, raising=False)
    monkeypatch.setattr(epub, "_r2_client", Storage)
    monkeypatch.setattr(epub, "_r2_bucket", lambda: "b")
    deps._seen_accounts.clear()
    epub._thumb_cache.clear()
    epub._public_books.clear()
    yield db
    deps._seen_accounts.clear()
    epub._thumb_cache.clear()
    epub._public_books.clear()


def _get(path, name=None):
    headers = {}
    if name:
        uid = {"ann": "u1", "bob": "u2"}[name]
        headers = {"Authorization": f"Bearer {create_access_token(user_id=uid, username=name)}"}

    async def send():
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.get(path, headers=headers)

    return asyncio.run(send())


@pytest.mark.parametrize("size", ["", "?w=240"])
def test_public_covers_open_for_everyone(d1, size):
    for book in ("dune", "gift"):
        for name in (None, "ann", "bob"):
            reply = _get(f"/novel/{book}/cover{size}", name)
            assert reply.status_code == 200 and book.encode() in reply.content
            assert reply.headers["cache-control"].startswith("public")


@pytest.mark.parametrize("size", ["", "?w=240"])
def test_a_private_cover_opens_only_for_its_owner(d1, size):
    path = f"/novel/anns-diary/cover{size}"
    missing = _get(f"/novel/no-such-book/cover{size}")
    for name in (None, "bob", "ann", None, "bob"):   # also once it is in memory
        reply = _get(path, name)
        if name == "ann":
            assert reply.status_code == 200 and b"anns-diary" in reply.content
            # Not for shared caches, nor for whoever uses the browser next.
            assert reply.headers["cache-control"] == "private, no-cache"
        else:
            assert (reply.status_code, reply.json()) == (missing.status_code, missing.json())
            assert reply.status_code == 404


def test_public_covers_ask_the_database_once(d1, monkeypatch):
    seen = []
    query = d1.query
    monkeypatch.setattr(d1, "query", lambda sql, params=None: seen.append(sql) or query(sql, params))
    for _ in range(3):
        assert _get("/novel/dune/cover?w=240").status_code == 200
    assert len(seen) == 1


def test_pictures_in_a_private_book_open_only_for_its_owner(d1, monkeypatch):
    class Table:
        def __getattr__(self, name):
            return lambda *a, **k: self

        def execute(self):
            return SimpleNamespace(data=[{"id": 7, "image_id": "i", "original_path": "i.png", "size": 1,
                                          "content_type": "image/png", "data": "aGk="}])

    monkeypatch.setattr(epub, "get_supabase_client", lambda: SimpleNamespace(table=lambda name: Table()))
    for path in ("images", "image/i"):
        assert _get(f"/novel/anns-diary/{path}", "ann").status_code == 200
        assert _get(f"/novel/anns-diary/{path}", "bob").status_code == 404
        assert _get(f"/novel/anns-diary/{path}").status_code == 404
        assert _get(f"/novel/dune/{path}").status_code == 200
        assert _get(f"/novel/only-in-supabase/{path}").status_code == 200   # as before


def test_analysed_books_list_only_what_the_reader_can_open(d1):
    assert _get("/ai/analysis").status_code == 401
    assert _get("/ai/analysis", "bob").json() == {"novels": {"dune": {"analysed": 1, "active": 0}}}
    assert _get("/ai/analysis", "ann").json() == {"novels": {
        "dune": {"analysed": 1, "active": 0}, "anns-diary": {"analysed": 1, "active": 1}}}
