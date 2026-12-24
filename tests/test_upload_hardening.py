"""Uploads that fail, repeat or take long, sign-in limits, and account deletion
(a real SQLite database and file storage; no network)."""

import asyncio
import io
import tempfile
import time
import types
import zipfile

import pytest
from fastapi import HTTPException, UploadFile

from app.api import deps, epub, novels, student_audio, user
from app.api.deps import AuthenticatedUser
from app.core import rate_limit
from app.core.local_d1 import LocalD1Client
from app.core.settings import settings
from app.core.tokens import create_access_token
from app.models.schemas import UserLoginRequest
from app.services import epub_process, novel_store
from app.services.novel_store import generate_slug

ME = AuthenticatedUser(id="u1", username="reader")


class Storage:
    def __init__(self):
        self.files, self.fail_on, self.refuse = {}, None, set()

    def put_object(self, Bucket, Key, Body, **_):
        self.files[Key] = Body

    def delete_objects(self, Bucket, Delete):
        errors = []
        for o in Delete["Objects"]:
            if o["Key"] in self.refuse:
                errors.append({"Key": o["Key"], "Code": "InternalError"})
            else:
                self.files.pop(o["Key"], None)
        return {"Errors": errors} if errors else {}


@pytest.fixture
def env(monkeypatch):
    d1, r2 = LocalD1Client(":memory:"), Storage()
    d1.db.execute("INSERT INTO users (id, username, password) VALUES ('u1', 'reader', 'x')")
    d1.db.execute("INSERT INTO users (id, username, password) VALUES ('u2', 'other', 'x')")
    d1.db.commit()

    def store_text(slug, number, text):
        if number == r2.fail_on:
            raise RuntimeError("storage is down")
        r2.put_object("b", f"novels/{slug}/chapter_{number}.txt.gz", text)
        return f"novels/{slug}/chapter_{number}.txt.gz"

    for module in (deps, epub, novels, user, novel_store):
        monkeypatch.setattr(module, "get_d1_client", lambda: d1)
    monkeypatch.setattr("app.core.d1_client.get_ai_db", lambda: d1)
    for module in (novels, novel_store):
        monkeypatch.setattr(module, "_r2_client", lambda: r2)
        monkeypatch.setattr(module, "_r2_bucket", lambda: "b")
    monkeypatch.setattr(novel_store, "upload_chapter_text_to_r2", store_text)
    rate_limit.limiter.clear()
    deps._seen_accounts.clear()
    yield d1, r2
    rate_limit.limiter.clear()


def _chapters(n):
    return [{"chapterNumber": i, "chapterTitle": f"C{i}", "content": ["Some text."]}
            for i in range(1, n + 1)]


async def _store(title, chapters=5, user_id="u1"):
    return await novel_store.store_novel(
        types.SimpleNamespace(title=title, author="A"), _chapters(chapters), None,
        user_id=user_id, is_public=False)


async def _library():
    return [n.slug for n in await novels.fetch_names(caller=ME)]


def test_a_failed_upload_leaves_nothing_and_can_be_repeated(env):
    d1, r2 = env

    async def flow():
        r2.fail_on = 3
        with pytest.raises(RuntimeError):
            await _store("Dune")
        assert d1.rows("SELECT * FROM novels") == d1.rows("SELECT * FROM chapters") == []
        assert r2.files == {}
        r2.fail_on = None
        assert await _store("Dune") == "dune"
        assert await _library() == ["dune"]
        assert await _store("Dune") is None

    asyncio.run(flow())


def test_a_book_cut_short_is_hidden_then_completed_in_place(env):
    d1, _ = env

    async def flow():
        await _store("Dune")
        await _store("Emma")
        # Emma: broken by the old code. Dune: the server stopped mid-upload.
        d1.db.execute("DELETE FROM chapters WHERE novel_id = 'emma' AND chapter_number > 2")
        d1.db.execute("UPDATE novels SET total_chapters = 0 WHERE id = 'dune'")
        d1.db.execute("UPDATE novels SET updated_at = datetime('now', '-11 minutes')")
        d1.db.execute("INSERT INTO user_progress (user_id, novel_id) VALUES ('u1', 'emma')")
        d1.db.commit()
        assert await _library() == ["emma"]
        assert await _store("Emma") == "emma" and await _store("Dune") == "dune"
        assert sorted(await _library()) == ["dune", "emma"]
        assert d1.rows("SELECT COUNT(*) AS n FROM chapters")[0]["n"] == 10
        assert len(d1.rows("SELECT * FROM user_progress")) == 1

    asyncio.run(flow())


def test_a_retry_during_a_failing_upload_never_reports_a_lost_book(env, monkeypatch):
    d1, r2 = env
    halfway, go_on = asyncio.Event(), asyncio.Event()

    async def slow_and_failing(*_):
        halfway.set()
        await go_on.wait()
        raise RuntimeError("storage is down")

    async def flow():
        real = d1.execute

        async def execute(sql, params=None):
            if "INTO chapters" in sql and not go_on.is_set():
                await slow_and_failing()
            return await real(sql, params)

        monkeypatch.setattr(d1, "execute", execute)
        first = asyncio.create_task(_store("Dune"))
        await halfway.wait()
        with pytest.raises(novel_store.UploadInProgress):
            await _store("Dune")
        go_on.set()
        with pytest.raises(RuntimeError):
            await first
        assert await _library() == [] and r2.files == {}
        assert await _store("Dune") == "dune"   # at once: the failure cleaned up
        assert await _library() == ["dune"] and len(r2.files) == 5

    asyncio.run(flow())


def test_an_upload_that_was_taken_over_leaves_the_new_one_alone(env):
    d1, r2 = env

    async def flow():
        await _store("Dune")
        await novel_store._give_up(d1, "dune", "an older claim", None, list(r2.files))
        assert await _library() == ["dune"] and len(r2.files) == 5

    asyncio.run(flow())


def test_a_shorter_edition_replaces_a_cut_off_longer_one(env):
    d1, _ = env

    async def flow():
        await _store("Dune", chapters=9)
        d1.db.execute("UPDATE novels SET total_chapters = 0, updated_at = datetime('now', '-1 day')")
        d1.db.commit()
        await _store("Dune", chapters=5)
        assert d1.rows("SELECT COUNT(*) AS n FROM chapters")[0]["n"] == 5

    asyncio.run(flow())


def test_files_the_storage_refuses_to_delete_are_logged(env, monkeypatch):
    _, r2 = env
    logged = []
    monkeypatch.setattr(novel_store.logger, "error", lambda event, **info: logged.append(info))

    async def flow():
        await _store("Dune")
        r2.refuse = {"novels/dune/chapter_2.txt.gz"}
        await novels.delete_novel("dune", caller=ME)

    asyncio.run(flow())
    assert list(r2.files) == ["novels/dune/chapter_2.txt.gz"]
    assert [(i["novel"], i["files"], i["error"]) for i in logged] == [("dune", 1, "InternalError")]


def test_one_book_is_read_at_a_time(env, monkeypatch):
    monkeypatch.setattr(settings, "EPUB_PARSE_SECONDS", 0.5)

    async def flow():
        async with epub_process._turn():
            with pytest.raises(HTTPException) as exc:
                await _upload(_epub(3))
        return exc.value.status_code

    assert asyncio.run(flow()) == 503


def test_titles_in_other_scripts_get_their_own_ids(env):
    assert generate_slug("Les Misérables") == "les-mis-rables"   # existing ids don't change
    assert generate_slug("Dune") == "dune"
    slugs = [generate_slug(t) for t in ("महाभारत", "रामायण", "महाभारत 1", "रामायण 1", "!!!")]
    assert len(set(slugs)) == 5 and all(s.isascii() and len(s) > 8 for s in slugs)

    async def flow():
        first, second = await _store("महाभारत 1"), await _store("रामायण 1")
        assert first and second and first != second
        assert await _store("महाभारत 1") is None
        assert await novels.resolve_novel_id(env[0], first, username="reader") == first

    asyncio.run(flow())


def _epub(entries):
    """A small valid EPUB whose contents list points `entries` times into one file."""
    body = "".join(f'<h2 id="a{i}">T{i}</h2><p>{"word " * 40}</p>' for i in range(entries))
    points = "".join(
        f'<navPoint id="n{i}" playOrder="{i + 1}"><navLabel><text>T{i}</text></navLabel>'
        f'<content src="c.xhtml#a{i}"/></navPoint>' for i in range(entries))
    files = {
        "mimetype": "application/epub+zip",
        "META-INF/container.xml": '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles><rootfile full-path="c.opf" media-type="application/oebps-package+xml"/></rootfiles></container>',
        "c.opf": '<package xmlns="http://www.idpf.org/2007/opf" version="2.0" unique-identifier="i"><metadata xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>महाभारत</dc:title><dc:creator>A</dc:creator><dc:identifier id="i">x</dc:identifier><dc:language>hi</dc:language></metadata><manifest><item id="c" href="c.xhtml" media-type="application/xhtml+xml"/><item id="ncx" href="t.ncx" media-type="application/x-dtbncx+xml"/></manifest><spine toc="ncx"><itemref idref="c"/></spine></package>',
        "t.ncx": f'<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" version="2005-1"><head/><docTitle><text>t</text></docTitle><navMap>{points}</navMap></ncx>',
        "c.xhtml": f'<html xmlns="http://www.w3.org/1999/xhtml"><head><title>t</title></head><body>{body}<p><i>All italic here.</i></p></body></html>',
    }
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for name, text in files.items():
            z.writestr(name, text)
    return out.getvalue()


def _upload(data):
    book = tempfile.SpooledTemporaryFile(max_size=1024 * 1024)
    book.write(data)
    book.seek(0)
    return epub.upload_epub(UploadFile(book, filename="b.epub", size=len(data)), ME)


def test_reading_a_heavy_book_leaves_the_server_responsive(env, monkeypatch):
    async def flow():
        slowest, done = 0.0, asyncio.Event()

        async def other_requests():
            nonlocal slowest
            while not done.is_set():
                start = time.perf_counter()
                await asyncio.sleep(0.01)
                slowest = max(slowest, time.perf_counter() - start)

        watcher = asyncio.create_task(other_requests())
        result = await _upload(_epub(60))
        done.set()
        await watcher
        return result, slowest

    result, slowest = asyncio.run(flow())
    assert result.chapterCount == 60 and result.slug == generate_slug("महाभारत")
    assert slowest < 0.25
    italic = env[0].rows("SELECT italic_paragraphs AS i FROM chapters WHERE chapter_number = 60")
    assert italic[0]["i"] != "[]"   # survives the trip between processes

    monkeypatch.setattr(settings, "EPUB_PARSE_SECONDS", 0.2)
    with pytest.raises(HTTPException) as exc:
        asyncio.run(_upload(_epub(400)))
    assert exc.value.status_code == 400 and "too complex" in exc.value.detail


def test_wrong_passwords_are_limited_without_locking_the_owner_out(env, monkeypatch):
    monkeypatch.setattr(user, "verify_password", lambda given, stored: given == "right")
    monkeypatch.setattr(settings, "JWT_SECRET", "s" * 40)

    async def attempt(password, address="1.1.1.1", route=user.user_login):
        try:
            await route(UserLoginRequest(username="reader", password=password), address=address)
            return 200
        except HTTPException as e:
            return e.status_code

    async def flow():
        for _ in range(30):   # right ones never add up
            assert await attempt("right") == 200
        codes = [await attempt("wrong") for _ in range(12)]
        assert codes == [401] * 10 + [429] * 2
        assert await attempt("wrong", route=user.delete_account_web) == 429
        assert await attempt("right", address="2.2.2.2") == 200

    asyncio.run(flow())


def test_deleting_an_account_deletes_its_uploads_only(env):
    d1, r2 = env

    async def flow():
        await _store("Dune")
        await _store("Emma")
        await _store("Dune", user_id="u2")
        d1.db.execute("UPDATE novels SET is_public = 1 WHERE id = 'emma'")
        d1.db.commit()
        await user.delete_account(caller=ME)

    asyncio.run(flow())
    assert d1.rows("SELECT id, user_id FROM novels ORDER BY id") == [
        {"id": "dune-1", "user_id": "u2"}, {"id": "emma", "user_id": None}]
    assert {k.split("/")[1] for k in r2.files} == {"dune-1", "emma"}
    assert d1.rows("SELECT COUNT(*) AS n FROM chapters")[0]["n"] == 10
    assert [u["username"] for u in d1.rows("SELECT username FROM users")] == ["other"]


def test_a_deleted_accounts_token_never_opens_a_new_account_of_that_name(env, monkeypatch):
    d1, _ = env
    monkeypatch.setattr(settings, "JWT_SECRET", "s" * 40)
    request = types.SimpleNamespace(url=types.SimpleNamespace(path="/novels"))

    def signed_in(user_id):
        return types.SimpleNamespace(credentials=create_access_token(user_id, "reader"))

    async def flow():
        old = signed_in("u1")
        me = await deps.get_current_user(request, old)
        await user.delete_account(caller=me)
        d1.db.execute("INSERT INTO users (id, username, password) VALUES ('u3', 'reader', 'x')")
        d1.db.commit()
        with pytest.raises(HTTPException) as exc:
            await deps.get_current_user(request, old)
        assert exc.value.status_code == 401
        assert await deps.get_optional_user(old) is None
        assert (await deps.get_current_user(request, signed_in("u3"))).id == "u3"

        async def down(*_):
            raise RuntimeError("database is down")

        deps._seen_accounts.clear()
        monkeypatch.setattr(d1, "query", down)
        assert (await deps.get_current_user(request, signed_in("u3"))).id == "u3"

    asyncio.run(flow())


def test_a_public_book_opens_while_an_own_copy_of_it_is_unfinished(env, monkeypatch):
    """The library hides the unfinished copy, so the shared slug and title mean
    the public book, for its recorded audio too."""
    d1, _ = env
    for name in ("CF_ACCOUNT_ID", "D1_DATABASE_ID", "CF_API_TOKEN"):
        monkeypatch.setattr(settings, name, "x", raising=False)
    monkeypatch.setattr(student_audio, "get_d1_client", lambda: d1)

    async def flow():
        await _store("Dune", user_id=None)
        d1.db.execute("UPDATE novels SET is_public = 1")
        d1.db.commit()
        assert await _store("Dune") == "dune-1"
        assert await novels.resolve_novel_id(d1, "dune", username="reader") == "dune-1"
        d1.db.execute("UPDATE novels SET total_chapters = 0 WHERE id = 'dune-1'")
        d1.db.commit()
        assert await _library() == ["dune"]
        for name in ("dune", "Dune"):
            assert await novels.resolve_novel_id(d1, name, username="reader") == "dune"
        assert await student_audio._resolve_caller_student_slug("dune", ME) == "dune"

    asyncio.run(flow())


def test_two_listed_books_whose_titles_give_one_slug_both_open(env):
    d1, _ = env

    async def flow():
        await _store("Alice\u2019s Adventures", user_id=None)
        d1.db.execute("UPDATE novels SET is_public = 1")
        d1.db.commit()
        assert await _store("Alice's Adventures") == "alice-s-adventures-1"
        listed = await _library()
        assert sorted(listed) == ["alice-s-adventures", "alice-s-adventures-1"]
        for slug in listed:
            assert await novels.resolve_novel_id(d1, slug, username="reader") == slug

    asyncio.run(flow())
