"""Who may change covers, and the sign-up and upload limits (no network)."""

import asyncio
import inspect
import io
import types
import zipfile

import pytest
from fastapi import HTTPException, UploadFile
from starlette.datastructures import Headers

from app.api import epub, user
from app.api.deps import AuthenticatedUser, require_admin
from app.core import rate_limit
from app.core.settings import settings


def _run(coro):
    return asyncio.run(coro)


def _caller(name="reader"):
    return AuthenticatedUser(id=f"id-{name}", username=name)


def _dependency(function):
    return inspect.signature(function).parameters["caller"].default.dependency


def _request(forwarded=None, host="10.0.0.2"):
    headers = [(b"x-forwarded-for", forwarded.encode())] if forwarded else []
    return types.SimpleNamespace(headers=Headers(raw=headers), client=types.SimpleNamespace(host=host))


def _zip(files):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in files.items():
            z.writestr(name, data)
    return out.getvalue()


class _D1:
    def __init__(self, owner):
        self.owner, self.updates = owner, []

    async def query(self, sql, params=None):
        if "FROM users" in sql:
            return [{"id": f"id-{params[0]}"}]
        return [{"id": params[0], "user_id": self.owner}]

    async def execute(self, sql, params=None):
        self.updates.append(params)


@pytest.fixture
def covers(monkeypatch):
    stored = []
    r2 = types.SimpleNamespace(put_object=lambda **kw: stored.append(kw["Key"]))
    monkeypatch.setattr(epub, "_r2_client", lambda: r2)
    monkeypatch.setattr(epub, "_r2_bucket", lambda: "test")
    monkeypatch.setattr(epub, "delete_cover_thumbs", lambda slug: None)
    monkeypatch.setattr(settings, "ADMIN_USERS", " Boss , other")

    def change(owner, caller):
        monkeypatch.setattr(epub, "get_d1_client", lambda: _D1(owner))
        file = UploadFile(io.BytesIO(b"img"), filename="c.png", headers=Headers({"content-type": "image/png"}))
        return _run(epub.upload_novel_cover("dracula", file, caller))

    return types.SimpleNamespace(change=change, stored=stored)


def test_bulk_cover_routes_are_admin_only(monkeypatch):
    assert _dependency(epub.bulk_upload_covers) is require_admin
    assert _dependency(epub.generate_all_covers) is require_admin

    monkeypatch.setattr(settings, "ADMIN_USERS", "")
    with pytest.raises(HTTPException) as exc:
        _run(require_admin(_caller("boss")))
    assert exc.value.status_code == 403

    monkeypatch.setattr(settings, "ADMIN_USERS", "Boss")
    assert _run(require_admin(_caller("boss"))).username == "boss"


@pytest.mark.parametrize("owner", [None, "id-someone"])
def test_a_reader_cannot_change_a_cover_that_is_not_theirs(covers, owner):
    with pytest.raises(HTTPException) as exc:
        covers.change(owner, _caller("reader"))
    assert exc.value.status_code == 403
    assert covers.stored == []


def test_the_owner_and_an_admin_can_change_a_cover(covers):
    covers.change("id-reader", _caller("reader"))
    covers.change(None, _caller("boss"))
    assert len(covers.stored) == 2


def test_the_address_is_the_one_the_proxy_wrote():
    assert rate_limit.client_address(_request("1.1.1.1, 203.0.113.9")) == "203.0.113.9"
    assert rate_limit.client_address(_request()) == "10.0.0.2"
    a = rate_limit.client_address(_request("2001:db8:1:2::1"))
    assert a == rate_limit.client_address(_request("2001:db8:1:2:ffff::9"))
    assert a != rate_limit.client_address(_request("2001:db8:1:3::1"))


def test_sign_ups_are_limited_per_address():
    route = next(r for r in user.router.routes if getattr(r, "path", "") == "/register")
    assert [d.dependency for d in route.dependencies] == [user._register_rate_limit]
    rate_limit.limiter.clear()
    try:
        for _ in range(settings.REGISTER_RATE_LIMIT_REQUESTS):
            _run(user._register_rate_limit(_request("203.0.113.9")))
        with pytest.raises(HTTPException) as exc:
            _run(user._register_rate_limit(_request("9.9.9.9, 203.0.113.9")))
        assert exc.value.status_code == 429
        _run(user._register_rate_limit(_request("203.0.113.10")))
    finally:
        rate_limit.limiter.clear()


def test_uploads_are_limited_in_number_and_size(monkeypatch):
    assert _dependency(epub.upload_epub) is epub._upload_rate_limit
    monkeypatch.setattr(epub, "parse_epub_content", lambda content: pytest.fail("parsed"))

    def upload(data, size=None):
        file = UploadFile(io.BytesIO(data), filename="b.epub", size=size or len(data))
        with pytest.raises(HTTPException) as exc:
            _run(epub.upload_epub(file, _caller()))
        return exc.value.status_code

    assert upload(b"x", size=settings.MAX_EPUB_MB * 1024 * 1024 + 1) == 413
    assert upload(b"not a zip") == 400
    monkeypatch.setattr(settings, "MAX_EPUB_UNPACKED_MB", 1)
    assert upload(_zip({"a.xhtml": b"0" * (2 * 1024 * 1024)})) == 413


def test_a_normal_epub_passes_the_check():
    epub._check_epub(_zip({"mimetype": b"application/epub+zip"}))
