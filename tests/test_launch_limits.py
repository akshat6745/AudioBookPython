"""Who may change covers, and the sign-up and upload limits (no network)."""

import asyncio
import inspect
import io
import sys
import tempfile
import types
import zipfile
from pathlib import Path

import pytest
from fastapi import HTTPException, UploadFile
from pydantic import ValidationError
from starlette.datastructures import Headers

from app.api import epub, user
from app.api.deps import AuthenticatedUser, require_admin
from app.core import rate_limit
from app.core.local_d1 import LocalD1Client
from app.core.settings import settings
from app.models.schemas import FeedbackRequest


def _run(coro):
    return asyncio.run(coro)


def _caller(name="reader"):
    return AuthenticatedUser(id=f"id-{name}", username=name)


def _dependency(function):
    return inspect.signature(function).parameters["caller"].default.dependency


def _request(forwarded=None, host="10.0.0.2"):
    headers = [(b"x-forwarded-for", forwarded.encode())] if forwarded else []
    return types.SimpleNamespace(headers=Headers(raw=headers), client=types.SimpleNamespace(host=host))


def _on_disk(data):
    """An upload as the web framework hands it over."""
    out = tempfile.SpooledTemporaryFile(max_size=1024 * 1024)
    out.write(data)
    out.seek(0)
    return out


def _zip(files):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in files.items():
            z.writestr(name, data)
    return out.getvalue()


def test_only_admins_can_change_any_cover(monkeypatch):
    for route in (epub.upload_novel_cover, epub.bulk_upload_covers, epub.generate_all_covers):
        assert _dependency(route) is require_admin

    monkeypatch.setattr(settings, "ADMIN_USERS", "")
    with pytest.raises(HTTPException) as exc:
        _run(require_admin(_caller("boss")))
    assert exc.value.status_code == 403

    monkeypatch.setattr(settings, "ADMIN_USERS", " Boss , other")
    assert _run(require_admin(_caller("Boss"))).username == "Boss"
    for look_alike in ("boss", "BOSS", "Bo\u017fs"):   # the last one is a long s
        with pytest.raises(HTTPException):
            _run(require_admin(_caller(look_alike)))
    with pytest.raises(HTTPException):
        _run(require_admin(_caller("reader")))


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
    monkeypatch.setattr(epub, "parse_epub", lambda content: pytest.fail("parsed"))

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
    epub._check_epub(io.BytesIO(_zip({"META-INF/container.xml": b"<container/>"})))


def test_files_that_are_not_readable_epubs_get_a_clear_400():
    with pytest.raises(HTTPException) as exc:
        epub._check_epub(io.BytesIO(_zip({"hi.txt": b"x"})))
    assert exc.value.status_code == 400

    # Capitals in the name are fine; the damaged contents are what's refused.
    damaged = _zip({"META-INF/container.xml": b"<container/>"})
    book = UploadFile(filename="BOOK.EPUB", file=_on_disk(damaged), size=len(damaged))
    with pytest.raises(HTTPException) as exc:
        _run(epub.upload_epub(file=book, caller=_caller()))
    assert exc.value.status_code == 400 and "damaged" in exc.value.detail


def test_feedback_is_stored_read_back_and_deleted_with_the_account(monkeypatch):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import read_feedback

    d1 = LocalD1Client(":memory:")
    monkeypatch.setattr(user, "get_d1_client", lambda: d1)
    assert _dependency(user.send_feedback) is user._feedback_rate_limit

    async def flow():
        await d1.execute("INSERT INTO users (username, password) VALUES ('reader', 'x')")
        await user.send_feedback(
            FeedbackRequest(kind="bug", message="  It broke\x1b[2J  ", page="/novels"), _caller()
        )
        with pytest.raises(HTTPException) as exc:
            await user.send_feedback(FeedbackRequest(message="   "), _caller())
        assert exc.value.status_code == 422
        rows = await read_feedback.fetch(d1, 1)
        await user.delete_account(caller=_caller())
        return rows, await read_feedback.fetch(d1, 1)

    before, after = _run(flow())
    assert [(r["kind"], r["username"], r["page"]) for r in before] == [("bug", "reader", "/novels")]
    text = read_feedback.show(before, 1)
    assert "It broke" in text and "\x1b" not in text
    assert after == []


def test_feedback_has_a_known_kind_and_a_length_limit():
    for bad in ({"message": "x" * 2001}, {"message": ""}, {"message": "x", "kind": "spam"}):
        with pytest.raises(ValidationError):
            FeedbackRequest(**bad)
