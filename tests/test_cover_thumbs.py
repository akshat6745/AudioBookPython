"""Cover thumbnails: sizing, WebP output, caching, ETag/304, invalidation."""
import asyncio
import io
import time

import pytest
from PIL import Image

from app.api import epub
from app.core.local_d1 import LocalD1Client


def _jpeg(w=1824, h=2726) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (w, h), (120, 80, 40)).save(out, format="JPEG", quality=90)
    return out.getvalue()


def _run(coro):
    return asyncio.run(coro)


@pytest.fixture(autouse=True)
def clear_cache():
    epub._thumb_cache.clear()
    epub._public_books.clear()
    yield
    epub._thumb_cache.clear()
    epub._public_books.clear()


@pytest.mark.parametrize("asked,got", [(1, 160), (160, 160), (200, 240), (320, 320), (321, 480), (4000, 480)])
def test_width_snaps_to_allowed_sizes(asked, got):
    assert epub._snap_width(asked) == got


def test_thumbnail_is_small_webp_with_same_aspect():
    original = _jpeg()
    thumb = epub._make_thumbnail(original, 240)
    with Image.open(io.BytesIO(thumb)) as im:
        assert im.format == "WEBP"
        assert im.width == 240
        assert abs(im.height - round(2726 * 240 / 1824)) <= 1
    assert len(thumb) < len(original) / 5


def test_small_original_is_not_upscaled():
    thumb = epub._make_thumbnail(_jpeg(200, 300), 480)
    with Image.open(io.BytesIO(thumb)) as im:
        assert im.width == 200


def _wire(monkeypatch, r2: dict, original=None):
    calls = {"get": [], "put": []}

    def fake_get(key):
        calls["get"].append(key)
        return r2.get(key)

    def fake_put(key, data, ct):
        calls["put"].append(key)
        r2[key] = (data, ct)

    async def fake_original(novel_id):
        return original or _jpeg(), "image/jpeg"

    d1 = LocalD1Client(":memory:")
    d1.db.executemany("INSERT INTO novels (id, title, is_public) VALUES (?, ?, 1)",
                      [(book, book) for book in ("wok", "n0", "n1", "n2", "n3", "n4")])
    d1.db.commit()
    monkeypatch.setattr(epub, "get_d1_client", lambda: d1)
    monkeypatch.setattr(epub, "_r2_get", fake_get)
    monkeypatch.setattr(epub, "_r2_put", fake_put)
    monkeypatch.setattr(epub, "_original_cover", fake_original)
    return calls


def test_thumbnail_is_built_once_then_served_from_memory(monkeypatch):
    r2 = {}
    calls = _wire(monkeypatch, r2)
    first = _run(epub.get_novel_cover("wok", w=240, if_none_match=None))
    assert first.media_type == "image/webp"
    assert calls["put"] == ["covers/wok.png.w240.webp"]
    assert "max-age=86400" in first.headers["cache-control"]
    second = _run(epub.get_novel_cover("wok", w=240, if_none_match=None))
    assert second.body == first.body
    assert len(calls["get"]) == 1  # second request never touched R2


def test_thumbnail_comes_from_r2_after_a_restart(monkeypatch):
    r2 = {"covers/wok.png.w320.webp": (b"cached-webp", "image/webp")}
    calls = _wire(monkeypatch, r2)
    resp = _run(epub.get_novel_cover("wok", w=300, if_none_match=None))
    assert resp.body == b"cached-webp"
    assert calls["put"] == []


def test_matching_etag_returns_304(monkeypatch):
    _wire(monkeypatch, {})
    resp = _run(epub.get_novel_cover("wok", w=240, if_none_match=None))
    tag = resp.headers["etag"]
    again = _run(epub.get_novel_cover("wok", w=240, if_none_match=tag))
    assert again.status_code == 304
    assert again.body == b""


def test_original_still_served_without_w(monkeypatch):
    _wire(monkeypatch, {}, original=b"orig-bytes")
    resp = _run(epub.get_novel_cover("wok", w=None, if_none_match=None))
    assert resp.body == b"orig-bytes"
    assert resp.media_type == "image/jpeg"


def test_lru_is_bounded(monkeypatch):
    _wire(monkeypatch, {})
    monkeypatch.setattr(epub, "_THUMB_CACHE_MAX", 3)
    for i in range(5):
        _run(epub.get_novel_cover(f"n{i}", w=160, if_none_match=None))
    assert list(epub._thumb_cache) == ["n2@160", "n3@160", "n4@160"]


def test_expired_cache_entry_is_refetched(monkeypatch):
    calls = _wire(monkeypatch, {})
    _run(epub.get_novel_cover("wok", w=240, if_none_match=None))
    data, ct, _ = epub._thumb_cache["wok@240"]
    epub._thumb_cache["wok@240"] = (data, ct, time.monotonic() - epub._THUMB_CACHE_TTL - 1)  # long ago
    _run(epub.get_novel_cover("wok", w=240, if_none_match=None))
    assert len(calls["get"]) == 2


def test_evict_drops_every_width():
    for w in epub._THUMB_WIDTHS:
        epub._thumb_cache[f"wok@{w}"] = (b"x", "image/webp", 1e18)
    epub._thumb_cache["other@240"] = (b"y", "image/webp", 1e18)
    epub._evict_thumbs("wok")
    assert list(epub._thumb_cache) == ["other@240"]


def test_covers_replaced_in_bulk_show_in_the_small_sizes(monkeypatch):
    from fastapi import UploadFile
    from starlette.datastructures import Headers

    from app.services import novel_store

    class R2:
        files = {"covers/dune.png": _jpeg(400, 600), "covers/dune.png.w240.webp": b"old"}

        def put_object(self, Bucket, Key, Body, **_):
            self.files[Key] = Body

        def delete_objects(self, Bucket, Delete):
            for o in Delete["Objects"]:
                self.files.pop(o["Key"], None)

    d1, r2 = LocalD1Client(":memory:"), R2()
    d1.db.execute("INSERT INTO novels (id, title) VALUES ('dune', 'Dune')")
    d1.db.commit()
    monkeypatch.setattr(epub, "get_d1_client", lambda: d1)
    for module in (epub, novel_store):
        monkeypatch.setattr(module, "_r2_client", lambda: r2)
        monkeypatch.setattr(module, "_r2_bucket", lambda: "b")
    epub._thumb_cache["dune@240"] = (b"old", "image/webp", time.monotonic())

    new = UploadFile(io.BytesIO(b"new"), filename="dune.jpg",
                     headers=Headers({"content-type": "image/jpeg"}))
    reply = _run(epub.bulk_upload_covers([new], caller=None))
    assert reply["uploaded"] == 1
    assert r2.files == {"covers/dune.png": b"new"} and not epub._thumb_cache
