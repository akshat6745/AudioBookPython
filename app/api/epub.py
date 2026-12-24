from fastapi import APIRouter, UploadFile, HTTPException, Depends, Header, Query
from fastapi.concurrency import run_in_threadpool
from collections import OrderedDict
from PIL import Image
import hashlib
import io
import time
import zipfile
from typing import Optional
from fastapi.responses import Response
from app.api.deps import AuthenticatedUser, get_current_user, get_optional_user, require_admin
from app.core.rate_limit import rate_limit
from app.core.settings import settings
from app.models.schemas import NovelUploadResponse, ImageInfo, NovelImagesResponse
from app.services.epub_process import EpubBusy, EpubTimeout, parse_epub
from app.core.supabase_client import get_supabase_client   # still used for epub_images only
from app.core.d1_client import get_d1_client
from app.services.cloudflare_service import _r2_client, _r2_bucket
from app.services.import_cleanup import tidy_chapters
from app.services.novel_store import (
    COVER_THUMB_WIDTHS,
    cover_r2_key,
    cover_thumb_r2_key,
    UploadInProgress,
    delete_cover_thumbs,
    store_novel,
)
from app.services.cover_generator import generate_cover
from botocore.exceptions import ClientError
import re
import gzip
import base64
import structlog

router = APIRouter()
logger = structlog.get_logger()

_upload_rate_limit = rate_limit(
    "upload",
    limit=settings.UPLOAD_RATE_LIMIT_REQUESTS,
    window_seconds=settings.UPLOAD_RATE_LIMIT_WINDOW_SECONDS,
)

# Cache slug → Supabase novel UUID. Mapping is effectively immutable per novel,
# so an unbounded dict is fine in practice (one entry per novel).
_slug_uuid_cache: dict[str, str] = {}


def _resolve_supabase_novel_id(supabase, novel_id: str) -> Optional[str]:
    """Resolve a slug-or-UUID to the Supabase novel UUID, with in-memory caching."""
    if re.match(r'^[0-9a-f]{8}-[0-9a-f]{4}', novel_id, re.I):
        return novel_id
    cached = _slug_uuid_cache.get(novel_id)
    if cached:
        return cached
    res = supabase.table('novels').select('id').eq('slug', novel_id).execute()
    if res.data:
        actual_id = res.data[0]['id']
        _slug_uuid_cache[novel_id] = actual_id
        return actual_id
    return None


def _check_epub(book_file) -> None:
    """Refuse a file that is not an EPUB, or would not fit in memory unpacked."""
    try:
        with zipfile.ZipFile(book_file) as book:
            unpacked = sum(entry.file_size for entry in book.infolist())
            is_book = "META-INF/container.xml" in book.namelist()
    except zipfile.BadZipFile:
        raise HTTPException(status_code=400, detail="This file isn't a valid EPUB")
    if unpacked > settings.MAX_EPUB_UNPACKED_MB * 1024 * 1024:
        raise HTTPException(status_code=413, detail="This EPUB is too large")
    if not is_book:
        raise HTTPException(status_code=400, detail="This file isn't a valid EPUB")


# ── EPUB Upload ───────────────────────────────────────────────────────────────

@router.post("/upload-epub", response_model=NovelUploadResponse)
async def upload_epub(
    file: UploadFile,
    caller: AuthenticatedUser = Depends(_upload_rate_limit),
):
    """
    Upload and parse an EPUB file.
    Novel metadata → Cloudflare D1
    Chapter text content → Cloudflare R2 (gzip compressed)
    Images → Supabase (binary blobs, unchanged)
    """
    if not (file.filename or "").lower().endswith('.epub'):
        raise HTTPException(status_code=400, detail="File must be an EPUB file")
    if (file.size or 0) > settings.MAX_EPUB_MB * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail=f"This EPUB is too large. The limit is {settings.MAX_EPUB_MB} MB.",
        )

    try:
        # The file stays on disk: the server has no memory to spare for it.
        _check_epub(file.file)
        try:
            novel, chapters, images, cover_image = await parse_epub(file.file)
        except EpubBusy:
            raise HTTPException(
                status_code=503,
                detail="Other books are being added right now. Please try again in a few minutes.",
            )
        except EpubTimeout:
            logger.error("EPUB took too long to read", bytes=file.size)
            raise HTTPException(
                status_code=400,
                detail="This EPUB is too complex to read.",
            )
        except Exception as e:
            logger.error("EPUB could not be parsed", error=str(e))
            raise HTTPException(
                status_code=400,
                detail="We couldn't read this EPUB. The file may be damaged.",
            )

        if not chapters:
            raise HTTPException(status_code=400, detail="We couldn't find any text in this EPUB.")

        # ── Resolve user_id from the authenticated caller ─────────────────────
        # Looked up rather than taken from the token's `sub`: this becomes a
        # novels.user_id foreign key, and D1 does not enforce FKs, so a stale
        # id would silently create an orphaned novel.
        d1 = get_d1_client()
        user_rows = await d1.query(
            "SELECT id FROM users WHERE username = ? COLLATE NOCASE", [caller.username]
        )
        if not user_rows:
            raise HTTPException(status_code=401, detail="Not authenticated")
        user_id = user_rows[0]["id"]

        chapter_count = len(tidy_chapters(chapters))   # as store_novel stores them
        slug = await store_novel(
            novel, chapters, cover_image, user_id=user_id, is_public=False
        )
        if slug is None:
            return NovelUploadResponse(
                title=novel.title,
                author=novel.author,
                chapterCount=chapter_count,
                message="Novel already exists in the database"
            )

        # ── Images still go to Supabase (binary blobs) ───────────────────────
        if images:
            try:
                supabase = get_supabase_client()
                # Resolve int novel ID from Supabase (needed for FK)
                novel_sb = supabase.table('novels').select('id').eq('slug', slug).execute()
                supabase_novel_id = novel_sb.data[0]['id'] if novel_sb.data else None

                if supabase_novel_id:
                    img_batch_size = 10
                    images_data = [
                        {
                            "novel_id":      supabase_novel_id,
                            "image_id":      img["id"],
                            "original_path": img.get("originalPath"),
                            "content_type":  img.get("contentType"),
                            "size":          img.get("size"),
                            "data":          img.get("data"),
                        }
                        for img in images
                    ]
                    for i in range(0, len(images_data), img_batch_size):
                        supabase.table('epub_images').insert(images_data[i:i+img_batch_size]).execute()
                    logger.info("Stored images in Supabase", count=len(images))
            except Exception as img_err:
                logger.error("Error storing images", error=str(img_err))
                # Don't fail the whole upload for image errors

        return NovelUploadResponse(
            id=slug,
            slug=slug,
            title=novel.title,
            author=novel.author,
            chapterCount=chapter_count,
            message=f"Novel uploaded to D1 + R2 with {len(images)} images"
        )

    except HTTPException:
        raise
    except UploadInProgress:
        raise HTTPException(
            status_code=409,
            detail="This book is still being added. Check your library in a few minutes.",
        )
    except Exception as e:
        logger.error("Error processing EPUB file", error=str(e))
        raise HTTPException(
            status_code=500,
            detail="We couldn't save this book. Nothing was added, so you can try again.",
        )
    finally:
        await file.close()


# ── Who may see a book's pictures ─────────────────────────────────────────────

# Book id -> when it was last seen to be public, so the covers of the public
# library don't each cost a database round trip.
_public_books: dict[str, float] = {}
_PUBLIC_BOOK_TTL = 3600
# Never from a shared cache, and asked again each time: the next person to use
# this browser may not be the owner.
_PRIVATE_CACHE = "private, no-cache"


async def _is_public_book(novel_id: str, caller: Optional[AuthenticatedUser]) -> Optional[bool]:
    """True for a public (or unowned) book, False for the caller's own private
    one, None when the book is unknown. Someone else's private book is a 404,
    like one that doesn't exist: its title alone says what they read."""
    now = time.monotonic()
    if now - _public_books.get(novel_id, -_PUBLIC_BOOK_TTL) < _PUBLIC_BOOK_TTL:
        return True
    rows = await get_d1_client().query(
        "SELECT user_id, is_public FROM novels WHERE id = ?", [novel_id])
    if not rows:
        return None
    owner = rows[0].get("user_id")
    if rows[0].get("is_public") or owner is None:
        if len(_public_books) > 10_000:
            _public_books.clear()
        _public_books[novel_id] = now
        return True
    if not isinstance(caller, AuthenticatedUser) or caller.id != owner:
        raise HTTPException(status_code=404, detail="Novel not found")
    return False


# ── Image routes (still Supabase — images are binary blobs) ──────────────────

@router.get("/novel/{novel_id}/image/{image_id}")
async def get_novel_image(
    novel_id: str,
    image_id: str,
    caller: Optional[AuthenticatedUser] = Depends(get_optional_user),
):
    """Retrieve a single image from Supabase."""
    try:
        private = await _is_public_book(novel_id, caller) is False
        supabase = get_supabase_client()

        actual_id = _resolve_supabase_novel_id(supabase, novel_id)
        if actual_id is None:
            raise HTTPException(status_code=404, detail="Novel not found")

        result = supabase.table('epub_images').select('*').eq('novel_id', actual_id).eq('image_id', image_id).execute()
        if not result.data:
            raise HTTPException(status_code=404, detail="Image not found")

        image_data = result.data[0]
        try:
            image_bytes = base64.b64decode(image_data["data"])
        except Exception:
            raise HTTPException(status_code=500, detail="Error decoding image data")

        return Response(
            content=image_bytes,
            media_type=image_data.get("content_type", "image/jpeg"),
            headers={
                "Cache-Control": _PRIVATE_CACHE if private else "public, max-age=3600",
                "Content-Disposition": f"inline; filename=\"{image_data.get('original_path', 'image')}\"",
            }
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retrieving image: {str(e)}")


@router.get("/novel/{novel_id}/images", response_model=NovelImagesResponse)
async def get_novel_images_list(
    novel_id: str,
    caller: Optional[AuthenticatedUser] = Depends(get_optional_user),
):
    """List all images for a novel."""
    try:
        await _is_public_book(novel_id, caller)
        supabase = get_supabase_client()

        actual_id = _resolve_supabase_novel_id(supabase, novel_id)
        if actual_id is None:
            raise HTTPException(status_code=404, detail="Novel not found")

        result = supabase.table('epub_images').select(
            'image_id, original_path, content_type, size'
        ).eq('novel_id', actual_id).execute()

        images = [
            ImageInfo(
                id=img["image_id"],
                originalPath=img.get("original_path"),
                contentType=img.get("content_type"),
                size=img.get("size"),
                url=f"/novel/{novel_id}/image/{img['image_id']}",
            )
            for img in result.data
        ]

        return NovelImagesResponse(novelId=novel_id, images=images, count=len(images))
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retrieving images list: {str(e)}")


# ── Novel Cover (generated + cached in R2) ────────────────────────────────────

# Thumbnails: the clients show covers at <= ~240 css px, but originals are
# up to 1824x2726 (~20 MB of RAM each once a browser decodes them). Serve a
# resized WebP instead, cached in R2 and in a small in-process LRU so a page
# of covers doesn't cost one slow R2 round trip each.
_THUMB_WIDTHS = COVER_THUMB_WIDTHS
_THUMB_CACHE_MAX = 256  # ~25 KB each → a few MB of RAM at most
# Per worker process; entries expire so a re-uploaded cover shows up on every
# worker within the TTL even though only one worker handled the upload.
_THUMB_CACHE_TTL = 3600
_thumb_cache: "OrderedDict[str, tuple[bytes, str, float]]" = OrderedDict()
# A day fresh, then revalidated with the ETag (a cheap 304).
_PUBLIC_COVER_CACHE = "public, max-age=86400, stale-while-revalidate=604800"


def _evict_thumbs(novel_id: str) -> None:
    for w in _THUMB_WIDTHS:
        _thumb_cache.pop(f"{novel_id}@{w}", None)


def _snap_width(w: int) -> int:
    for allowed in _THUMB_WIDTHS:
        if w <= allowed:
            return allowed
    return _THUMB_WIDTHS[-1]


def _make_thumbnail(image_bytes: bytes, width: int) -> bytes:
    with Image.open(io.BytesIO(image_bytes)) as im:
        im = im.convert("RGB")
        if im.width > width:
            height = round(im.height * width / im.width)
            im = im.resize((width, height), Image.LANCZOS)
        out = io.BytesIO()
        im.save(out, format="WEBP", quality=78, method=4)
        return out.getvalue()


def _etag(data: bytes) -> str:
    return '"' + hashlib.sha1(data).hexdigest()[:16] + '"'


def _cover_response(data: bytes, media_type: str, if_none_match: Optional[str],
                    public: bool) -> Response:
    tag = _etag(data)
    headers = {"Cache-Control": _PUBLIC_COVER_CACHE if public else _PRIVATE_CACHE, "ETag": tag}
    if if_none_match and tag in if_none_match:
        return Response(status_code=304, headers=headers)
    return Response(content=data, media_type=media_type, headers=headers)


def _r2_get(key: str) -> Optional[tuple[bytes, str]]:
    try:
        obj = _r2_client().get_object(Bucket=_r2_bucket(), Key=key)
        return obj["Body"].read(), obj.get("ContentType", "image/png")
    except ClientError as e:
        if e.response["Error"]["Code"] in ("NoSuchKey", "404"):
            return None
        raise   # a passing failure: "no cover" would replace the real one


def _r2_put(key: str, data: bytes, content_type: str) -> None:
    _r2_client().put_object(Bucket=_r2_bucket(), Key=key, Body=data, ContentType=content_type)


async def _original_cover(novel_id: str) -> tuple[bytes, str]:
    """The full-size cover from R2, generating (and caching) one if missing."""
    r2_key = cover_r2_key(novel_id)
    # boto3 is blocking: keep it off the event loop.
    found = await run_in_threadpool(_r2_get, r2_key)
    if found:
        return found

    d1 = get_d1_client()
    rows = await d1.query("SELECT title, author FROM novels WHERE id = ?", [novel_id])
    if not rows:
        raise HTTPException(status_code=404, detail="Novel not found")

    image_bytes = await run_in_threadpool(generate_cover, rows[0]["title"], rows[0].get("author"))
    try:
        await run_in_threadpool(_r2_put, r2_key, image_bytes, "image/png")
        await d1.execute("UPDATE novels SET cover_url = ? WHERE id = ?", [r2_key, novel_id])
        logger.info("Generated and cached cover", novel=novel_id)
    except Exception as upload_err:
        logger.warning("Failed to cache cover in R2", error=str(upload_err))
    return image_bytes, "image/png"


@router.get("/novel/{novel_id}/cover")
async def get_novel_cover(
    novel_id: str,
    w: Optional[int] = Query(default=None, ge=1, le=4000),
    if_none_match: Optional[str] = Header(default=None),
    caller: Optional[AuthenticatedUser] = Depends(get_optional_user),
):
    """
    Return a cover image for the novel. If none exists in R2 one is generated.
    `?w=` returns a WebP thumbnail at the nearest of 160/240/320/480 px wide.
    Public books need no sign-in; a private book's cover needs its owner's.
    """
    try:
        public = await _is_public_book(novel_id, caller)
        if public is None:
            raise HTTPException(status_code=404, detail="Novel not found")
        if w is None:
            data, media_type = await _original_cover(novel_id)
            return _cover_response(data, media_type, if_none_match, public)

        width = _snap_width(w)
        cache_key = f"{novel_id}@{width}"
        hit = _thumb_cache.get(cache_key)
        if hit and time.monotonic() - hit[2] < _THUMB_CACHE_TTL:
            _thumb_cache.move_to_end(cache_key)
            return _cover_response(hit[0], hit[1], if_none_match, public)

        thumb_key = cover_thumb_r2_key(novel_id, width)
        found = await run_in_threadpool(_r2_get, thumb_key)
        if found:
            data = found[0]
        else:
            original, _ = await _original_cover(novel_id)
            data = await run_in_threadpool(_make_thumbnail, original, width)
            try:
                await run_in_threadpool(_r2_put, thumb_key, data, "image/webp")
            except Exception as upload_err:
                logger.warning("Failed to cache cover thumbnail", error=str(upload_err))

        _thumb_cache[cache_key] = (data, "image/webp", time.monotonic())
        _thumb_cache.move_to_end(cache_key)
        if len(_thumb_cache) > _THUMB_CACHE_MAX:
            _thumb_cache.popitem(last=False)
        return _cover_response(data, "image/webp", if_none_match, public)
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Error serving cover", novel=novel_id, error=str(e))
        raise HTTPException(status_code=500, detail="Error serving cover")


@router.post("/generate-all-covers")
async def generate_all_covers(caller: AuthenticatedUser = Depends(require_admin)):
    """Generate and cache cover images for all novels that don't have one yet."""
    try:
        d1 = get_d1_client()
        rows = await d1.query(
            "SELECT id, title, author FROM novels WHERE cover_url IS NULL OR cover_url = ''"
        )

        generated = []
        for row in rows:
            slug = row["id"]
            r2_key = cover_r2_key(slug)

            image_bytes = generate_cover(row["title"], row.get("author"))
            _r2_client().put_object(
                Bucket=_r2_bucket(),
                Key=r2_key,
                Body=image_bytes,
                ContentType="image/png",
            )
            await d1.execute(
                "UPDATE novels SET cover_url = ? WHERE id = ?",
                [r2_key, slug],
            )
            generated.append(slug)
            logger.info("Generated cover", novel=slug)

        return {"generated": len(generated), "novels": generated}
    except Exception as e:
        logger.error("Error generating covers", error=str(e))
        raise HTTPException(status_code=500, detail=f"Error generating covers: {str(e)}")


@router.put("/novel/{novel_id}/cover")
async def upload_novel_cover(
    novel_id: str,
    file: UploadFile,
    caller: AuthenticatedUser = Depends(require_admin),
):
    """Replace a novel's cover. Admins only; accepts JPEG/PNG."""
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image (JPEG/PNG)")

    try:
        d1 = get_d1_client()
        rows = await d1.query("SELECT id FROM novels WHERE id = ?", [novel_id])
        if not rows:
            raise HTTPException(status_code=404, detail="Novel not found")

        image_bytes = await file.read()
        r2_key = cover_r2_key(novel_id)

        _r2_client().put_object(
            Bucket=_r2_bucket(),
            Key=r2_key,
            Body=image_bytes,
            ContentType=file.content_type,
        )

        await d1.execute(
            "UPDATE novels SET cover_url = ? WHERE id = ?",
            [r2_key, novel_id],
        )
        await run_in_threadpool(delete_cover_thumbs, novel_id)
        _evict_thumbs(novel_id)

        logger.info("Uploaded custom cover", novel=novel_id, size=len(image_bytes))
        return {"message": "Cover uploaded", "novel": novel_id}
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Error uploading cover", novel=novel_id, error=str(e))
        raise HTTPException(status_code=500, detail=f"Error uploading cover: {str(e)}")
    finally:
        await file.close()


@router.post("/upload-covers")
async def bulk_upload_covers(
    files: list[UploadFile],
    caller: AuthenticatedUser = Depends(require_admin),
):
    """
    Bulk upload cover images. Each file must be named {novel-slug}.jpg or {novel-slug}.png.
    The filename (without extension) is used to match the novel.
    """
    try:
        d1 = get_d1_client()
        results = []

        for file in files:
            fname = file.filename or ""
            slug = fname.rsplit(".", 1)[0] if "." in fname else fname

            rows = await d1.query("SELECT id FROM novels WHERE id = ?", [slug])
            if not rows:
                results.append({"novel": slug, "status": "not_found"})
                await file.close()
                continue

            image_bytes = await file.read()
            r2_key = cover_r2_key(slug)

            _r2_client().put_object(
                Bucket=_r2_bucket(),
                Key=r2_key,
                Body=image_bytes,
                ContentType=file.content_type or "image/jpeg",
            )

            await d1.execute(
                "UPDATE novels SET cover_url = ? WHERE id = ?",
                [r2_key, slug],
            )
            await run_in_threadpool(delete_cover_thumbs, slug)
            _evict_thumbs(slug)

            results.append({"novel": slug, "status": "uploaded", "size": len(image_bytes)})
            logger.info("Bulk uploaded cover", novel=slug)
            await file.close()

        return {"uploaded": sum(1 for r in results if r["status"] == "uploaded"), "results": results}
    except Exception as e:
        logger.error("Error in bulk cover upload", error=str(e))
        raise HTTPException(status_code=500, detail=f"Error uploading covers: {str(e)}")
