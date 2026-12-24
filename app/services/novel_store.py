"""Persist a parsed EPUB: novel row → D1, chapter text → R2, cover → R2.

Shared by the /upload-epub endpoint and scripts/upload_public_domain_novels.py
(which runs this locally so bulk imports never load the production server).
"""

import asyncio
import hashlib
import json
import re
import unicodedata
from datetime import datetime, timezone
from typing import Optional

import structlog

from app.core.d1_client import get_d1_client
from app.services.cloudflare_service import upload_chapter_text_to_r2, _r2_client, _r2_bucket
from app.services.import_cleanup import tidy_chapters

logger = structlog.get_logger()


def generate_slug(title: str) -> str:
    """Generate a URL-friendly slug from a title."""
    slug = title.lower()
    slug = re.sub(r'[^a-z0-9]+', '-', slug)
    slug = slug.strip('-')
    slug = slug[:200] if len(slug) > 200 else slug
    letters = sum(ch.isalnum() for ch in title)
    if letters > 2 * sum(ch.isalnum() and ch.isascii() for ch in title) or not slug:
        # Mostly another script (Hindi, say): what is left above is empty or
        # just a volume number, the same for every such book.
        name = unicodedata.normalize("NFC", title).strip().lower()
        digest = hashlib.sha256(name.encode("utf-8")).hexdigest()[:12]
        slug = f"{slug or 'book'}-{digest}"
    return slug


def calculate_word_count(content: list) -> int:
    return sum(len(p.split()) for p in content)


def italic_indexes(paragraphs: list) -> str:
    """JSON list of the paragraphs the parser marked wholly italic."""
    return json.dumps([i for i, p in enumerate(paragraphs) if getattr(p, "italic", False)])


def cover_r2_key(novel_slug: str) -> str:
    return f"covers/{novel_slug}.png"


COVER_THUMB_WIDTHS = (160, 240, 320, 480)


def cover_thumb_r2_key(novel_slug: str, width: int) -> str:
    return f"{cover_r2_key(novel_slug)}.w{width}.webp"


def delete_r2_objects(s3, bucket: str, keys: list, slug: str) -> None:
    """Best-effort batch delete that logs every failure: R2 reports a file it
    could not delete in the reply, not as an exception."""
    for i in range(0, len(keys), 1000):   # R2's limit per call
        batch = keys[i:i + 1000]
        try:
            reply = s3.delete_objects(
                Bucket=bucket, Delete={"Objects": [{"Key": k} for k in batch], "Quiet": True}
            )
            errors = (reply or {}).get("Errors") or []
        except Exception as exc:
            logger.error("Book files not deleted", novel=slug, files=len(batch), error=str(exc))
            continue
        if errors:
            logger.error("Book files not deleted", novel=slug, files=len(errors),
                         first=errors[0].get("Key"), error=errors[0].get("Code"))


def delete_cover_thumbs(novel_slug: str) -> None:
    """Best-effort: drop resized covers so they're rebuilt from the new one."""
    try:
        _r2_client().delete_objects(
            Bucket=_r2_bucket(),
            Delete={"Objects": [{"Key": cover_thumb_r2_key(novel_slug, w)} for w in COVER_THUMB_WIDTHS]},
        )
    except Exception as exc:  # pragma: no cover - network
        logger.warning("Failed to delete cover thumbnails", slug=novel_slug, error=str(exc))


async def _is_complete(d1, row: dict) -> bool:
    """Whether every chapter of a stored novel made it into D1."""
    total = row.get("total_chapters") or 0
    if total <= 0:
        return False
    stored = await d1.query("SELECT COUNT(*) AS n FROM chapters WHERE novel_id = ?", [row["id"]])
    return stored[0]["n"] >= total


class UploadInProgress(Exception):
    """The same book is being stored by another request right now."""


# An unfinished novel changed less than this long ago is still being stored.
# Later, its upload was cut off (the server stopped) and may be taken over.
_UPLOAD_LEASE = "-10 minutes"


async def _holds(d1, slug: str, claim: str) -> bool:
    rows = await d1.query("SELECT updated_at FROM novels WHERE id = ?", [slug])
    return bool(rows) and rows[0]["updated_at"] == claim


async def _give_up(d1, slug: str, claim: str, taken_from: Optional[str], r2_keys: list) -> None:
    """Best-effort clean-up after a failure: remove the novel, or hand back one
    that was being completed. Its row goes last, as it keeps other uploads of
    the same book away until then."""
    try:
        if not await _holds(d1, slug, claim):
            return
        if taken_from is not None:
            await d1.execute("UPDATE novels SET updated_at = ? WHERE id = ?", [taken_from, slug])
            return
        await d1.execute("DELETE FROM chapters WHERE novel_id = ?", [slug])
        await asyncio.to_thread(delete_r2_objects, _r2_client(), _r2_bucket(), r2_keys, slug)
        await d1.execute("DELETE FROM novels WHERE id = ?", [slug])
    except Exception as exc:
        logger.warning("Half-stored novel not removed", slug=slug, error=str(exc))


async def store_novel(
    novel,
    chapters: list,
    cover_image: Optional[bytes],
    *,
    user_id: Optional[str],
    is_public: bool,
) -> Optional[str]:
    """Store a parsed novel and return its slug, or None if it already exists.

    All or nothing: the novel counts as having 0 chapters (so no library shows
    it) until every chapter is stored, and is removed again if one fails. An
    earlier upload that was cut off is completed under its own slug, which
    keeps the reader's place in it. Raises UploadInProgress while another
    request stores the same book.

    A new book loses its "Contents" page and repeated chapter headings
    (tidy_chapters). A cut-off book that readers could already open only gets
    the chapters it lacks, as parsed, so its chapter and paragraph numbers don't
    move. If the parser numbers it differently by now, it is left as it is.

    `user_id` is None for unowned novels (e.g. the public-domain catalogue);
    `is_public` makes the novel visible in every user's library.
    """
    d1 = get_d1_client()
    slug = generate_slug(novel.title)

    # ── Check if novel already exists in D1 ───────────────────────────────
    if user_id is None:
        existing = await d1.query(
            "SELECT id, total_chapters, user_id, updated_at, "
            f"updated_at > datetime('now', '{_UPLOAD_LEASE}') AS fresh "
            "FROM novels WHERE id = ?", [slug]
        )
        if existing and existing[0].get("user_id") is not None:
            if (existing[0].get("total_chapters") or 0) > 0:
                return None
            existing = []   # someone's own upload: never written to from here
    else:
        # User upload: only short-circuit if THIS user already uploaded a
        # non-empty novel with this title (or already owns the base slug).
        # If another user or the public catalog owns `slug`, the collision
        # loop below assigns a distinct slug (e.g. `dune-1`) for this user.
        existing = await d1.query(
            "SELECT id, total_chapters, updated_at, "
            f"updated_at > datetime('now', '{_UPLOAD_LEASE}') AS fresh "
            "FROM novels WHERE user_id = ? AND (id = ? OR LOWER(title) = LOWER(?))",
            [user_id, slug, novel.title],
        )
    unfinished = None
    for row in existing:
        if not row["id"]:
            continue   # stored before titles in other scripts got an id: unusable
        if await _is_complete(d1, row):
            return None
        if row["fresh"]:
            raise UploadInProgress()
        unfinished = unfinished or row
    total = len(chapters)
    if unfinished and unfinished["total_chapters"]:
        titles = {r["chapter_number"]: r["title"] for r in await d1.query(
            "SELECT chapter_number, title FROM chapters WHERE novel_id = ?", [unfinished["id"]])}
        missing = [c for c in chapters if c["chapterNumber"] not in titles]
        same = [c for c in chapters if titles.get(c["chapterNumber"]) == c.get("chapterTitle")]
        if total != unfinished["total_chapters"] or len(same) != len(titles):
            logger.warning("Unfinished book not completed: numbered differently now", slug=unfinished["id"])
            return None
        chapters = missing
    else:
        chapters = tidy_chapters(chapters)
        total = len(chapters)

    claim = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S.%f")
    if unfinished:
        slug = unfinished["id"]
        await d1.execute(
            "UPDATE novels SET updated_at = ? WHERE id = ? AND updated_at IS ?",
            [claim, slug, unfinished["updated_at"]],
        )
        if not await _holds(d1, slug, claim):
            raise UploadInProgress()
        logger.info("Completing an unfinished upload", slug=slug)
    else:
        # Make slug unique if collision
        base_slug = slug
        counter = 1
        while True:
            check = await d1.query("SELECT id FROM novels WHERE id = ?", [slug])
            if not check:
                break
            slug = f"{base_slug}-{counter}"
            counter += 1

        # ── Insert novel into D1, unfinished (0 chapters) for now ─────────
        await d1.execute(
            """
            INSERT INTO novels
                (id, title, author, language, total_chapters, user_id, is_public, created_at, updated_at)
            VALUES (?, ?, ?, 'en', ?, ?, ?, datetime('now'), ?)
            """,
            [slug, novel.title, novel.author or "Unknown", 0, user_id, int(is_public), claim],
        )
        logger.info("Inserted novel into D1", slug=slug, chapters=len(chapters))

    # ── Upload each chapter: text → R2, metadata → D1 ────────────────────
    # Bound concurrency: R2 uploads are sync (boto3) and run in the executor
    # thread pool, D1 inserts are async HTTP. Cap at 20 to avoid exhausting
    # either pool while still giving a large speedup over serial.
    chapter_sem = asyncio.Semaphore(20)
    loop = asyncio.get_running_loop()
    r2_keys = []

    async def upload_chapter(chapter):
        chap_num     = chapter["chapterNumber"]
        chap_title   = chapter.get("chapterTitle", f"Chapter {chap_num}")
        chap_content = [p for p in chapter.get("content", []) if p.strip()]
        word_count   = calculate_word_count(chap_content)
        text         = "\n\n".join(p.strip() for p in chap_content)
        italic       = italic_indexes(chap_content)

        async with chapter_sem:
            r2_key = await loop.run_in_executor(
                None, upload_chapter_text_to_r2, slug, chap_num, text
            )
            r2_keys.append(r2_key)
            await d1.execute(
                """
                INSERT OR REPLACE INTO chapters
                    (id, novel_id, chapter_number, title,
                     r2_content_path, word_count, italic_paragraphs, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, datetime('now'), datetime('now'))
                """,
                [f"{slug}_ch_{chap_num}", slug, chap_num, chap_title, r2_key, word_count, italic],
            )

    uploads = [asyncio.ensure_future(upload_chapter(c)) for c in chapters]
    try:
        await asyncio.gather(*uploads)
        if unfinished:   # the cut-off upload may have been a longer edition
            await d1.execute(
                "DELETE FROM chapters WHERE novel_id = ? AND chapter_number > ?",
                [slug, total],
            )
        if not await _holds(d1, slug, claim):
            raise UploadInProgress()
        await d1.execute(
            "UPDATE novels SET total_chapters = ? WHERE id = ? AND updated_at = ?",
            [total, slug, claim],
        )
    except BaseException:
        # Let the others stop first, or they would write after the clean-up.
        for task in uploads:
            task.cancel()
        await asyncio.gather(*uploads, return_exceptions=True)
        await asyncio.shield(_give_up(
            d1, slug, claim, unfinished["updated_at"] if unfinished else None, r2_keys))
        raise

    logger.info("Uploaded chapters to R2 + D1", slug=slug, count=len(chapters))

    # ── Upload cover image to R2 if extracted from EPUB ──────────────
    if cover_image:
        try:
            r2_key = cover_r2_key(slug)
            _r2_client().put_object(
                Bucket=_r2_bucket(),
                Key=r2_key,
                Body=cover_image,
                ContentType="image/jpeg",
            )
            delete_cover_thumbs(slug)
            await d1.execute(
                "UPDATE novels SET cover_url = ? WHERE id = ?",
                [r2_key, slug],
            )
            logger.info("Uploaded EPUB cover to R2", novel=slug)
        except Exception as cover_err:
            logger.warning("Failed to upload EPUB cover", error=str(cover_err))

    return slug
