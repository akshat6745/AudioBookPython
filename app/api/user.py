from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse
from app.api.deps import AuthenticatedUser, forget_account, get_current_user
from app.core.tokens import TokenError, create_access_token
from app.models.schemas import (
    FeedbackRequest,
    SavedPassageRequest,
    GoogleSignInRequest,
    UserLoginRequest,
    UserRegisterRequest,
    UserProgressRequest,
)
from app.core.d1_client import get_ai_db, get_d1_client
from app.core.google_identity import (
    GoogleIdentity,
    GoogleIdentityError,
    google_username,
    looks_like_email,
    verify_google_id_token,
)
from app.core.passwords import (
    NO_PASSWORD_SENTINEL,
    PasswordPolicyError,
    hash_password,
    verify_legacy_plaintext,
    verify_password,
)
from app.core.rate_limit import client_address, limiter, rate_limit, rate_limit_by_address
from app.core.settings import settings
from app.api.novels import delete_novel_files, delete_novel_rows, resolve_novel_id
from app.services.ai import config as ai_config, jobs as ai_jobs
from typing import Optional
import structlog

logger = structlog.get_logger()
router = APIRouter()

_register_rate_limit = rate_limit_by_address(
    "register",
    limit=settings.REGISTER_RATE_LIMIT_REQUESTS,
    window_seconds=settings.REGISTER_RATE_LIMIT_WINDOW_SECONDS,
)
_login_rate_limit = rate_limit_by_address(
    "login",
    limit=settings.LOGIN_RATE_LIMIT_REQUESTS,
    window_seconds=settings.LOGIN_RATE_LIMIT_WINDOW_SECONDS,
)
_feedback_rate_limit = rate_limit(
    "feedback",
    limit=settings.FEEDBACK_RATE_LIMIT_REQUESTS,
    window_seconds=settings.FEEDBACK_RATE_LIMIT_WINDOW_SECONDS,
)

# Generic, non-enumerating message for every failed credential check.
_INVALID_CREDENTIALS = "Invalid username or password"


def _session_response(user: dict, google_linked: Optional[bool] = None) -> dict:
    """The payload returned by a successful sign-in.

    Explicitly built field by field rather than spreading the user row, so a
    password hash or any column added later can't leak into a response. The
    token is the one credential here, and it belongs to the requester.
    """
    try:
        token = create_access_token(user_id=user["id"], username=user["username"])
    except TokenError as exc:
        logger.error("Cannot issue access token", reason=str(exc))
        raise HTTPException(status_code=503, detail="Sign-in is unavailable")

    return {
        "status": "success",
        "message": "Login successful",
        "username": user["username"],
        "access_token": token,
        "token_type": "bearer",
        # Lets clients hide "Link Google" for accounts that already are.
        "googleLinked": (
            bool(user.get("google_sub")) if google_linked is None else google_linked
        ),
    }


# ── Helpers ───────────────────────────────────────────────────────────────────

async def _get_user(username: str) -> Optional[dict]:
    """Fetch a user row from D1 by username."""
    d1 = get_d1_client()
    rows = await d1.query(
        "SELECT id, username, password, google_sub, auth_provider "
        "FROM users WHERE username = ? COLLATE NOCASE",
        [username],
    )
    return rows[0] if rows else None


async def _get_user_by_google_sub(google_sub: str) -> Optional[dict]:
    d1 = get_d1_client()
    rows = await d1.query(
        "SELECT id, username, password, google_sub, auth_provider "
        "FROM users WHERE google_sub = ?",
        [google_sub],
    )
    return rows[0] if rows else None


def _changed_rows(meta: dict) -> int:
    """Rows affected by the last write.

    D1 has reported this under different meta keys across API versions, so
    accept either rather than silently reading 0 and treating a successful
    write as a conflict.
    """
    for key in ("changes", "rows_written", "changed_db"):
        value = meta.get(key)
        if isinstance(value, (int, float)):
            return int(value)
    return 0


async def _link_google_to_existing_user(user: dict, identity: GoogleIdentity) -> None:
    """Attach a Google identity to a pre-existing username row.

    Conditional on the row still being unlinked, because D1 gives us no
    transaction — if someone linked first we must not overwrite them.

    The password is replaced with the sentinel in the same statement: the
    account's username is an email address that Google now vouches for, so a
    legacy password on that row is a credential nobody has proven they own.
    """
    d1 = get_d1_client()
    meta = await d1.execute(
        "UPDATE users SET google_sub = ?, email = ?, auth_provider = 'google', "
        "password = ?, updated_at = datetime('now') "
        "WHERE id = ? AND google_sub IS NULL",
        [identity.subject, identity.email, NO_PASSWORD_SENTINEL, user["id"]],
    )
    if _changed_rows(meta) == 0:
        # Someone linked this row between our read and our write.
        current = await _get_user(user["username"])
        if not current or current.get("google_sub") != identity.subject:
            raise HTTPException(status_code=409, detail="Account is already linked")


async def _create_google_user(identity: GoogleIdentity) -> None:
    """Insert a new Google-backed account.

    D1 has no RETURNING, so this is INSERT-then-read by the caller. A
    double-tapped sign-in can race here; the username UNIQUE constraint is
    what makes that safe, so a duplicate insert is treated as "already there".
    """
    d1 = get_d1_client()
    username = google_username(identity)
    try:
        await d1.execute(
            "INSERT INTO users (username, password, google_sub, email, auth_provider) "
            "VALUES (?, ?, ?, ?, 'google')",
            [username, NO_PASSWORD_SENTINEL, identity.subject, identity.email],
        )
    except RuntimeError as exc:
        # UNIQUE violation on a concurrent sign-in — fine, the row now exists.
        if "UNIQUE" not in str(exc).upper():
            raise
        logger.info("Concurrent Google account creation", username=username)


# ── Routes ────────────────────────────────────────────────────────────────────

async def _limit_wrong_passwords(address: str, username: str) -> dict:
    """Count this attempt against the address and username, or 429.

    Returns the key to hand to `limiter.forget` once the password was right,
    so only wrong ones add up. Per address as well as username: nobody can
    lock someone else out of their account.
    """
    key = {"scope": "wrong-password", "subject": f"{address} {username.strip().lower()[:100]}"}
    await limiter.check(
        **key,
        limit=settings.LOGIN_RATE_LIMIT_FAILURES,
        window_seconds=settings.LOGIN_RATE_LIMIT_WINDOW_SECONDS,
    )
    return key


@router.post("/userLogin", dependencies=[Depends(_login_rate_limit)])
async def user_login(request: UserLoginRequest, address: str = Depends(client_address)):
    attempt = await _limit_wrong_passwords(address, request.username)
    user = await _get_user(request.username)
    if not user and request.username != request.username.strip():
        user = await _get_user(request.username.strip())   # sign-up drops the spaces too
    if not user:
        raise HTTPException(status_code=401, detail=_INVALID_CREDENTIALS)

    stored = user.get("password")
    # bcrypt is CPU-bound; keep it off the event loop.
    if await run_in_threadpool(verify_password, request.password, stored):
        limiter.forget(**attempt)
        return _session_response(user)

    # TEMPORARY migration-window path — see app/core/passwords.py and the
    # rollout order in scripts/hash_existing_passwords.py. Remove once the
    # migration has run and ALLOW_PLAINTEXT_LOGIN is off for good.
    if settings.ALLOW_PLAINTEXT_LOGIN and verify_legacy_plaintext(
        request.password, stored
    ):
        logger.warning(
            "Login accepted a pre-migration plaintext password",
            username=request.username,
        )
        limiter.forget(**attempt)
        return _session_response(user)

    raise HTTPException(status_code=401, detail=_INVALID_CREDENTIALS)


@router.post("/register", dependencies=[Depends(_register_rate_limit)])
async def register_user(request: UserRegisterRequest):
    username = request.username.strip()
    if not username:
        raise HTTPException(status_code=400, detail="Username is required")

    # Email-shaped usernames belong to Google sign-in. Allowing them here
    # would let anyone pre-register someone else's address and be auto-linked
    # into when that person later signs in with Google.
    if looks_like_email(username):
        raise HTTPException(
            status_code=400,
            detail="Email addresses can't be used as usernames — use Sign in with Google instead",
        )

    if await _get_user(username):
        raise HTTPException(status_code=400, detail="Username already exists")

    # Hash after the cheap existence check — bcrypt costs real CPU.
    try:
        password_hash = await run_in_threadpool(hash_password, request.password)
    except PasswordPolicyError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    try:
        d1 = get_d1_client()
        await d1.execute(
            "INSERT INTO users (username, password, auth_provider) "
            "VALUES (?, ?, 'password')",
            [username, password_hash],
        )
        return {"status": "success", "message": "User registered successfully"}
    except Exception as e:
        if "UNIQUE" in str(e).upper():   # taken since the check above (a double tap)
            raise HTTPException(status_code=400, detail="Username already exists")
        logger.error("Error registering user in D1", error=str(e))
        raise HTTPException(status_code=500, detail="Registration failed")


@router.post("/auth/google")
async def google_sign_in(request: GoogleSignInRequest):
    """Sign in (or register) with a Google ID token.

    The token is verified server-side; nothing the client claims about its own
    identity is trusted. Returns the resolved `username` so the client can
    store it exactly as it stores a password login's username.
    """
    if not settings.GOOGLE_CLIENT_ID:
        logger.error("Google sign-in attempted but GOOGLE_CLIENT_ID is unset")
        raise HTTPException(
            status_code=503, detail="Google sign-in is not configured"
        )

    try:
        identity = await run_in_threadpool(
            verify_google_id_token, request.idToken, settings.GOOGLE_CLIENT_ID
        )
    except GoogleIdentityError as exc:
        # Log the reason, return a generic message — and never the token.
        logger.warning("Rejected Google ID token", reason=str(exc))
        raise HTTPException(status_code=401, detail="Could not verify Google sign-in")

    try:
        user = await _get_user_by_google_sub(identity.subject)
        if user:
            return _session_response(user)

        username = google_username(identity)
        existing = await _get_user(username)
        if existing:
            await _link_google_to_existing_user(existing, identity)
            logger.info(
                "Linked Google identity to existing account",
                username=username,
                google_sub=identity.subject,
            )
            return _session_response(existing, google_linked=True)

        await _create_google_user(identity)
        # D1 has no RETURNING, so re-read the row to get its generated id —
        # the token's `sub` has to be the real primary key.
        created = await _get_user(username)
        if not created:
            logger.error("Google account vanished after creation", username=username)
            raise HTTPException(status_code=500, detail="Google sign-in failed")
        logger.info(
            "Created account from Google sign-in",
            username=username,
            google_sub=identity.subject,
        )
        return _session_response(created)
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Google sign-in failed", error=str(e))
        raise HTTPException(status_code=500, detail="Google sign-in failed")


@router.post("/auth/google/link")
async def link_google_account(
    request: GoogleSignInRequest,
    caller: AuthenticatedUser = Depends(get_current_user),
):
    """Attach a Google identity to the signed-in account.

    Needs two proofs: the access token shows the caller owns this account,
    and the verified Google ID token shows they own the Google identity.
    Unlike the email auto-link in /auth/google, the password is kept — the
    owner has just proven themselves, so both sign-in methods stay usable.
    Afterwards /auth/google finds this row by `google_sub`.
    """
    if not settings.GOOGLE_CLIENT_ID:
        logger.error("Google link attempted but GOOGLE_CLIENT_ID is unset")
        raise HTTPException(status_code=503, detail="Google sign-in is not configured")

    try:
        identity = await run_in_threadpool(
            verify_google_id_token, request.idToken, settings.GOOGLE_CLIENT_ID
        )
    except GoogleIdentityError as exc:
        logger.warning("Rejected Google ID token for linking", reason=str(exc))
        raise HTTPException(status_code=401, detail="Could not verify Google sign-in")

    user = await _get_user(caller.username)
    if not user:
        raise HTTPException(status_code=401, detail="Not authenticated")

    # Re-linking the same Google account is a no-op, not an error.
    if user.get("google_sub") == identity.subject:
        return {"status": "success", "linked": True, "email": identity.email}

    if user.get("google_sub"):
        raise HTTPException(
            status_code=409,
            detail="This account is already linked to a different Google account",
        )

    # One account per Google identity. Refuse rather than move it, so a
    # link can never silently take sign-in away from another account.
    if await _get_user_by_google_sub(identity.subject):
        raise HTTPException(
            status_code=409,
            detail="That Google account is already linked to another account",
        )

    try:
        d1 = get_d1_client()
        meta = await d1.execute(
            "UPDATE users SET google_sub = ?, email = ?, updated_at = datetime('now') "
            "WHERE id = ? AND google_sub IS NULL",
            [identity.subject, identity.email, user["id"]],
        )
    except RuntimeError as exc:
        # The unique index on google_sub: another account linked it between
        # our check and this write.
        if "UNIQUE" in str(exc).upper():
            raise HTTPException(
                status_code=409,
                detail="That Google account is already linked to another account",
            )
        logger.error("Google link failed", error=str(exc))
        raise HTTPException(status_code=500, detail="Linking failed")

    if _changed_rows(meta) == 0:
        # This row was linked concurrently; don't report success.
        raise HTTPException(
            status_code=409,
            detail="This account is already linked to a different Google account",
        )

    logger.info(
        "Linked Google identity to signed-in account",
        username=caller.username,
        google_sub=identity.subject,
    )
    return {"status": "success", "linked": True, "email": identity.email}


@router.get("/user/me")
async def get_me(caller: AuthenticatedUser = Depends(get_current_user)):
    """The signed-in account: who it is and whether Google is linked."""
    user = await _get_user(caller.username)
    if not user:
        raise HTTPException(status_code=401, detail="Not authenticated")
    return {
        "username": user["username"],
        "googleLinked": bool(user.get("google_sub")),
    }


async def _enqueue_ai_lookahead(d1, novel_id: str, chapter_number: int) -> None:
    """Queue AI analysis for the chapters just ahead of this reader. Never
    fails the progress save."""
    # No job loop (AI_RUN_JOBS=false, analysis imported offline): nothing
    # would ever take the queued jobs.
    if not ai_config.any_enabled() or not settings.AI_RUN_JOBS:
        return
    try:
        await ai_jobs.enqueue_lookahead(get_ai_db(), novel_id, int(chapter_number), books=d1)
    except Exception as e:  # noqa: BLE001
        logger.warning("AI look-ahead enqueue failed", novel=novel_id, error=str(e))


@router.post("/user/progress")
async def save_user_progress(
    request: UserProgressRequest,
    caller: AuthenticatedUser = Depends(get_current_user),
):
    # Identity comes from the verified token, never from the request body.
    # This write sets a user_id foreign key, so the row is resolved from the
    # database rather than trusting the token's `sub`.
    user = await _get_user(caller.username)
    if not user:
        raise HTTPException(status_code=401, detail="Not authenticated")

    try:
        d1 = get_d1_client()
        user_id = user["id"]
        novel_id = await resolve_novel_id(d1, request.novelName, username=caller.username)

        # Upsert. The server's clock stamps every write, so the most recent
        # write from any device (app, website) wins. A client that omits
        # paragraphIndex keeps the stored paragraph only if it is saving the
        # same chapter; a chapter change without a paragraph resets it.
        await d1.execute(
            """
            INSERT INTO user_progress
                (user_id, novel_id, chapter_number, paragraph_index, updated_at)
            VALUES (?, ?, ?, ?, datetime('now'))
            ON CONFLICT(user_id, novel_id)
            DO UPDATE SET
                paragraph_index = CASE
                    WHEN excluded.paragraph_index IS NOT NULL
                        THEN excluded.paragraph_index
                    WHEN excluded.chapter_number = user_progress.chapter_number
                        THEN user_progress.paragraph_index
                    ELSE NULL
                END,
                chapter_number = excluded.chapter_number,
                updated_at     = excluded.updated_at
            """,
            [user_id, novel_id, request.lastChapterRead, request.paragraphIndex],
        )

        rows = await d1.query(
            "SELECT chapter_number, paragraph_index, updated_at FROM user_progress "
            "WHERE user_id = ? AND novel_id = ?",
            [user_id, novel_id],
        )
        row = rows[0] if rows else {}

        await _enqueue_ai_lookahead(d1, novel_id, request.lastChapterRead)

        logger.info("Saved progress to D1", username=caller.username, novel=request.novelName)
        return {
            "status": "success",
            "message": "Progress saved",
            "lastChapterRead": row.get("chapter_number", request.lastChapterRead),
            "lastParagraphIndex": row.get("paragraph_index"),
            "lastReadDate": row.get("updated_at"),
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Error saving progress to D1", error=str(e))
        raise HTTPException(status_code=500, detail="Error saving progress")


@router.get("/user/progress")
async def get_all_user_progress(
    caller: AuthenticatedUser = Depends(get_current_user),
):
    user = await _get_user(caller.username)
    if not user:
        raise HTTPException(status_code=401, detail="Not authenticated")

    d1 = get_d1_client()
    rows = await d1.query(
        "SELECT novel_id, chapter_number, paragraph_index, updated_at "
        "FROM user_progress WHERE user_id = ?",
        [user["id"]],
    )
    progress = [
        {
            "novelName": r["novel_id"],
            "lastChapterRead": r["chapter_number"],
            # 0-based into the chapter's content (title not counted); null =
            # start of chapter.
            "lastParagraphIndex": r.get("paragraph_index"),
            "lastReadDate": r["updated_at"],
        }
        for r in rows
    ]
    return {"progress": progress}


@router.get("/user/progress/{novelName}")
async def get_user_progress_for_novel(
    novelName: str,
    caller: AuthenticatedUser = Depends(get_current_user),
):
    user = await _get_user(caller.username)
    if not user:
        raise HTTPException(status_code=401, detail="Not authenticated")

    d1 = get_d1_client()
    novel_id = await resolve_novel_id(d1, novelName, username=caller.username)
    
    rows = await d1.query(
        "SELECT chapter_number, paragraph_index, updated_at FROM user_progress "
        "WHERE user_id = ? AND novel_id = ?",
        [user["id"], novel_id],
    )
    row = rows[0] if rows else {}
    return {
        "novelName": novelName,
        "lastChapterRead": row.get("chapter_number", 1),
        "lastParagraphIndex": row.get("paragraph_index"),
        "lastReadDate": row.get("updated_at"),
    }


# ── Saved passages (bookmarks) ──────────────────────────────────────────────


_PASSAGE_TEXT_LIMIT = 2000


def _passage_json(row: dict, novel_name: str) -> dict:
    return {
        "id": row["id"],
        "novelName": novel_name,
        "chapterNumber": row["chapter_number"],
        "paragraphIndex": row["paragraph_index"],
        "text": row["text"],
        "createdAt": row.get("created_at"),
    }


@router.get("/user/passages")
async def list_saved_passages(
    novelName: str,
    caller: AuthenticatedUser = Depends(get_current_user),
):
    user = await _get_user(caller.username)
    if not user:
        raise HTTPException(status_code=401, detail="Not authenticated")
    d1 = get_d1_client()
    novel_id = await resolve_novel_id(d1, novelName, username=caller.username)
    rows = await d1.query(
        "SELECT id, chapter_number, paragraph_index, text, created_at "
        "FROM saved_passages WHERE user_id = ? AND novel_id = ? "
        "ORDER BY chapter_number, paragraph_index",
        [user["id"], novel_id],
    )
    return {"passages": [_passage_json(r, novelName) for r in rows]}


@router.post("/user/passages")
async def save_passage(
    request: SavedPassageRequest,
    caller: AuthenticatedUser = Depends(get_current_user),
):
    user = await _get_user(caller.username)
    if not user:
        raise HTTPException(status_code=401, detail="Not authenticated")
    d1 = get_d1_client()
    novel_id = await resolve_novel_id(d1, request.novelName, username=caller.username)
    text = request.text.strip()[:_PASSAGE_TEXT_LIMIT]
    if not text:
        raise HTTPException(status_code=422, detail="Passage text is empty")
    # Saving the same paragraph twice is a no-op (UNIQUE), so a double tap
    # or a retry after a timeout never creates duplicates.
    await d1.execute(
        "INSERT INTO saved_passages "
        "(user_id, novel_id, chapter_number, paragraph_index, text, created_at) "
        "VALUES (?, ?, ?, ?, ?, datetime('now')) "
        "ON CONFLICT(user_id, novel_id, chapter_number, paragraph_index) "
        "DO UPDATE SET text = excluded.text",
        [user["id"], novel_id, request.chapterNumber, request.paragraphIndex, text],
    )
    rows = await d1.query(
        "SELECT id, chapter_number, paragraph_index, text, created_at "
        "FROM saved_passages WHERE user_id = ? AND novel_id = ? "
        "AND chapter_number = ? AND paragraph_index = ?",
        [user["id"], novel_id, request.chapterNumber, request.paragraphIndex],
    )
    if not rows:
        raise HTTPException(status_code=500, detail="Could not save passage")
    return _passage_json(rows[0], request.novelName)


@router.delete("/user/passages/{passage_id}")
async def delete_passage(
    passage_id: str,
    caller: AuthenticatedUser = Depends(get_current_user),
):
    user = await _get_user(caller.username)
    if not user:
        raise HTTPException(status_code=401, detail="Not authenticated")
    d1 = get_d1_client()
    # Scoped to the caller: someone else's id simply matches nothing.
    await d1.execute(
        "DELETE FROM saved_passages WHERE id = ? AND user_id = ?",
        [passage_id, user["id"]],
    )
    return {"status": "success"}


@router.post("/user/feedback")
async def send_feedback(
    request: FeedbackRequest,
    caller: AuthenticatedUser = Depends(_feedback_rate_limit),
):
    """Store a reader's message for the owner (scripts/read_feedback.py)."""
    message = request.message.strip()
    if not message:
        raise HTTPException(status_code=422, detail="Please write a message first")
    user = await _get_user(caller.username)
    if not user:
        raise HTTPException(status_code=401, detail="Not authenticated")
    await get_d1_client().execute(
        "INSERT INTO feedback (user_id, kind, message, page) VALUES (?, ?, ?, ?)",
        [user["id"], request.kind, message, request.page],
    )
    return {"status": "success"}


# ── Account Deletion & Privacy Policy (Google Play Requirements) ─────────────

_PROTECTED_USERNAMES = frozenset({"akshat", "demo"})


async def _delete_user_account_rows(user: dict) -> list[tuple[list[str], str]]:
    """Delete a user's books, progress and account row from D1.

    Returns the books' stored files, for `_delete_files`. A book of theirs
    that is public stays in everyone's library, without an owner.
    """
    username_lower = (user.get("username") or "").strip().lower()
    if username_lower in _PROTECTED_USERNAMES:
        raise HTTPException(
            status_code=403,
            detail="This system account cannot be deleted via self-service.",
        )

    d1 = get_d1_client()
    user_id = user["id"]
    await d1.execute(
        "UPDATE novels SET user_id = NULL WHERE user_id = ? AND is_public = 1", [user_id]
    )
    books = await d1.query("SELECT id, cover_url FROM novels WHERE user_id = ?", [user_id])
    files = [(await delete_novel_rows(d1, book, user_id), book["id"]) for book in books]
    await d1.execute("DELETE FROM user_progress WHERE user_id = ?", [user_id])
    await d1.execute("DELETE FROM saved_passages WHERE user_id = ?", [user_id])
    await d1.execute("DELETE FROM feedback WHERE user_id = ?", [user_id])
    meta = await d1.execute("DELETE FROM users WHERE id = ?", [user_id])
    if _changed_rows(meta) == 0:
        raise HTTPException(status_code=404, detail="Account not found")
    forget_account(user_id)
    return files


async def _delete_files(files: list[tuple[list[str], str]],
                        background: Optional[BackgroundTasks]) -> None:
    """Remove the deleted books' stored files after the reply is sent: a long
    book has thousands, and the account is already gone."""
    for keys, slug in files:
        if background is None:
            await delete_novel_files(keys, slug)
        else:
            background.add_task(delete_novel_files, keys, slug)


@router.delete("/user/account")
async def delete_account(
    background: BackgroundTasks = None,
    caller: AuthenticatedUser = Depends(get_current_user),
):
    """Permanently delete the signed-in caller's account, uploads and progress."""
    user = await _get_user(caller.username)
    if not user:
        raise HTTPException(status_code=401, detail="Not authenticated")

    await _delete_files(await _delete_user_account_rows(user), background)
    logger.info("Deleted user account", username=caller.username, user_id=user["id"])
    return {
        "status": "success",
        "deleted": True,
        "message": "Your account and reading progress have been permanently deleted.",
    }


@router.post("/user/delete-account-web", dependencies=[Depends(_login_rate_limit)])
async def delete_account_web(
    request: UserLoginRequest,
    background: BackgroundTasks = None,
    address: str = Depends(client_address),
):
    """Web self-service account deletion using username and password."""
    attempt = await _limit_wrong_passwords(address, request.username)
    user = await _get_user(request.username.strip())
    if not user:
        raise HTTPException(status_code=401, detail=_INVALID_CREDENTIALS)

    stored = user.get("password") or ""
    matched = await run_in_threadpool(verify_password, request.password, stored)
    if not matched and settings.ALLOW_PLAINTEXT_LOGIN:
        matched = verify_legacy_plaintext(request.password, stored)
    if not matched:
        raise HTTPException(status_code=401, detail=_INVALID_CREDENTIALS)

    limiter.forget(**attempt)
    await _delete_files(await _delete_user_account_rows(user), background)
    logger.info("Deleted user account via web form", username=user["username"], user_id=user["id"])
    return {
        "status": "success",
        "deleted": True,
        "message": "Your account and reading progress have been permanently deleted.",
    }


_PRIVACY_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Privacy Policy — Speaking Books</title>
  <style>
    body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
           max-width: 740px; margin: 40px auto; padding: 0 20px; line-height: 1.65; color: #1e293b; }
    h1, h2 { color: #0f172a; }
    a { color: #0284c7; }
    .card { background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px; padding: 18px 22px; margin: 20px 0; }
  </style>
</head>
<body>
  <h1>Privacy Policy — Speaking Books</h1>
  <p><strong>Effective Date:</strong> December 2026</p>
  <p>Speaking Books ("we", "our", or "the app") is an audiobook and e-book reader with paragraph-level text-to-speech playback.</p>

  <h2>1. Information We Collect</h2>
  <ul>
    <li><strong>Account Information:</strong> When you create an account, we store your chosen username and a bcrypt-hashed password, or your Google account identifier and email address if you sign in with Google.</li>
    <li><strong>Reading Progress &amp; Uploaded Books:</strong> We store the last chapter read per book so your reading progress syncs across sessions, as well as any EPUB files you upload to your library.</li>
    <li><strong>Feedback:</strong> When you send feedback, we store your message, your account and the page you sent it from. It is deleted with your account.</li>
  </ul>

  <h2>2. How We Use Your Information</h2>
  <p>Your information is used solely to authenticate your account, display your library, synchronize reading progress, and provide text-to-speech audio playback. We do not sell, rent, or share your personal data with third parties for advertising or marketing.</p>

  <h2>3. AI Features and Voices</h2>
  <ul>
    <li><strong>Ask the book:</strong> When you ask a question, we send it, your recent questions and answers, and related passages from the book to Google's Gemini service, which writes the answer. Your username is not sent. Google may use this text to improve its products, so please don't include personal information in a question.</li>
    <li><strong>Real-time voices:</strong> The text being read aloud is sent to Microsoft's online speech service, which returns the audio.</li>
    <li><strong>AI-generated content:</strong> Voices, recaps, character lists and answers are made by AI and can be wrong.</li>
  </ul>

  <h2>4. Data Security</h2>
  <p>All network traffic between the app and our servers is encrypted over HTTPS (TLS). Passwords are stored using industry-standard bcrypt hashing, and session tokens are stored in platform-secure storage (Android Keystore).</p>

  <h2>5. Account &amp; Data Deletion</h2>
  <div class="card">
    <p>You can permanently delete your account and all associated reading progress at any time:</p>
    <ul>
      <li><strong>In the Android app:</strong> Open the <strong>Profile</strong> tab and tap <strong>Delete Account</strong>.</li>
      <li><strong>On the web:</strong> Visit <a href="/delete-account">/delete-account</a> to delete your account without opening the app.</li>
    </ul>
  </div>
</body>
</html>
"""

_DELETE_ACCOUNT_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Delete Account — Speaking Books</title>
  <style>
    body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
           max-width: 520px; margin: 48px auto; padding: 0 20px; line-height: 1.6; color: #1e293b; }
    h1 { color: #0f172a; }
    .card { background: #f8fafc; border: 1px solid #cbd5e1; border-radius: 12px; padding: 24px; }
    label { display: block; font-weight: 600; margin-top: 12px; }
    input { width: 100%; box-sizing: border-box; padding: 10px 12px; margin-top: 6px;
            border: 1px solid #94a3b8; border-radius: 8px; font-size: 15px; }
    button { margin-top: 20px; width: 100%; padding: 12px; background: #dc2626; color: #fff;
             font-weight: 700; font-size: 15px; border: none; border-radius: 8px; cursor: pointer; }
    button:disabled { opacity: 0.6; cursor: not-allowed; }
    #msg { margin-top: 14px; font-weight: 600; }
  </style>
</head>
<body>
  <h1>Delete Your Speaking Books Account</h1>
  <p>Deleting your account permanently removes your login credentials and reading progress from Speaking Books.</p>
  <p><em>Tip:</em> If you signed in with Google, you can also delete your account directly inside the Speaking Books app under <strong>Profile &rarr; Delete Account</strong>.</p>
  <div class="card">
    <form id="del-form">
      <label for="username">Username</label>
      <input id="username" name="username" required autocomplete="username">
      <label for="password">Password</label>
      <input id="password" name="password" type="password" required autocomplete="current-password">
      <button type="submit" id="submit-btn">Permanently Delete My Account</button>
      <div id="msg"></div>
    </form>
  </div>
  <script>
    document.getElementById("del-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const btn = document.getElementById("submit-btn");
      const msg = document.getElementById("msg");
      const username = document.getElementById("username").value.trim();
      const password = document.getElementById("password").value;
      if (!confirm("Permanently delete account '" + username + "' and all reading progress?")) return;
      btn.disabled = true;
      msg.style.color = "#475569";
      msg.textContent = "Deleting account...";
      try {
        const res = await fetch("/user/delete-account-web", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ username, password }),
        });
        const data = await res.json();
        if (res.ok && data.deleted) {
          msg.style.color = "#15803d";
          msg.textContent = data.message || "Your account has been permanently deleted.";
          document.getElementById("del-form").reset();
        } else {
          msg.style.color = "#dc2626";
          msg.textContent = data.detail || "Could not delete account.";
          btn.disabled = false;
        }
      } catch (_) {
        msg.style.color = "#dc2626";
        msg.textContent = "Network error. Please try again.";
        btn.disabled = false;
      }
    });
  </script>
</body>
</html>
"""


@router.get("/privacy", response_class=HTMLResponse)
async def privacy_policy_page():
    return HTMLResponse(content=_PRIVACY_HTML, status_code=200)


@router.get("/delete-account", response_class=HTMLResponse)
async def delete_account_page():
    return HTMLResponse(content=_DELETE_ACCOUNT_HTML, status_code=200)