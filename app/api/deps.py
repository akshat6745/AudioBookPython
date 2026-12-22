"""Shared FastAPI dependencies.

`get_current_user` is the single place request identity comes from. Endpoints
must take their user from here rather than from a caller-supplied `username`
parameter — that parameter was the whole vulnerability.
"""

import time
from dataclasses import dataclass
from typing import Optional

import structlog
from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.core.d1_client import get_d1_client
from app.core.settings import settings
from app.core.tokens import TokenError, decode_access_token

logger = structlog.get_logger()

# auto_error=False so a *missing* Authorization header reaches our code
# instead of FastAPI raising 403 on its own. Both clients treat 401 as
# "session gone, sign in again"; a 403 would slip past those handlers.
_bearer = HTTPBearer(auto_error=False)

_NOT_AUTHENTICATED = "Not authenticated"


@dataclass(frozen=True)
class AuthenticatedUser:
    """Identity taken from a verified token.

    Built from claims. D1 is a remote HTTP call, so whether the account still
    exists is asked once a minute, not on every request (`_account_exists`).
    Endpoints that write a `user_id` foreign key still resolve the row from
    the database rather than trusting `id` here.
    """

    id: str
    username: str


# Account id -> when it was last seen in the database.
_seen_accounts: dict[str, float] = {}
_SEEN_SECONDS = 60


async def _account_exists(user_id: str) -> bool:
    """Whether the token's account is still there.

    Endpoints find the account by username, which someone else may register
    after a deletion: without this, a token of the deleted account would open
    the new one. The id is never reused.
    """
    now = time.monotonic()
    if now - _seen_accounts.get(user_id, -_SEEN_SECONDS) < _SEEN_SECONDS:
        return True
    try:
        rows = await get_d1_client().query("SELECT id FROM users WHERE id = ?", [user_id])
    except Exception as exc:
        # A database outage must not sign everyone out. Whatever needs the
        # account's data fails by itself.
        logger.warning("Account check failed", error=str(exc))
        return True
    if not rows:
        _seen_accounts.pop(user_id, None)
        return False
    if len(_seen_accounts) > 10_000:
        _seen_accounts.clear()
    _seen_accounts[user_id] = now
    return True


def forget_account(user_id: str) -> None:
    """Refuse a deleted account's tokens at once."""
    _seen_accounts.pop(str(user_id), None)


async def get_current_user(
    request: Request,
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer),
) -> AuthenticatedUser:
    """Resolve the caller from their bearer token, or 401."""
    if credentials is None or not credentials.credentials:
        raise HTTPException(status_code=401, detail=_NOT_AUTHENTICATED)

    try:
        claims = decode_access_token(credentials.credentials)
    except TokenError as exc:
        # Log why it failed; never return the reason, and never the token.
        logger.info(
            "Rejected access token",
            reason=str(exc),
            path=request.url.path,
        )
        raise HTTPException(status_code=401, detail=_NOT_AUTHENTICATED)
    if not await _account_exists(claims.user_id):
        logger.info("Rejected the token of a deleted account", path=request.url.path)
        raise HTTPException(status_code=401, detail=_NOT_AUTHENTICATED)

    return AuthenticatedUser(id=claims.user_id, username=claims.username)


def is_named_in(username: str, setting: str) -> bool:
    """Whether a comma-separated setting lists exactly this username.

    Capitals count: sign-up only treats ASCII capitals as the same name, so
    folding case here would let a look-alike letter (the Kelvin sign for "k")
    pass for a listed user.
    """
    return username in {u.strip() for u in setting.split(",") if u.strip()}


async def require_admin(
    caller: AuthenticatedUser = Depends(get_current_user),
) -> AuthenticatedUser:
    """The caller, if listed in ADMIN_USERS; otherwise 403."""
    if not is_named_in(caller.username, settings.ADMIN_USERS):
        raise HTTPException(status_code=403, detail="Not allowed")
    return caller


async def get_optional_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer),
) -> Optional[AuthenticatedUser]:
    """Resolve the caller if a valid bearer token is present, otherwise None."""
    if credentials is None or not credentials.credentials:
        return None
    try:
        claims = decode_access_token(credentials.credentials)
    except TokenError:
        return None
    if not await _account_exists(claims.user_id):
        return None
    return AuthenticatedUser(id=claims.user_id, username=claims.username)
