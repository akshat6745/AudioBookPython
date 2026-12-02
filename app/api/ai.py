"""AI feature endpoints (docs: AudiobookAppFlutter/docs/AI_FEATURES_PLAN.md).

Spoiler safety is the server's job: every per-user read is limited by the
user's *server* progress, never by anything the client sends.
"""

from fastapi import APIRouter, Depends, HTTPException, Response

from app.api.deps import AuthenticatedUser, get_current_user
from app.api.novels import resolve_novel_id
from app.core.d1_client import get_ai_db, get_d1_client
from app.services.ai import config as ai_config

router = APIRouter()

RECAP_CHAPTERS = 3


@router.get("/ai/status")
async def ai_status(caller: AuthenticatedUser = Depends(get_current_user)):
    """Which AI features the server has switched on, so the app can hide the rest."""
    return {"features": sorted(ai_config.enabled_features())}


@router.get("/ai/recap")
async def ai_recap(novel: str, caller: AuthenticatedUser = Depends(get_current_user)):
    """Summaries of up to 3 chapters before the caller's current chapter.

    The current chapter is never included (the listener is part-way through
    it). 204 when there's nothing to say yet; the app then shows nothing.
    """
    if not ai_config.enabled("recap"):
        raise HTTPException(status_code=404, detail="Recap is not enabled")

    d1 = get_d1_client()
    # Same visibility rules as chapters: private uploads resolve only for
    # users who can open them.
    novel_id = await resolve_novel_id(d1, novel, username=caller.username)

    rows = await d1.query(
        "SELECT up.chapter_number, up.updated_at FROM user_progress up "
        "JOIN users u ON u.id = up.user_id WHERE u.username = ? AND up.novel_id = ?",
        [caller.username, novel_id],
    )
    if not rows:
        return Response(status_code=204)
    current = int(rows[0]["chapter_number"])

    # Two queries, not a join: the AI tables may live in a separate database
    # (AI_DB_PATH, local development).
    insights = await get_ai_db().query(
        "SELECT chapter_number, summary FROM chapter_insights "
        # Story chapters only (no preface/contents); look a little further back
        # so front matter doesn't use up the window. Never the current chapter.
        "WHERE novel_id = ? AND is_story = 1 "
        "AND chapter_number >= ? AND chapter_number < ? "
        "ORDER BY chapter_number DESC LIMIT ?",
        [novel_id, max(1, current - 2 * RECAP_CHAPTERS), current, RECAP_CHAPTERS],
    )
    insights = list(reversed(insights))
    if not insights:
        return Response(status_code=204)
    nums = [r["chapter_number"] for r in insights]
    titles = {
        r["chapter_number"]: r.get("title")
        for r in await d1.query(
            "SELECT chapter_number, title FROM chapters WHERE novel_id = ? "
            f"AND chapter_number IN ({', '.join(['?'] * len(nums))})",
            [novel_id, *nums],
        )
    }
    return {
        "novel": novel_id,
        "currentChapter": current,
        "lastReadDate": rows[0].get("updated_at"),
        "chapters": [
            {"chapterNumber": r["chapter_number"], "title": titles.get(r["chapter_number"]),
             "summary": r["summary"]}
            for r in insights
        ],
    }
