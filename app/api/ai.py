"""AI feature endpoints (docs: AudiobookAppFlutter/docs/AI_FEATURES_PLAN.md).

Spoiler safety is the server's job: every per-user read is limited by the
user's *server* progress, never by anything the client sends.
"""

import json

from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel, Field

from app.api.deps import AuthenticatedUser, get_current_user, is_named_in
from app.api.novels import resolve_novel_id
from app.core.d1_client import get_ai_db, get_d1_client
from app.core.settings import settings
from app.services.ai import ask as ask_service
from app.services.ai import config as ai_config
from app.services.ai.provider import get_chat_provider, get_embed_provider

router = APIRouter()

RECAP_CHAPTERS = 3


FREE_ASKS_USED = ("You've used today's {n} free questions. More tomorrow, or ask as much as you "
                  "like with Pro, coming soon. Stay tuned!")


NO_CAP = 10**9


def _unlimited(username: str) -> bool:
    return (is_named_in(username, settings.AI_UNLIMITED_USERS)
            or is_named_in(username, settings.ADMIN_USERS))


def _ask_limit(plan: str, username: str = "") -> int:
    """Questions a day; 0 when Ask is Pro-only for this plan."""
    if username and _unlimited(username):
        return NO_CAP
    return settings.AI_ASK_DAILY_LIMIT if plan == "pro" else settings.AI_FREE_ASK_DAILY_LIMIT


@router.get("/ai/status")
async def ai_status(caller: AuthenticatedUser = Depends(get_current_user)):
    """Which AI features the server has switched on, so the app can hide the
    rest, and the caller's plan with its question allowance: free accounts
    see how many of today's free questions are left (null on Pro)."""
    rows = await get_d1_client().query("SELECT id, plan FROM users WHERE username = ?",
                                       [caller.username])
    plan = (rows[0].get("plan") if rows else None) or "free"
    if _unlimited(caller.username):   # no cap: shown like Pro, with no daily number
        return {"features": sorted(ai_config.enabled_features()), "plan": "pro",
                "ask_daily_limit": None, "free_asks_left": None}
    left = None
    if plan != "pro":
        used = await ask_service.asks_today(get_ai_db(), rows[0]["id"]) if rows else 0
        left = max(_ask_limit(plan) - used, 0)
    return {"features": sorted(ai_config.enabled_features()), "plan": plan,
            "ask_daily_limit": _ask_limit(plan), "free_asks_left": left}


@router.get("/ai/analysis")
async def ai_analysis(caller: AuthenticatedUser = Depends(get_current_user)):
    """Per book: how many chapters have analysis and how many are being
    analysed now, so the library can show done / in progress / not started.
    The app compares `analysed` with the book's chapter count. Only books in
    the caller's library: the id of someone's private upload is its title.
    Empty when no AI feature is on."""
    if not ai_config.enabled_features():
        return {"novels": {}}
    # A separate query, not a join: the AI tables may live in another database.
    visible = {r["id"] for r in await get_d1_client().query(
        "SELECT id FROM novels WHERE is_public = 1 OR user_id = ?", [caller.id])}
    db = get_ai_db()
    done = await db.query(
        "SELECT novel_id, COUNT(*) AS n FROM chapter_insights GROUP BY novel_id")
    active = await db.query(
        "SELECT novel_id, COUNT(*) AS n FROM ai_jobs WHERE status = 'queued' "
        "OR (status = 'leased' AND leased_until > datetime('now')) GROUP BY novel_id")
    out: dict[str, dict] = {}
    for r in done:
        out.setdefault(r["novel_id"], {"analysed": 0, "active": 0})["analysed"] = int(r["n"])
    for r in active:
        out.setdefault(r["novel_id"], {"analysed": 0, "active": 0})["active"] = int(r["n"])
    return {"novels": {novel: n for novel, n in out.items() if novel in visible}}


@router.get("/ai/recap")
async def ai_recap(novel: str, caller: AuthenticatedUser = Depends(get_current_user)):
    """Summaries of up to 3 chapters before the caller's current chapter, plus
    "so far in this chapter": the current chapter's section summaries for
    sections that end before the caller's saved paragraph. Never anything
    from the paragraph being heard or later. 204 when there's nothing to say
    yet; the app then shows nothing.
    """
    if not ai_config.enabled("recap"):
        raise HTTPException(status_code=404, detail="Recap is not enabled")

    d1 = get_d1_client()
    # Same visibility rules as chapters: private uploads resolve only for
    # users who can open them.
    novel_id = await resolve_novel_id(d1, novel, username=caller.username)

    rows = await d1.query(
        "SELECT up.chapter_number, up.paragraph_index, up.updated_at FROM user_progress up "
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
    paragraph = rows[0].get("paragraph_index") or 0
    so_far: list[str] = []
    if paragraph > 0:
        cur = await get_ai_db().query(
            "SELECT sections FROM chapter_insights WHERE novel_id = ? AND chapter_number = ? "
            "AND is_story = 1",
            [novel_id, current],
        )
        if cur:
            try:
                so_far = [s["summary"] for s in json.loads(cur[0]["sections"] or "[]")
                          if int(s["end"]) < paragraph and s.get("summary")]
            except (TypeError, ValueError, KeyError):
                so_far = []
    if not insights and not so_far:
        return Response(status_code=204)
    nums = [r["chapter_number"] for r in insights] + [current]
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
        "soFar": {
            "chapterNumber": current,
            "title": titles.get(current),
            "paragraphIndex": paragraph,
            "sections": so_far,
        } if so_far else None,
    }


CAST_LIMIT = 60


@router.get("/ai/cast")
async def ai_cast(novel: str, caller: AuthenticatedUser = Depends(get_current_user)):
    """Characters met before the caller's current chapter, most present first,
    with what the story has said about them so far. Built from the same
    stored insights as the recap, so nothing from the current chapter or later
    is shown. 204 when nothing is known yet."""
    if not ai_config.enabled("recap"):
        raise HTTPException(status_code=404, detail="Recap is not enabled")
    d1 = get_d1_client()
    novel_id = await resolve_novel_id(d1, novel, username=caller.username)
    rows = await d1.query(
        "SELECT up.chapter_number FROM user_progress up JOIN users u ON u.id = up.user_id "
        "WHERE u.username = ? AND up.novel_id = ?",
        [caller.username, novel_id],
    )
    if not rows:
        return Response(status_code=204)
    pos = ask_service.Position(int(rows[0]["chapter_number"]), 0)
    _, _, cast = await ask_service.story_so_far(get_ai_db(), novel_id, pos)
    cast = [c for c in cast if c.get("role") or c.get("facts")]
    if not cast:
        return Response(status_code=204)
    cast.sort(key=lambda c: (-c.get("appearances", 0), c.get("first_chapter") or 0))
    cast = cast[:CAST_LIMIT]
    labels = await ask_service.chapter_labels(
        d1, novel_id, sorted({c["first_chapter"] for c in cast if c.get("first_chapter")}))
    return {
        "novel": novel_id,
        "currentChapter": pos.chapter,
        "characters": [
            {
                "name": c["name"],
                "role": c.get("role") or "",
                "aliases": list(c.get("aliases") or [])[:4],
                "facts": list(c.get("facts") or [])[:ask_service.FACTS_PER_CHARACTER],
                "appearances": c.get("appearances", 0),
                "firstChapter": c.get("first_chapter"),
                "firstChapterLabel": labels.get(c.get("first_chapter")) if c.get("first_chapter") else None,
            }
            for c in cast
        ],
    }


class AskTurn(BaseModel):
    question: str = Field(max_length=ask_service.MAX_QUESTION_CHARS)
    answer: str = Field(max_length=4000)


class AskRequest(BaseModel):
    novel: str
    question: str = Field(min_length=1, max_length=ask_service.MAX_QUESTION_CHARS)
    # Earlier turns of this conversation, for follow-ups ("and her brother?").
    history: list[AskTurn] = Field(default_factory=list, max_length=10)
    # The listener's choice: answer from the whole book, not just up to their position.
    spoilers: bool = False


def _read_paragraphs(r2_key: str):
    from app.services.cloudflare_service import get_chapter_paragraphs
    return get_chapter_paragraphs(r2_key)


@router.post("/ai/ask")
async def ai_ask(request: AskRequest, caller: AuthenticatedUser = Depends(get_current_user)):
    """Answer a question from the story so far: nothing past the caller's
    saved chapter and paragraph is ever given to the model, unless the caller
    turned spoilers on for this question."""
    if not ai_config.enabled("ask"):
        raise HTTPException(status_code=404, detail="Ask is not enabled")
    d1 = get_d1_client()
    novel_id = await resolve_novel_id(d1, request.novel, username=caller.username)
    rows = await d1.query(
        "SELECT u.id AS user_id, u.plan, up.chapter_number, up.paragraph_index FROM users u "
        "JOIN user_progress up ON up.user_id = u.id WHERE u.username = ? AND up.novel_id = ?",
        [caller.username, novel_id],
    )
    if not rows:
        raise HTTPException(status_code=409, detail="Start listening first, then ask.")
    plan = "pro" if _unlimited(caller.username) else rows[0].get("plan") or "free"
    limit = _ask_limit(plan, caller.username)
    if limit <= 0:
        raise HTTPException(status_code=402, detail="Asking about the story is part of Pro.")
    pos = ask_service.Position(int(rows[0]["chapter_number"]),
                               int(rows[0].get("paragraph_index") or 0))
    try:
        result = await ask_service.ask(
            ai_db=get_ai_db(), d1=d1, chat=get_chat_provider(), novel_id=novel_id,
            user_id=rows[0]["user_id"], pos=pos, question=request.question.strip(),
            history=[t.model_dump() for t in request.history],
            read_paragraphs=_read_paragraphs, daily_limit=limit,
            embed=get_embed_provider(), spoilers=request.spoilers,
            per_minute=settings.AI_ASKS_PER_MINUTE_PER_USER,
        )
    except ask_service.QuotaExceeded:
        if plan != "pro":
            raise HTTPException(status_code=402, detail=FREE_ASKS_USED.format(n=limit))
        raise HTTPException(status_code=429,
                            detail="That's all the questions for today. Back tomorrow!")
    except ask_service.AskingTooFast:
        raise HTTPException(status_code=429, headers={"Retry-After": "30"},
                            detail="That's a lot of questions at once. Please try again in a "
                                   "minute.")
    except ask_service.Busy:
        raise HTTPException(status_code=503, headers={"Retry-After": "60"},
                            detail="Lots of people are asking right now. Please try again in a "
                                   "minute.")
    except ask_service.DailyAllowanceUsedUp:
        raise HTTPException(status_code=503,
                            detail="Story questions are used up for today. Please try again "
                                   "tomorrow.")
    except ask_service.BudgetUsedUp:
        raise HTTPException(status_code=503,
                            detail="Story questions are resting for now: everyone's questions "
                                   "share a daily allowance. Try again tomorrow.")
    except ask_service.ModelUnavailable:
        raise HTTPException(status_code=503,
                            detail="The story model isn't running right now.")
    labels = await ask_service.chapter_labels(d1, novel_id, result.chapters)
    return {
        "answer": result.answer,
        "source": result.source,
        "chapters": result.chapters,
        # The book's own names ("Chapter 3", "Prologue"); positions count front matter.
        "chapterLabels": [labels.get(n, f"Chapter {n}") for n in result.chapters],
        "position": {"chapter": pos.chapter, "paragraph": pos.paragraph},
        "spoilers": request.spoilers,
    }
