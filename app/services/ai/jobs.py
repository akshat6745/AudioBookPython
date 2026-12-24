"""The AI job queue: lazy look-ahead enqueue and one-at-a-time processing.

- Readers enqueue chapters N..N+3 as they reach chapter N; uploads enqueue
  nothing, so a book nobody reads costs nothing.
- Each gunicorn worker runs one loop. A job is claimed with a single
  `UPDATE ... RETURNING` lease, so two workers never process the same chapter,
  and a lease left by a crashed worker expires and is claimed again.
- The loop sleeps until the next UTC day when the budget says no.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Awaitable, Callable, Optional

import structlog

from app.services.ai import budget
from app.services.ai.provider import InsightsProvider, InvalidOutput

logger = structlog.get_logger()

LOOKAHEAD = 3  # chapters past the one being read
LEASE_SECONDS = 600
MAX_ATTEMPTS = 3
IDLE_SECONDS = 30.0
ERROR_SECONDS = 60.0

_CLAIMABLE = "(status = 'queued' OR (status = 'leased' AND leased_until < datetime('now')))"


@dataclass(frozen=True)
class Job:
    novel_id: str
    chapter_number: int
    attempts: int


class BudgetExhausted(Exception):
    """No allowance left for this provider until the next UTC day (or month)."""


class AIRuntime:
    """What a job handler gets: D1 (books, chapters), the AI tables' database
    (the same one unless AI_DB_PATH splits them) and a budget-guarded model call."""

    def __init__(self, d1, provider: InsightsProvider, ai_db=None):
        self.d1 = d1
        self.ai_db = ai_db if ai_db is not None else d1
        self.provider = provider

    async def can_spend(self) -> bool:
        return await budget.can_spend(self.ai_db, self.provider.name)

    async def complete(self, system: str, user: str, schema: dict, max_tokens: int) -> dict:
        if not await self.can_spend():
            raise BudgetExhausted(self.provider.name)
        try:
            result, usage = await self.provider.complete(system, user, schema, max_tokens)
        except InvalidOutput as e:
            if e.usage:
                await budget.record(self.ai_db, e.usage)
            raise
        await budget.record(self.ai_db, usage)
        return result


class PermanentJobError(Exception):
    """Retrying won't help (bad model output after its retry, missing chapter):
    mark the job failed now."""


Handler = Callable[[AIRuntime, Job], Awaitable[None]]
_handler: Optional[Handler] = None


def set_handler(handler: Optional[Handler]) -> None:
    """Register the function that processes one chapter job (step 2: insights)."""
    global _handler
    _handler = handler


def get_handler() -> Optional[Handler]:
    return _handler


# ── Queue operations ──────────────────────────────────────────────────────────

async def enqueue_lookahead(ai_db, novel_id: str, chapter_number: int, books=None) -> None:
    """Queue chapters N..N+3 that exist and aren't queued or done yet. `books`:
    the database with the chapters, when the AI tables have their own."""
    chapters = await (books or ai_db).query(
        "SELECT chapter_number FROM chapters WHERE novel_id = ? AND chapter_number BETWEEN ? AND ?",
        [novel_id, chapter_number, chapter_number + LOOKAHEAD],
    )
    if chapters:
        now = int(time.time())
        await ai_db.execute(
            "INSERT OR IGNORE INTO ai_jobs (novel_id, chapter_number, priority) VALUES "
            + ", ".join(["(?, ?, ?)"] * len(chapters)),
            [v for c in chapters for v in (novel_id, int(c["chapter_number"]), now)],
        )


async def claim(d1) -> Optional[Job]:
    rows = await d1.query(
        "UPDATE ai_jobs SET status = 'leased', "
        "leased_until = datetime('now', ?), attempts = attempts + 1 "
        "WHERE rowid = (SELECT rowid FROM ai_jobs WHERE " + _CLAIMABLE + " "
        "ORDER BY priority, chapter_number LIMIT 1) "
        "AND " + _CLAIMABLE + " "
        "RETURNING novel_id, chapter_number, attempts",
        [f"+{LEASE_SECONDS} seconds"],
    )
    if not rows:
        return None
    r = rows[0]
    return Job(r["novel_id"], int(r["chapter_number"]), int(r["attempts"]))


async def mark_done(d1, job: Job) -> None:
    await d1.execute(
        "UPDATE ai_jobs SET status = 'done', leased_until = NULL, error = NULL "
        "WHERE novel_id = ? AND chapter_number = ?",
        [job.novel_id, job.chapter_number],
    )


# Only while this worker still holds the job: after LEASE_SECONDS another one may
# have taken it over (one more attempt), and may even be done.
_STILL_MINE = "WHERE novel_id = ? AND chapter_number = ? AND status = 'leased' AND attempts = ?"


async def mark_error(d1, job: Job, error: str) -> None:
    """Back to the queue for another try, or `failed` after MAX_ATTEMPTS."""
    await d1.execute(
        "UPDATE ai_jobs SET status = CASE WHEN attempts >= ? THEN 'failed' ELSE 'queued' END, "
        "leased_until = NULL, error = ? " + _STILL_MINE,
        [MAX_ATTEMPTS, error[:500], job.novel_id, job.chapter_number, job.attempts],
    )


async def mark_failed(d1, job: Job, error: str) -> None:
    await d1.execute(
        "UPDATE ai_jobs SET status = 'failed', leased_until = NULL, error = ? " + _STILL_MINE,
        [error[:500], job.novel_id, job.chapter_number, job.attempts],
    )


async def release(d1, job: Job) -> None:
    """Give the job back without counting the attempt (budget ran out)."""
    await d1.execute(
        "UPDATE ai_jobs SET status = 'queued', leased_until = NULL, "
        "attempts = MAX(attempts - 1, 0) " + _STILL_MINE,
        [job.novel_id, job.chapter_number, job.attempts],
    )


# ── Processing ────────────────────────────────────────────────────────────────

async def run_once(rt: AIRuntime) -> str:
    """Process at most one job. Returns idle | budget | done | retry | failed."""
    handler = get_handler()
    if handler is None:
        return "idle"
    if not await rt.can_spend():
        return "budget"
    job = await claim(rt.ai_db)
    if job is None:
        return "idle"
    if job.attempts > MAX_ATTEMPTS:
        # A lease that kept expiring (worker crashed mid-job).
        await mark_error(rt.ai_db, job, "lease expired too many times")
        return "failed"
    try:
        await handler(rt, job)
    except BudgetExhausted:
        await release(rt.ai_db, job)
        return "budget"
    except PermanentJobError as e:
        await mark_failed(rt.ai_db, job, f"{type(e).__name__}: {e}")
        logger.warning("AI job failed permanently", novel=job.novel_id,
                       chapter=job.chapter_number, error=str(e))
        return "failed"
    except Exception as e:  # noqa: BLE001 — one bad chapter must not stop the loop
        msg = f"{type(e).__name__}: {e}"
        await mark_error(rt.ai_db, job, msg)
        logger.warning("AI job failed", novel=job.novel_id, chapter=job.chapter_number,
                       attempt=job.attempts, error=msg)
        return "failed" if job.attempts >= MAX_ATTEMPTS else "retry"
    await mark_done(rt.ai_db, job)
    logger.info("AI job done", novel=job.novel_id, chapter=job.chapter_number)
    return "done"


async def ai_loop(
    rt: AIRuntime,
    *,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    max_iterations: Optional[int] = None,
) -> None:
    """Run jobs one at a time until cancelled."""
    i = 0
    while max_iterations is None or i < max_iterations:
        i += 1
        try:
            outcome = await run_once(rt)
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001 — D1 hiccup; try again later
            logger.warning("AI loop error", error=f"{type(e).__name__}: {e}")
            await sleep(ERROR_SECONDS)
            continue
        if outcome == "budget":
            logger.info("AI budget reached; pausing until next UTC day")
            await sleep(budget.seconds_until_next_utc_day())
        elif outcome == "retry":   # often an outage: don't use up every attempt at once
            await sleep(ERROR_SECONDS)
        elif outcome == "idle":
            await sleep(IDLE_SECONDS)
