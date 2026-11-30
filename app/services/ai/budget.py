"""Spend guard: checked before every model call, updated after it.

Workers AI is capped per UTC day in neurons (AI_DAILY_NEURON_CAP, under the
free 10,000). Paid providers are capped per UTC month in dollars
(AI_MONTHLY_BUDGET_USD, default 0 = paid disabled).
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from app.core.settings import settings
from app.services.ai.provider import WORKERS_AI, Usage


def utc_day(now: datetime | None = None) -> str:
    return (now or datetime.now(timezone.utc)).strftime("%Y-%m-%d")


def seconds_until_next_utc_day(now: datetime | None = None) -> float:
    now = now or datetime.now(timezone.utc)
    tomorrow = (now + timedelta(days=1)).replace(hour=0, minute=0, second=5, microsecond=0)
    return max(60.0, (tomorrow - now).total_seconds())


async def can_spend(d1, provider: str, now: datetime | None = None) -> bool:
    if provider == WORKERS_AI:
        rows = await d1.query(
            "SELECT units FROM ai_usage WHERE day = ? AND provider = ?",
            [utc_day(now), provider],
        )
        used = float(rows[0]["units"]) if rows else 0.0
        return used < settings.AI_DAILY_NEURON_CAP

    budget = float(settings.AI_MONTHLY_BUDGET_USD or 0)
    if budget <= 0:
        return False
    month = utc_day(now)[:7]
    rows = await d1.query(
        "SELECT COALESCE(SUM(usd), 0) AS usd FROM ai_usage WHERE day LIKE ? AND provider = ?",
        [f"{month}-%", provider],
    )
    spent = float(rows[0]["usd"]) if rows else 0.0
    return spent < budget


async def record(d1, usage: Usage, now: datetime | None = None) -> None:
    await d1.execute(
        "INSERT INTO ai_usage (day, provider, units, usd) VALUES (?, ?, ?, ?) "
        "ON CONFLICT(day, provider) DO UPDATE SET "
        "units = ai_usage.units + excluded.units, usd = ai_usage.usd + excluded.usd",
        [utc_day(now), usage.provider, usage.units, usage.usd],
    )
