"""Spend guard: checked before every model call, updated after it.

Workers AI runs free up to AI_DAILY_NEURON_CAP neurons a UTC day (under the
free 10,000). Anything that would cost money (Workers AI beyond the free
allowance, paid providers) shares one monthly dollar limit for the whole app,
AI_MONTHLY_BUDGET_USD (default 0 = never pay). Chat and analysis both check
it before every model call.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from app.core.settings import settings
from app.services.ai.provider import CLAUDE_CLI, SELF_HOSTED, WORKERS_AI, Usage


def utc_day(now: datetime | None = None) -> str:
    return (now or datetime.now(timezone.utc)).strftime("%Y-%m-%d")


def seconds_until_next_utc_day(now: datetime | None = None) -> float:
    now = now or datetime.now(timezone.utc)
    tomorrow = (now + timedelta(days=1)).replace(hour=0, minute=0, second=5, microsecond=0)
    return max(60.0, (tomorrow - now).total_seconds())


# Cloudflare's free Workers AI allowance and the price beyond it.
FREE_NEURONS_PER_DAY = 10_000
USD_PER_NEURON = 0.011 / 1000
# Headroom for calls already in flight when the check passes (a chat answer is
# ~200 neurons, a long chapter's analysis ~500: about half a cent each).
SAFETY_USD = 0.05


async def month_spend_usd(d1, now: datetime | None = None) -> float:
    """Dollars spent this UTC month on every AI provider: Workers AI neurons
    beyond the free allowance of each day, plus paid providers' recorded usd."""
    month = utc_day(now)[:7]
    rows = await d1.query(
        "SELECT provider, units, usd FROM ai_usage WHERE day LIKE ?", [f"{month}-%"])
    total = 0.0
    for r in rows:
        if r["provider"] == WORKERS_AI:
            total += max(0.0, float(r["units"]) - FREE_NEURONS_PER_DAY) * USD_PER_NEURON
        elif r["provider"] not in (SELF_HOSTED, CLAUDE_CLI):
            total += float(r["usd"] or 0)
    return total


async def can_spend(d1, provider: str, now: datetime | None = None) -> bool:
    """One global limit, whoever is asking: free usage always; beyond it, only
    while this month's spend stays under AI_MONTHLY_BUDGET_USD (0 = never pay)."""
    if provider in (SELF_HOSTED, CLAUDE_CLI):   # our machine / owner's subscription: no per-call cost
        return True
    if provider == WORKERS_AI:
        rows = await d1.query(
            "SELECT units FROM ai_usage WHERE day = ? AND provider = ?",
            [utc_day(now), provider],
        )
        used = float(rows[0]["units"]) if rows else 0.0
        if used < min(settings.AI_DAILY_NEURON_CAP, FREE_NEURONS_PER_DAY):   # still free
            return True
    budget = float(settings.AI_MONTHLY_BUDGET_USD or 0)
    if budget <= 0:
        return False
    return await month_spend_usd(d1, now) + SAFETY_USD < budget


async def record(d1, usage: Usage, now: datetime | None = None) -> None:
    await d1.execute(
        "INSERT INTO ai_usage (day, provider, units, usd) VALUES (?, ?, ?, ?) "
        "ON CONFLICT(day, provider) DO UPDATE SET "
        "units = ai_usage.units + excluded.units, usd = ai_usage.usd + excluded.usd",
        [utc_day(now), usage.provider, usage.units, usage.usd],
    )
