#!/usr/bin/env python3
"""Print feedback readers sent from the website, newest first. Read-only.

    python3 scripts/read_feedback.py            # the last day
    python3 scripts/read_feedback.py --days 7

Uses the Cloudflare settings in .env, like the API.
"""

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def clean(text) -> str:
    """Readers write this text: drop control characters so it can't drive the terminal."""
    return "".join(c for c in str(text or "") if c == "\n" or c.isprintable())


async def fetch(d1, days: int) -> list[dict]:
    return await d1.query(
        "SELECT f.created_at, f.kind, f.message, f.page, u.username FROM feedback f "
        "LEFT JOIN users u ON u.id = f.user_id "
        "WHERE f.created_at >= datetime('now', ?) ORDER BY f.created_at DESC LIMIT 200",
        [f"-{days} days"],
    )


def show(rows: list[dict], days: int) -> str:
    span = "the last day" if days == 1 else f"the last {days} days"
    out = [f"{len(rows)} message{'' if len(rows) == 1 else 's'} in {span}"]
    for r in rows:
        out.append(
            f"\n{r['created_at']} UTC  [{clean(r['kind'])}]  {clean(r['username']) or '(deleted)'}"
            f"  {clean(r['page'])}\n{clean(r['message'])}"
        )
    return "\n".join(out)


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--days", type=int, default=1)
    days = max(1, parser.parse_args().days)
    from app.core.d1_client import get_d1_client

    d1 = get_d1_client()
    try:
        print(show(await fetch(d1, days), days))
    finally:
        await d1.close()


if __name__ == "__main__":
    asyncio.run(main())
