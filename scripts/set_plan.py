"""Set an account's plan by hand until payments exist.

    PYTHONPATH=. python scripts/set_plan.py <username> pro|free

Writes users.plan in D1 (or the LOCAL_DATA_DIR stand-in). Apply
sql/add_pro_plan.sql to D1 first.
"""

import asyncio
import sys

from dotenv import load_dotenv

load_dotenv()

from app.core.d1_client import get_d1_client  # noqa: E402


async def main(username: str, plan: str) -> int:
    d1 = get_d1_client()
    rows = await d1.query("SELECT plan FROM users WHERE username = ?", [username])
    if not rows:
        print(f"no user named {username!r}")
        return 1
    await d1.execute("UPDATE users SET plan = ? WHERE username = ?", [plan, username])
    print(f"{username}: {rows[0].get('plan') or 'free'} -> {plan}")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[2] not in ("pro", "free"):
        sys.exit(__doc__)
    sys.exit(asyncio.run(main(sys.argv[1], sys.argv[2])))
