"""
One-time migration: Supabase users_data → Cloudflare D1 (users + user_progress)
Usage: PYTHONPATH=. python scripts/migrate_users_to_d1.py           # dry run
       PYTHONPATH=. python scripts/migrate_users_to_d1.py --apply   # writes

Only adds what D1 doesn't have: accounts and reading places already there are
newer and stay as they are. Passwords are stored hashed.
"""
import argparse
import asyncio
import os
from dotenv import load_dotenv
load_dotenv()

from supabase import create_client
from app.core.d1_client import get_d1_client
from app.core.passwords import PasswordPolicyError, hash_existing_password, is_hashed


async def migrate(apply: bool):
    sb = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_KEY"])
    d1 = get_d1_client()

    users = sb.table("users_data").select("*").execute().data
    print(f"Found {len(users)} Supabase users")

    for u in users:
        uname, pwd = u["username"], u["password"]

        existing = await d1.query("SELECT id FROM users WHERE username=?", [uname])
        if existing:
            uid = existing[0]["id"]
            print(f"  [{uname}] already in D1 ({uid[:8]}…)")
        elif not apply:
            uid = None
            print(f"  [{uname}] would be inserted")
        else:
            try:
                stored = pwd if is_hashed(pwd) else hash_existing_password(pwd)
            except PasswordPolicyError:
                print(f"  [{uname}] !! password can't be hashed — skipped")
                continue
            await d1.execute(
                "INSERT INTO users (username, password) VALUES (?, ?)", [uname, stored]
            )
            r = await d1.query("SELECT id FROM users WHERE username=?", [uname])
            uid = r[0]["id"]
            print(f"  [{uname}] inserted ({uid[:8]}…)")

        progress = u.get("progress") or []
        ok, skip = 0, 0
        for p in progress:
            nname = p.get("novelName", "")
            ch    = p.get("lastChapterRead", 1)

            # Resolve by slug then by title
            nr = await d1.query("SELECT id FROM novels WHERE id=?", [nname])
            if not nr:
                nr = await d1.query(
                    "SELECT id FROM novels WHERE LOWER(title)=LOWER(?)", [nname]
                )
            if not nr:
                print(f"    ⚠  novel not found: {nname!r}")
                skip += 1
                continue

            nid = nr[0]["id"]
            if uid and await d1.query(
                "SELECT 1 FROM user_progress WHERE user_id=? AND novel_id=?", [uid, nid]
            ):
                skip += 1
                continue
            ok += 1
            if not apply:
                continue
            await d1.execute(
                """
                INSERT INTO user_progress (user_id, novel_id, chapter_number, updated_at)
                VALUES (?, ?, ?, datetime('now'))
                ON CONFLICT(user_id, novel_id) DO NOTHING
                """,
                [uid, nid, ch],
            )

        print(f"    progress: {ok} {'migrated' if apply else 'to migrate'}, {skip} skipped")

    print("\nUser migration complete." if apply else "\nDry run: nothing written (add --apply).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--apply", action="store_true", help="write to D1 (default: dry run)")
    asyncio.run(migrate(parser.parse_args().apply))
