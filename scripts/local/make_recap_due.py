"""Make the app show "Previously…" now: put the local demo user at BOOK CHAPTER
with a last listen two days ago (the app offers a recap after a 24 h gap).

    python scripts/local/make_recap_due.py way-of-kings 12 [--db local/dev.sqlite]
"""
import argparse
import sqlite3

from seed_books import USER

ap = argparse.ArgumentParser()
ap.add_argument("book")
ap.add_argument("chapter", type=int)
ap.add_argument("--db", default="local/dev.sqlite")
a = ap.parse_args()
db = sqlite3.connect(a.db)
uid = db.execute("SELECT id FROM users WHERE username = ?", (USER,)).fetchone()
if not uid:
    raise SystemExit(f"no local user {USER}: run seed_books.py first")
db.execute(
    "INSERT INTO user_progress (user_id, novel_id, chapter_number, paragraph_index, updated_at) "
    "VALUES (?, ?, ?, 0, datetime('now', '-2 days')) "
    "ON CONFLICT(user_id, novel_id) DO UPDATE SET chapter_number = excluded.chapter_number, "
    "paragraph_index = 0, updated_at = excluded.updated_at",
    (uid[0], a.book, a.chapter))
db.commit()
print(f"{USER}: {a.book} chapter {a.chapter}, last listened 2 days ago")
