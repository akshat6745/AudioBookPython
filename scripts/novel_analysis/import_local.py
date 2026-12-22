"""import_local.py BOOK [NAME]: put downloads/ai_eval/haiku-cli/BOOK.reviewed.jsonl into local/ai.sqlite.

Needs the book's snapshot (local/snapshot-BOOK, made by scripts/local/snapshot_books.py). Backs up
local/ai.sqlite first. NAME (default BOOK) is the run folder under downloads/ai_eval/haiku-import; a new
one is needed when only some chapters are redone, because the label in the database is the folder's name.
Nothing here writes to production.
"""
import asyncio
import json
import os
import sqlite3
import sys
import time

root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
os.chdir(root)
if len(sys.argv) < 2:
    sys.exit(__doc__)
book, name = sys.argv[1], (sys.argv[2:] or sys.argv[1:2])[0]
books, run = f"{root}/local/snapshot-{book}", f"{root}/downloads/ai_eval/haiku-import/{name}"
if not os.path.exists(books + "/dev.sqlite"):
    sys.exit(f"missing {books}: make the snapshot first")
if os.path.exists(run):
    sys.exit(f"{run} exists: give another NAME, so the old run's text stays")
R = [json.loads(x) for x in open(f"downloads/ai_eval/haiku-cli/{book}.reviewed.jsonl", encoding="utf-8")]
T = {r["chapter"]: r for r in map(json.loads, open(f"downloads/ai_eval/novels/{book}.jsonl", encoding="utf-8"))}
os.makedirs(run)
with open(run + "/haiku-sonnet-5.6.jsonl", "w", encoding="utf-8") as f:
    f.writelines(json.dumps({**r, "book": book}, ensure_ascii=False) + "\n" for r in R)
with open(run + "/chapters.jsonl", "w", encoding="utf-8") as f:
    f.writelines(json.dumps({**T[r["chapter"]], "book": book}, ensure_ascii=False) + "\n" for r in R)

backup = f"local/ai.sqlite.before-{name}-{time.strftime('%Y%m%d-%H%M%S')}"
s, d = sqlite3.connect("local/ai.sqlite"), sqlite3.connect(backup)
s.backup(d)
print("backup", backup, d.execute("pragma quick_check").fetchone()[0])
s.close(), d.close()

os.environ.update(SUPABASE_URL="http://unused.local", SUPABASE_KEY="unused", LOCAL_DATA_DIR=books)
os.environ.pop("AI_DB_PATH", None)
sys.path[:0] = [root, root + "/scripts/ai_eval"]
os.chdir(books)          # the settings read .env from here: the real one is never loaded
import import_insights  # noqa: E402
from app.core.d1_client import get_d1_client  # noqa: E402
from app.core.local_d1 import LocalD1Client  # noqa: E402
from app.services.cloudflare_service import get_chapter_paragraphs  # noqa: E402


async def go():
    d1 = get_d1_client()
    assert isinstance(d1, LocalD1Client)
    counts = await import_insights.import_run(d1, run, get_chapter_paragraphs,
                                              ai_db=LocalD1Client(root + "/local/ai.sqlite"))
    print(dict(counts), "of", len(R))


asyncio.run(go())
