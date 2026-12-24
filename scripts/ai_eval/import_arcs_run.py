"""Import a Kaggle EVAL_ARCS=1 run into the local AI database: the chapters'
insights (import_insights.import_run: only chapters whose stored paragraphs
match what the model saw) and the run's story_nodes and character_timeline
rows from out/arcs.sqlite (replacing the books' existing ones). Those rows go
by chapter number, so they are left out when any chapter didn't match.

    LOCAL_DATA_DIR=local/snapshot AI_DB_PATH=local/ai.sqlite PYTHONPATH=. \\
        python scripts/ai_eval/import_arcs_run.py RUN_DIR LABEL

RUN_DIR holds the model's <key>.jsonl, chapters.jsonl and arcs.sqlite. Books
come from the local snapshot only (import_insights.py's AI_DB_PATH mode reads
books from Cloudflare; this script refuses anything but local databases).
"""
import asyncio
import os
import sqlite3
import sys

from scripts.ai_eval.import_insights import import_run


async def main(run_dir: str, label: str) -> None:
    if not os.environ.get("LOCAL_DATA_DIR") or not os.environ.get("AI_DB_PATH"):
        sys.exit("set LOCAL_DATA_DIR (snapshot) and AI_DB_PATH: local databases only")
    from app.core.d1_client import get_ai_db, get_d1_client
    from app.core.local_d1 import LocalD1Client
    from app.services.cloudflare_service import get_chapter_paragraphs

    d1, ai_db = get_d1_client(), get_ai_db()
    if not isinstance(d1, LocalD1Client) or not isinstance(ai_db, LocalD1Client):
        sys.exit("refusing: a database is not local")
    counts = await import_run(d1, run_dir, get_chapter_paragraphs, label=label, ai_db=ai_db)
    print("chapters:", dict(counts))
    if counts["text_differs"] or counts["moved_chapter"]:
        sys.exit("story_nodes and character_timeline NOT imported: some chapters differ from the "
                 "stored book, so the summaries would tell the wrong ones")
    src = sqlite3.connect(os.path.join(run_dir, "arcs.sqlite"))
    src.row_factory = sqlite3.Row
    for table in ("story_nodes", "character_timeline"):
        rows = [dict(r) for r in src.execute(f"SELECT * FROM {table}")]
        for book in {r["novel_id"] for r in rows}:
            await ai_db.execute(f"DELETE FROM {table} WHERE novel_id = ?", [book])
        for r in rows:
            cols = ", ".join(r)
            await ai_db.execute(f"INSERT INTO {table} ({cols}) VALUES ({', '.join('?' * len(r))})",
                                list(r.values()))
        print(f"{table}: {len(rows)} rows")


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1], sys.argv[2]))
