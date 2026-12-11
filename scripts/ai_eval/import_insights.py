"""Import Kaggle eval results into chapter_insights (local development DB).

    LOCAL_DATA_DIR=local python scripts/ai_eval/import_insights.py RUN_DIR [RUN_DIR ...]

RUN_DIR holds `<model>.jsonl` (eval output) and `chapters.jsonl` (the text the
model saw). A chapter is imported only if the stored chapter's paragraphs are
identical to the analysed ones: speaker entries are paragraph indexes, so a
different parse would attach names to the wrong lines. One exception: a stored
copy that starts with the chapter title as an extra paragraph (older uploads)
is accepted, with the speaker indexes shifted by one. Books are matched by
title (every copy of that title gets the insights). Reruns replace rows.

Two modes, both write only to a local SQLite file:
- LOCAL_DATA_DIR=local      books and AI tables all local (offline demo).
- AI_DB_PATH=local/ai.sqlite books read from Cloudflare (read-only), AI tables
  local. Run from the repo root so the real .env supplies the credentials.
Writing insights to production D1 needs a separate OK and isn't supported here.
"""
from __future__ import annotations

import asyncio
import glob
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict



def _digest(paragraphs) -> str:
    clean = [p.strip() for p in paragraphs if p and p.strip()]
    return hashlib.sha256("\n\x00".join(clean).encode("utf-8")).hexdigest()


def load_run(run_dir: str):
    """-> (model name, {(book, chapter): (eval record, analysed paragraphs, title)})"""
    outs = [p for p in glob.glob(os.path.join(run_dir, "*.jsonl"))
            if not p.endswith("chapters.jsonl")]
    if len(outs) != 1:
        raise SystemExit(f"{run_dir}: expected one model output .jsonl, found {outs}")
    texts = {}
    for line in open(os.path.join(run_dir, "chapters.jsonl"), encoding="utf-8"):
        r = json.loads(line)
        texts[(r["book"], r["chapter"])] = (r["paragraphs"], r["title"])
    model = os.path.basename(outs[0])[:-6]
    records = {}
    for line in open(outs[0], encoding="utf-8"):
        r = json.loads(line)
        key = (r["book"], r["chapter"])
        if key in texts:
            records[key] = (r, *texts[key])
    return model, records


async def import_run(d1, run_dir: str, read_paragraphs, label: str | None = None,
                     ai_db=None) -> Counter:
    """Import one run. Books and chapters are read from `d1`; insights are
    written to `ai_db` (default `d1`). `read_paragraphs(r2_key)` returns a
    chapter's stored paragraphs. Returns counts: imported / failed_in_eval / text_differs /
    no_local_book / no_local_chapter."""
    ai_db = ai_db if ai_db is not None else d1
    model, records = load_run(run_dir)
    label = label or f"{model} ({os.path.basename(os.path.normpath(run_dir))})"
    counts: Counter = Counter()
    novels_by_title: dict[str, list[str]] = defaultdict(list)
    for row in await d1.query("SELECT id, title FROM novels"):
        novels_by_title[row["title"].strip().lower()].append(row["id"])

    book_chapters: dict[str, list[tuple[int, list[str]]]] = {}

    async def chapters_of(novel_id: str) -> list[tuple[int, list[str]]]:
        if novel_id not in book_chapters:
            rows = await d1.query("SELECT chapter_number, r2_content_path FROM chapters "
                                  "WHERE novel_id = ? ORDER BY chapter_number", [novel_id])
            book_chapters[novel_id] = [
                (r["chapter_number"], [p.strip() for p in read_paragraphs(r["r2_content_path"])
                                       if p and p.strip()])
                for r in rows if r.get("r2_content_path")]
        return book_chapters[novel_id]

    for (book, chapter), (rec, paragraphs, title) in sorted(records.items()):
        if not rec.get("ok"):
            counts["failed_in_eval"] += 1
            continue
        novel_ids = novels_by_title.get(title.strip().lower(), [])
        if not novel_ids:
            counts["no_local_book"] += 1
            continue
        analysed = [p.strip() for p in paragraphs if p and p.strip()]
        for novel_id in novel_ids:
            # The stored chapter holding exactly the analysed paragraphs: same
            # number first, else any chapter (a re-upload renumbers chapters),
            # possibly after a few leading paragraphs (a title line).
            found = None
            stored_chapters = await chapters_of(novel_id)
            ordered = sorted(stored_chapters, key=lambda c: c[0] != chapter)
            for number, stored in ordered:
                for shift in range(0, 4):
                    if stored[shift:shift + len(analysed)] == analysed and analysed:
                        found = (number, shift)
                        break
                if found:
                    break
            if found is None:
                counts["text_differs"] += 1
                continue
            new_chapter, shift = found
            if new_chapter != chapter:
                counts["moved_chapter"] += 1
            if shift:
                counts["title_paragraph_offset"] += 1
            chapter_at = new_chapter
            from app.services.ai.insights import MIN_STORY_WORDS
            if sum(len(p.split()) for p in analysed) < MIN_STORY_WORDS:
                # Front matter: what a model wrote about a title page is invented.
                rec = {**rec, "summary": "", "sections": [], "characters": [], "speakers": {},
                       "mood_tags": [], "story": False}
                counts["front_matter_cleared"] += 1
            speakers = {str(int(k) + shift): v for k, v in (rec.get("speakers") or {}).items()}
            # Same fact grounding as the analysis now does (older runs lacked it).
            from app.services.ai.insights import ground_characters, text_words
            characters = ground_characters(
                [{"facts": [], **c} for c in rec.get("characters") or []], text_words(paragraphs))
            sections = [{"end": int(x["end"]) + shift, "summary": x["summary"]}
                        for x in rec.get("sections") or []]
            await ai_db.execute(
                "INSERT OR REPLACE INTO chapter_insights (novel_id, chapter_number, summary, "
                "sections, characters, speakers, delivery, mood_tags, is_story, model, "
                "prompt_version) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [novel_id, chapter_at, rec.get("summary") or "",
                 json.dumps(sections, ensure_ascii=False),
                 json.dumps(characters, ensure_ascii=False),
                 json.dumps(speakers, ensure_ascii=False),
                 json.dumps({str(int(k) + shift): v for k, v in (rec.get("delivery") or {}).items()}),
                 json.dumps(rec.get("mood_tags") or []),
                 int(rec.get("story", True) is not False), label,
                 rec.get("prompt_version") or (3 if "sections" in rec else 2)],
            )
            # The chapter's searchable notes were built from the old sections.
            await ai_db.execute("DELETE FROM note_vec WHERE novel_id = ? AND chapter_number = ?",
                                [novel_id, chapter_at])
            await ai_db.execute(
                "INSERT OR REPLACE INTO ai_jobs (novel_id, chapter_number, priority, status, "
                "attempts) VALUES (?, ?, 0, 'done', 1)", [novel_id, chapter_at],
            )
            counts["imported"] += 1
    return counts


def main() -> None:
    runs = [os.path.abspath(r) for r in sys.argv[1:]]
    if os.environ.get("AI_DB_PATH"):
        os.environ["AI_DB_PATH"] = os.path.abspath(os.environ["AI_DB_PATH"])
        os.environ.pop("LOCAL_DATA_DIR", None)
    elif os.environ.get("LOCAL_DATA_DIR"):
        os.environ.setdefault("SUPABASE_URL", "http://unused.local")
        os.environ.setdefault("SUPABASE_KEY", "unused")
        os.environ["LOCAL_DATA_DIR"] = os.path.abspath(os.environ["LOCAL_DATA_DIR"])
        # Settings read `.env` from the working directory: start from the local
        # data folder so the real .env (production secrets) is never loaded.
        os.chdir(os.environ["LOCAL_DATA_DIR"])
    else:
        sys.exit("Set AI_DB_PATH or LOCAL_DATA_DIR: this script only writes to a local database.")
    from app.core.d1_client import get_ai_db, get_d1_client
    from app.core.local_d1 import LocalD1Client
    from app.services.cloudflare_service import get_chapter_paragraphs

    async def go():
        d1, ai_db = get_d1_client(), get_ai_db()
        if not isinstance(ai_db, LocalD1Client):
            sys.exit("refusing: the AI tables would be written to Cloudflare")
        for run_dir in runs:
            counts = await import_run(d1, run_dir, get_chapter_paragraphs, ai_db=ai_db)
            print(f"{run_dir}: {dict(counts)}")
    asyncio.run(go())


if __name__ == "__main__":
    main()
