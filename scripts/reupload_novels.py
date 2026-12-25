"""Re-parse stored novels with the current parser and bring production up to it.

For each book (a Gutenberg ID from upload_public_domain_novels.NOVELS, or a
local EPUB mapped to a slug with --epub SLUG=PATH):
  - text identical to what is stored: only fill chapters.italic_paragraphs;
  - text differs: reported; with --replace SLUG it is replaced in place
    (same slug, owner and visibility; R2 chapter files overwritten, extra
    chapters removed), after a full backup of the old rows and text to
    downloads/reupload_backup/<slug>/<time>/. Reading progress and saved passages
    move to the same paragraph's new position (matched by its text).

    PYTHONPATH=. python scripts/reupload_novels.py                       # dry run: compare only
    PYTHONPATH=. python scripts/reupload_novels.py --apply               # italic marks for matching books
    PYTHONPATH=. python scripts/reupload_novels.py --apply --replace pride-and-prejudice ...
    ... --epub the-final-empire="/path/The Final Empire.epub"            # also check local EPUBs

Needs chapters.italic_paragraphs in D1 (sql/add_italic.sql) before --apply.
The server caches chapter text per R2 key in memory: restart it after a replace.
"""
import argparse
import asyncio
import json
import re
import sys
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv(".env")

from app.services.epub_parser import parse_epub_content  # noqa: E402
from app.services.import_cleanup import tidy_chapters  # noqa: E402
from app.services.novel_store import calculate_word_count, generate_slug, italic_indexes  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from upload_public_domain_novels import NOVELS, USER_AGENT, download_epub  # noqa: E402

BACKUP_DIR = Path(__file__).resolve().parent.parent / "downloads" / "reupload_backup"


def clean(content) -> list:
    """Paragraphs exactly as store_novel writes them (keeps the italic flag)."""
    return [p for p in content if p.strip()]


async def stored_book(d1, slug: str) -> tuple[dict, list[dict], dict[int, list[str]]]:
    from app.services.cloudflare_service import read_chapter_text_from_r2
    novel = (await d1.query("SELECT * FROM novels WHERE id = ?", [slug]) or [None])[0]
    if novel is None:
        return None, [], {}
    rows = await d1.query("SELECT * FROM chapters WHERE novel_id = ? ORDER BY chapter_number", [slug])

    def read(key):
        try:
            text = read_chapter_text_from_r2(key)
        except FileNotFoundError:
            return []
        return [p.strip() for p in text.split("\n\n") if p.strip()]

    texts = await asyncio.gather(*(asyncio.to_thread(read, r["r2_content_path"]) for r in rows))
    return novel, rows, {r["chapter_number"]: t for r, t in zip(rows, texts)}


_WORD = re.compile(r"\w+")
_BOILERPLATE = re.compile(r"gutenberg|licen[cs]e|royalt|trademark|ebook|electronic work|donation|"
                          r"refund|warrant|liabilit|foundation|copyright|^credits:|^title:|^author:|"
                          r"^release date|^language:|most recently updated", re.I)


def lost_words(new_chapters: list[dict], old: dict[int, list[str]]) -> tuple[int, list[str]]:
    """Old story text missing from the new parse: words in 8-word windows of
    old paragraphs (each distinct paragraph once, Gutenberg boilerplate
    skipped) that occur nowhere in the new text. Edition edits cost a window
    or two; a dropped passage costs all of its words."""
    new_text = " " + " ".join(" ".join(_WORD.findall(p.lower()))
                              for c in new_chapters for p in c["content"]) + " "
    lost, examples, seen = 0, [], set()
    for paras in old.values():
        for p in paras:
            if p in seen or _BOILERPLATE.search(p):
                continue
            seen.add(p)
            w = _WORD.findall(p.lower())
            if len(w) < 8:
                continue
            miss = sum(8 for j in range(0, len(w) - 7, 8)
                       if " " + " ".join(w[j:j + 8]) + " " not in new_text)
            if miss:
                lost += miss
                if miss >= 24:
                    examples.append(p[:100])
    return lost, examples


def compare(new_chapters: list[dict], old: dict[int, list[str]]) -> dict:
    new = {c["chapterNumber"]: [p.strip() for p in clean(c["content"])] for c in new_chapters}
    same = new.keys() == old.keys() and all(new[n] == old[n] for n in new)
    old_words = sum(len(p.split()) for ps in old.values() for p in ps)
    new_words = sum(len(p.split()) for ps in new.values() for p in ps)
    return {"same": same, "old_chapters": len(old), "new_chapters": len(new),
            "old_words": old_words, "new_words": new_words}


def parsed_like_stored(chapters: list[dict], rows: list[dict], old: dict[int, list[str]]) -> list[dict]:
    """The new parse with or without its "Contents" page and repeated headings,
    as the stored book has them: books stored before tidy_chapters existed
    keep their chapter and paragraph numbers."""
    stored = [{"chapterNumber": r["chapter_number"], "chapterTitle": r["title"],
               "content": old[r["chapter_number"]]} for r in rows]
    tidy = tidy_chapters(chapters)
    return tidy if compare(tidy, old)["same"] or tidy_chapters(stored) == stored else chapters


def locate(text: str, frac: float, new_chapters: list[dict]) -> tuple[int, int] | None:
    """Where a paragraph's text now sits; the match nearest to its old relative
    position in the book wins (repeated lines like '* * *')."""
    flat = [(c["chapterNumber"], i, p.strip())
            for c in new_chapters for i, p in enumerate(clean(c["content"]))]
    hits = [k for k, (_, _, p) in enumerate(flat) if p == text.strip()]
    if not hits:
        return None
    best = min(hits, key=lambda k: abs(k / max(1, len(flat)) - frac))
    return flat[best][0], flat[best][1]


async def move_positions(d1, slug, old_rows, old_text, new_chapters, apply: bool) -> list[str]:
    """Progress and saved passages follow their paragraph's text."""
    order = [(r["chapter_number"], i) for r in old_rows for i in range(len(old_text[r["chapter_number"]]))]
    index = {k: n for n, k in enumerate(order)}
    total_new = len(new_chapters)
    notes, passages = [], {}
    for table, key in (("user_progress", "id"), ("saved_passages", "id")):
        for r in await d1.query(f"SELECT * FROM {table} WHERE novel_id = ?", [slug]):
            ch, para = r["chapter_number"], r.get("paragraph_index")
            paras = old_text.get(ch, [])
            p = para if para is not None else 0
            spot = None
            if paras:
                p = min(max(p, 0), len(paras) - 1)
                spot = locate(paras[p], index.get((ch, p), 0) / max(1, len(order)), new_chapters)
            found = spot is not None
            if not found:
                spot = (min(ch, total_new), None if para is None else 0)
            new_ch, new_para = spot[0], (None if para is None and spot[1] == 0 else spot[1])
            notes.append(f"{table} {r[key]}: ch{ch} p{para} -> ch{new_ch} p{new_para}")
            if table == "saved_passages":
                passages.setdefault(r["user_id"], []).append((r[key], (ch, para), (new_ch, new_para), found))
            elif apply:
                await d1.execute(f"UPDATE {table} SET chapter_number = ?, paragraph_index = ? WHERE id = ?",
                                 [new_ch, new_para, r[key]])
    if apply:
        for moves in passages.values():
            for row_id, (new_ch, new_para) in in_free_order(moves):
                await d1.execute("UPDATE saved_passages SET chapter_number = ?, paragraph_index = ? WHERE id = ?",
                                 [new_ch, new_para, row_id])
    return notes


def in_free_order(moves: list[tuple]) -> list[tuple]:
    """One reader's (id, from, to, found) moves as (id, to) steps. A paragraph
    holds one saved passage per reader, so each step goes to a place that is
    free by then. Where two end up at the same paragraph, the one whose text was
    `found` there gets it and the other goes to the next."""
    goal: dict = {}
    for row_id, _, (ch, para), _ in sorted(moves, key=lambda m: not m[3]):
        while (ch, para) in goal.values():
            para += 1
        goal[row_id] = (ch, para)
    at = {row_id: old for row_id, old, _, _ in moves}
    steps = []
    while waiting := [i for i in at if at[i] != goal[i]]:
        taken = set(at.values())
        row_id = next((i for i in waiting if goal[i] not in taken), None)
        if row_id is not None:
            at[row_id] = goal[row_id]
        else:   # they wait for each other: one steps aside
            row_id = waiting[0]
            at[row_id] = (goal[row_id][0], 1 + max(p for _, p in taken | set(goal.values())))
        steps.append((row_id, at[row_id]))
    return steps


async def replace(d1, slug, novel, old_rows, old_text, new_chapters) -> None:
    from app.services.cloudflare_service import _r2_bucket, _r2_client, upload_chapter_text_to_r2
    backup = BACKUP_DIR / slug / time.strftime("%Y%m%d-%H%M%S")   # never overwrite an earlier backup
    backup.mkdir(parents=True, exist_ok=False)
    (backup / "novel.json").write_text(json.dumps(novel, indent=1))
    (backup / "chapters.json").write_text(json.dumps(old_rows, indent=1))
    (backup / "text.json").write_text(json.dumps({str(k): v for k, v in old_text.items()}))
    (backup / "positions.json").write_text(json.dumps({
        t: await d1.query(f"SELECT * FROM {t} WHERE novel_id = ?", [slug])
        for t in ("user_progress", "saved_passages")}, indent=1))

    sem = asyncio.Semaphore(10)

    async def put(c):
        n, paras = c["chapterNumber"], clean(c["content"])
        text = "\n\n".join(p.strip() for p in paras)
        async with sem:
            key = await asyncio.to_thread(upload_chapter_text_to_r2, slug, n, text)
            await d1.execute(
                "INSERT OR REPLACE INTO chapters (id, novel_id, chapter_number, title, r2_content_path, "
                "word_count, italic_paragraphs, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, datetime('now'), datetime('now'))",
                [f"{slug}_ch_{n}", slug, n, c.get("chapterTitle", f"Chapter {n}"), key,
                 calculate_word_count(paras), italic_indexes(paras)])

    await asyncio.gather(*(put(c) for c in new_chapters))
    extra = [r for r in old_rows if r["chapter_number"] > len(new_chapters)]
    if extra:
        await d1.execute("DELETE FROM chapters WHERE novel_id = ? AND chapter_number > ?",
                         [slug, len(new_chapters)])
        keys = [{"Key": r["r2_content_path"]} for r in extra]
        for i in range(0, len(keys), 1000):
            _r2_client().delete_objects(Bucket=_r2_bucket(), Delete={"Objects": keys[i:i + 1000]})
    await d1.execute("UPDATE novels SET total_chapters = ?, updated_at = datetime('now') WHERE id = ?",
                     [len(new_chapters), slug])


async def mark_italic(d1, slug, new_chapters) -> int:
    marked = 0
    for c in new_chapters:
        italic = italic_indexes(clean(c["content"]))
        marked += len(json.loads(italic))
        await d1.execute("UPDATE chapters SET italic_paragraphs = ? WHERE novel_id = ? AND chapter_number = ?",
                         [italic, slug, c["chapterNumber"]])
    return marked


async def run(args) -> int:
    from app.core.d1_client import get_d1_client
    d1 = get_d1_client()
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    sources: list[tuple[str | None, Path]] = []
    for book_id, title in NOVELS.items():
        try:
            sources.append((None, download_epub(session, book_id)))
        except Exception as exc:  # Gutenberg rate limits: report and go on
            print(f"{title}: download failed ({exc}), skipped")
    for spec in args.epub:
        slug, _, path = spec.partition("=")
        sources.append((slug, Path(path)))

    if args.apply:
        cols = {c["name"] for c in await d1.query("PRAGMA table_info(chapters)")}
        if "italic_paragraphs" not in cols:
            print("chapters.italic_paragraphs missing in D1: run sql/add_italic.sql first")
            return 1

    report, bad = [], 0
    for slug, path in sources:
        started = time.monotonic()
        novel_obj, chapters, _images, _cover = await asyncio.to_thread(parse_epub_content, path.read_bytes())
        slug = slug or generate_slug(novel_obj.title)
        novel, rows, old_text = await stored_book(d1, slug)
        if novel is None:
            print(f"{slug:45} not stored, skipped")
            continue
        chapters = parsed_like_stored(chapters, rows, old_text)
        cmp = compare(chapters, old_text)
        italic = sum(len(json.loads(italic_indexes(clean(c["content"])))) for c in chapters)
        line = (f"{slug:45} {'same' if cmp['same'] else 'DIFFERS':7} chapters {cmp['old_chapters']:4} -> "
                f"{cmp['new_chapters']:4}  words {cmp['old_words']:7} -> {cmp['new_words']:7}  italic {italic}")
        print(line, flush=True)
        report.append(line)
        if cmp["same"]:
            if args.apply:
                await mark_italic(d1, slug, chapters)
            continue
        lost, examples = lost_words(chapters, old_text)
        print(f"    old story words missing from the new parse: ~{lost}")
        for e in examples[:3]:
            print(f"      e.g. {e}")
        if slug in args.replace and slug not in args.force and lost > max(300, cmp["old_words"] // 500):
            print("    NOT replaced: the new parse would lose story text")
            bad += 1
        elif slug in args.replace:
            notes = await move_positions(d1, slug, rows, old_text, chapters, apply=False)
            for n in notes:
                print("    " + n)
            if args.apply:
                await replace(d1, slug, novel, rows, old_text, chapters)
                await move_positions(d1, slug, rows, old_text, chapters, apply=True)
                print(f"    replaced ({time.monotonic() - started:.0f}s), backup in {BACKUP_DIR / slug}/<time>")
                print("    if this book was analysed: its AI rows still have the old chapter numbers, import them again")
        else:
            bad += 1
    await d1.close()
    print(f"\n{len(report)} books checked, {bad} differ and were left alone"
          + ("" if args.apply else " (dry run: nothing written)"))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apply", action="store_true", help="write to D1/R2 (default: compare only)")
    ap.add_argument("--replace", nargs="*", default=[], help="slugs whose text may be replaced")
    ap.add_argument("--force", nargs="*", default=[],
                    help="slugs to replace despite missing words (checked: edition edits, not lost text)")
    ap.add_argument("--epub", action="append", default=[], help="SLUG=PATH of a local EPUB to check")
    return asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    sys.exit(main())
