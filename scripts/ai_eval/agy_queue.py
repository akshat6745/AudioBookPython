"""Analyse books one after another with agy (Gemini), resumable and quota-aware.

    python scripts/ai_eval/agy_queue.py [--wait-pid PID] [--model M] BOOK=CHAPTERS.jsonl[+SEED.jsonl...] ...

Each book runs in passes of haiku_cli_eval.py --cli agy. A pass is seeded with
every finished record so far (the optional SEED files, e.g. earlier Haiku
chapters or an earlier agy run, plus all earlier agy passes), so a pass only analyses what is missing:
chapters that failed, or that a stopped run never reached. A book gets up to
3 passes. The runner waits out the 5-hour quota by itself and exits with code
3 at the weekly floor: the queue then stops; rerun the same command later to
continue where it stopped.

Outputs: downloads/ai_eval/haiku-cli/<book>.agy-p<N>.jsonl (one per pass);
merged: <book>.agy-all.jsonl (agy records only, for import: passes plus seed
files whose name contains ".agy").
"""
import argparse
import glob
import json
import os
import sqlite3
import subprocess
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "downloads", "ai_eval", "haiku-cli")
PASSES = 3
AI_DB = os.path.join(ROOT, "local", "ai.sqlite")
MARK = "agy-local"  # ai_jobs.error tag: rows this queue owns, never the app's own jobs


def mark_running(book, chapters):
    """Show the book as being analysed in the app (local AI database only):
    leased ai_jobs rows that expire by themselves if the queue dies."""
    if not os.path.exists(AI_DB):
        return
    with sqlite3.connect(AI_DB) as db:
        db.execute("DELETE FROM ai_jobs WHERE novel_id = ? AND error = ?", (book, MARK))
        db.executemany(
            "INSERT OR IGNORE INTO ai_jobs (novel_id, chapter_number, status, leased_until, error) "
            "VALUES (?, ?, 'leased', datetime('now', '+1 day'), ?)",
            [(book, n, MARK) for n in chapters])


def ok_records(paths):
    recs = {}
    for p in paths:
        if not os.path.exists(p):
            continue
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            if r.get("ok"):
                recs[r["chapter"]] = r
    return recs


def log(msg):
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}", flush=True)


def run_book(book, chapters, seeds, model):
    numbers = {json.loads(line)["chapter"] for line in open(chapters, encoding="utf-8")}
    for _ in range(PASSES):
        passes = sorted(glob.glob(os.path.join(OUT, f"{book}.agy-p*.jsonl")))
        mine = ok_records([s for s in seeds if ".agy" in os.path.basename(s)] + passes)
        done = ok_records(seeds) | mine
        missing = sorted(numbers - set(done))
        with open(os.path.join(OUT, f"{book}.agy-all.jsonl"), "w", encoding="utf-8") as f:
            for n in sorted(mine):
                f.write(json.dumps(mine[n], ensure_ascii=False) + "\n")
        mark_running(book, missing)
        if not missing:
            log(f"{book}: all {len(numbers)} chapters done")
            return 0
        n = len(passes) + 1
        seed_path = os.path.join(OUT, f"{book}.agy-seed-p{n}.jsonl")
        with open(seed_path, "w", encoding="utf-8") as f:
            for k in sorted(done):
                f.write(json.dumps(done[k], ensure_ascii=False) + "\n")
        log(f"{book}: pass {n}, {len(missing)} chapters to analyse")
        code = subprocess.call(
            [sys.executable, os.path.join(ROOT, "scripts", "ai_eval", "haiku_cli_eval.py"),
             "--cli", "agy", "--model", model, "--no-session", "--book", book,
             "--chapters", chapters, "--lean", "--seed", seed_path, "--tag", f"agy-p{n}"],
            cwd=ROOT, env={**os.environ,
                           "LEAN_KEEP_REPLIES": os.path.join(OUT, f"{book}.agy-p{n}.replies.jsonl")})
        if code == 3:
            log(f"{book}: weekly quota floor reached; queue stopped")
            mark_running(book, [])
            return 3
        if code != 0:
            log(f"{book}: pass {n} exited with {code}")
    log(f"{book}: still incomplete after {PASSES} passes")
    mark_running(book, [])
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wait-pid", type=int)
    ap.add_argument("--model", default="gemini-4-hydrogen-low")  # pilot 2026-12-14: same speakers as medium, half the output
    ap.add_argument("books", nargs="+", help="book=chapters.jsonl[+seed.jsonl...]")
    args = ap.parse_args()
    if args.wait_pid:
        log(f"waiting for pid {args.wait_pid}")
        while True:
            try:
                os.kill(args.wait_pid, 0)
            except ProcessLookupError:
                break
            time.sleep(30)
    for spec in args.books:
        book, _, files = spec.partition("=")
        chapters, *seeds = files.split("+")
        if run_book(book, chapters, seeds, args.model) == 3:
            sys.exit(3)
    log("queue finished")


if __name__ == "__main__":
    main()
