"""In-depth check of the AI features against the LOCAL backend.

    python scripts/local/walkthrough.py [--base http://127.0.0.1:8000] [--db local/dev.sqlite]

Uses the real HTTP API for everything a client does (sign-in, progress,
recap) and reads the local SQLite database to show what happens behind it
(tables, queued jobs, stored insights). Prints each step and writes
downloads/ai_eval/local_walkthrough.md. Exit code 1 if any check fails.
"""
import argparse
import json
import os
import sqlite3
import sys
from datetime import datetime

import httpx

sys.path.insert(0, os.path.dirname(__file__))
from seed_books import PASSWORD, USER  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "..", "downloads", "ai_eval",
                   "local_walkthrough.md")
lines: list[str] = []
failures: list[str] = []


def say(text=""):
    print(text)
    lines.append(text)


def check(ok: bool, what: str):
    say(f"- {'PASS' if ok else 'FAIL'}: {what}")
    if not ok:
        failures.append(what)


def login(base, user, password):
    httpx.post(f"{base}/register", json={"username": user, "password": password}, timeout=30)
    r = httpx.post(f"{base}/userLogin", json={"username": user, "password": password}, timeout=30)
    r.raise_for_status()
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("--db", default="local/dev.sqlite")
    a = ap.parse_args()
    base = a.base
    db = sqlite3.connect(a.db)
    db.row_factory = sqlite3.Row
    q = lambda sql, p=(): [dict(r) for r in db.execute(sql, p).fetchall()]  # noqa: E731

    say(f"# AI features: local walkthrough ({datetime.now():%Y-%m-%d %H:%M})")
    say(f"Backend {base}, database {a.db} (local SQLite, no Cloudflare).")

    # 1. Tables
    say("\n## 1. Tables")
    tables = {r["name"] for r in q("SELECT name FROM sqlite_master WHERE type='table'")}
    for t in ("chapter_insights", "ai_jobs", "ai_usage", "ai_answers", "ai_quota"):
        n = q(f"SELECT count(*) AS n FROM {t}")[0]["n"] if t in tables else None
        check(t in tables, f"table `{t}` exists ({n} rows)")

    hdr = login(base, USER, PASSWORD)
    status = httpx.get(f"{base}/ai/status", headers=hdr, timeout=30).json()
    check(status.get("features") == ["recap"], f"/ai/status features = {status.get('features')}")

    # 2. Books and insights
    say("\n## 2. Books and imported insights")
    say("| book | chapters | analysed | story | front matter | analysed up to |")
    say("|---|---|---|---|---|---|")
    books = q("SELECT id, title, total_chapters FROM novels ORDER BY title")
    for b in books:
        s = q("SELECT count(*) AS n, coalesce(sum(is_story),0) AS story, max(chapter_number) AS hi "
              "FROM chapter_insights WHERE novel_id = ?", (b["id"],))[0]
        say(f"| {b['title'][:40]} | {b['total_chapters']} | {s['n']} | {s['story']} | "
            f"{s['n'] - s['story']} | ch {s['hi']} |")
    check(len(books) >= 1 and all(
        q("SELECT count(*) AS n FROM chapter_insights WHERE novel_id = ?", (b["id"],))[0]["n"] > 0
        for b in books), "every book has imported insights")

    row = q("SELECT ci.*, c.title AS ctitle FROM chapter_insights ci JOIN chapters c "
            "ON c.novel_id = ci.novel_id AND c.chapter_number = ci.chapter_number "
            "WHERE ci.novel_id = 'way-of-kings' AND ci.is_story = 1 "
            "ORDER BY ci.chapter_number DESC LIMIT 1")
    if row:
        r = row[0]
        say(f"\nSample stored row: The Way of Kings ch {r['chapter_number']} \"{r['ctitle']}\"")
        say(f"- summary: {r['summary']}")
        say(f"- characters: {', '.join(c['name'] for c in json.loads(r['characters']))}")
        say(f"- moods: {json.loads(r['mood_tags'])}; model: {r['model']}; prompt v{r['prompt_version']}")

    # 3. Listening queues the next chapters
    say("\n## 3. Saving progress queues analysis of the next chapters")
    slug, ch = "dreadgod-cradle-book-11", 12
    before = {r["chapter_number"] for r in q("SELECT chapter_number FROM ai_jobs WHERE novel_id = ?", (slug,))}
    for _ in range(2):  # twice: no duplicates
        r = httpx.post(f"{base}/user/progress", headers=hdr, timeout=30,
                       json={"novelName": slug, "lastChapterRead": ch, "paragraphIndex": 0})
        r.raise_for_status()
    jobs = q("SELECT chapter_number, status FROM ai_jobs WHERE novel_id = ? AND chapter_number "
             "BETWEEN ? AND ? ORDER BY chapter_number", (slug, ch, ch + 3))
    say(f"Saved progress at Dreadgod chapter {ch} (twice). Jobs: "
        + ", ".join(f"ch{j['chapter_number']}={j['status']}" for j in jobs))
    check([j["chapter_number"] for j in jobs] == list(range(ch, ch + 4)),
          "chapters N..N+3 are queued exactly once each")
    check(all(j["status"] == "queued" for j in jobs if j["chapter_number"] not in before),
          "new jobs wait in the queue (no model runs locally: AI_RUN_JOBS=false)")
    last = q("SELECT max(chapter_number) AS m FROM chapters WHERE novel_id = ?", (slug,))[0]["m"]
    httpx.post(f"{base}/user/progress", headers=hdr, timeout=30,
               json={"novelName": slug, "lastChapterRead": last, "paragraphIndex": 0})
    over = q("SELECT count(*) AS n FROM ai_jobs WHERE novel_id = ? AND chapter_number > ?", (slug, last))[0]["n"]
    check(over == 0, f"nothing queued past the last chapter ({last})")

    # 4. Recap at a few positions
    say("\n## 4. \"Previously…\" recaps (what the app narrates)")
    for slug, ch in (("way-of-kings", 12), ("the-count-of-monte-cristo", 9),
                     ("jane-eyre-an-autobiography", 8), ("pride-and-prejudice", 3)):
        httpx.post(f"{base}/user/progress", headers=hdr, timeout=30,
                   json={"novelName": slug, "lastChapterRead": ch, "paragraphIndex": 0})
        r = httpx.get(f"{base}/ai/recap", params={"novel": slug}, headers=hdr, timeout=30)
        say(f"\n**{slug} at chapter {ch}** → HTTP {r.status_code}")
        if r.status_code == 200:
            for c in r.json()["chapters"]:
                say(f"- ch {c['chapterNumber']} ({c.get('title')}): {c['summary']}")
            nums = [c["chapterNumber"] for c in r.json()["chapters"]]
            front = {x["chapter_number"] for x in q(
                "SELECT chapter_number FROM chapter_insights WHERE novel_id = ? AND is_story = 0", (slug,))}
            check(all(n < ch for n in nums) and not (set(nums) & front),
                  f"{slug}: only earlier story chapters {nums}")

    # 5. Spoiler safety everywhere we have data
    say("\n## 5. Spoiler safety, every book, chapters 1–16")
    bad = 0
    total = 0
    for b in books:
        for ch in range(1, 17):
            httpx.post(f"{base}/user/progress", headers=hdr, timeout=30,
                       json={"novelName": b["id"], "lastChapterRead": ch, "paragraphIndex": 0})
            r = httpx.get(f"{base}/ai/recap", params={"novel": b["id"]}, headers=hdr, timeout=30)
            total += 1
            if r.status_code == 200:
                later = {x["summary"] for x in q(
                    "SELECT summary FROM chapter_insights WHERE novel_id = ? AND chapter_number >= ?",
                    (b["id"], ch))}
                for c in r.json()["chapters"]:
                    if c["chapterNumber"] >= ch or c["summary"] in later - {
                            x["summary"] for x in q("SELECT summary FROM chapter_insights WHERE "
                                                    "novel_id = ? AND chapter_number < ?", (b["id"], ch))}:
                        bad += 1
            elif ch == 1 and r.status_code != 204:
                bad += 1
    check(bad == 0, f"{total} recap requests: no chapter at or after the current one, ever")

    # 6. Edge cases
    say("\n## 6. Edge cases")
    httpx.post(f"{base}/user/progress", headers=hdr, timeout=30,
               json={"novelName": "way-of-kings", "lastChapterRead": 1, "paragraphIndex": 0})
    r = httpx.get(f"{base}/ai/recap", params={"novel": "way-of-kings"}, headers=hdr, timeout=30)
    check(r.status_code == 204, f"chapter 1 → 204 (nothing before it), got {r.status_code}")
    httpx.post(f"{base}/user/progress", headers=hdr, timeout=30,
               json={"novelName": "way-of-kings", "lastChapterRead": 60, "paragraphIndex": 0})
    r = httpx.get(f"{base}/ai/recap", params={"novel": "way-of-kings"}, headers=hdr, timeout=30)
    check(r.status_code == 204, f"chapter 60 (not analysed nearby) → 204, got {r.status_code}")
    other = login(base, "demo_other", PASSWORD)
    r = httpx.get(f"{base}/ai/recap", params={"novel": "way-of-kings"}, headers=other, timeout=30)
    check(r.status_code == 404, f"another user asking about this user's private book → 404, got {r.status_code}")
    r = httpx.get(f"{base}/ai/recap", params={"novel": "way-of-kings"}, timeout=30)
    check(r.status_code == 401, f"signed out → 401, got {r.status_code}")

    # 7. Speakers, for eyeballing
    say("\n## 7. Who speaks (Monte Cristo ch 6, first 8 attributed lines)")
    row = q("SELECT ci.speakers, c.r2_content_path FROM chapter_insights ci JOIN chapters c ON "
            "c.novel_id = ci.novel_id AND c.chapter_number = ci.chapter_number "
            "WHERE ci.novel_id = 'the-count-of-monte-cristo' AND ci.chapter_number = 6")
    if row:
        import gzip
        path = os.path.join(os.path.dirname(a.db), "r2", "local", row[0]["r2_content_path"])
        paras = [p.strip() for p in gzip.decompress(open(path, "rb").read()).decode().split("\n\n") if p.strip()]
        for i, name in list(json.loads(row[0]["speakers"]).items())[:8]:
            say(f"- **{name}**: {paras[int(i)][:110]}")

    # Leave the demo user somewhere a recap shows (see make_recap_due.py).
    httpx.post(f"{base}/user/progress", headers=hdr, timeout=30,
               json={"novelName": "way-of-kings", "lastChapterRead": 12, "paragraphIndex": 0})

    say(f"\n## Result: {'ALL CHECKS PASSED' if not failures else f'{len(failures)} FAILED'}")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w").write("\n".join(lines) + "\n")
    print(f"\nReport: {os.path.abspath(OUT)}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
