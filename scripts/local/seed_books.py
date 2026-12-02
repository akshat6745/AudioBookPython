"""Seed the local backend: a demo user and EPUBs uploaded through the real
/upload-epub endpoint (fixed parser -> SQLite + local chapter files).

    python scripts/local/seed_books.py [--base http://127.0.0.1:8000] EPUB...

Prints the user, password and each book's slug and chapter count.
"""
import argparse
import sys

import httpx

USER, PASSWORD = "demo_reader", "Demo-reader-2026!"


def login(base: str) -> str:
    r = httpx.post(f"{base}/register", json={"username": USER, "password": PASSWORD}, timeout=30)
    if r.status_code not in (200, 400):  # 400: already exists
        sys.exit(f"register failed: {r.status_code} {r.text}")
    r = httpx.post(f"{base}/userLogin", json={"username": USER, "password": PASSWORD}, timeout=30)
    r.raise_for_status()
    return r.json()["access_token"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("epubs", nargs="+")
    a = ap.parse_args()
    token = login(a.base)
    print(f"user {USER} / password {PASSWORD}")
    for path in a.epubs:
        with open(path, "rb") as f:
            r = httpx.post(f"{a.base}/upload-epub", headers={"Authorization": f"Bearer {token}"},
                           files={"file": (path.rsplit("/", 1)[-1], f, "application/epub+zip")},
                           timeout=600)
        if r.status_code != 200:
            print(f"FAILED {path}: {r.status_code} {r.text[:200]}")
            continue
        b = r.json()
        print(f"{b.get('slug') or '(exists)':45} {b['chapterCount']:4} chapters  {b['title']}")


if __name__ == "__main__":
    main()
