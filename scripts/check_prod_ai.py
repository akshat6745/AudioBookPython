"""Check the live API as a signed-in user: the calls every app version makes,
then recap, characters and Ask. Your password is typed hidden and sent only to
the API; nothing is stored. Reads only, except that Ask may cache an answer.

    python3 scripts/check_prod_ai.py [--user Akshat] [--novel the-final-empire] [--base URL]
"""
import argparse
import getpass
import json
import time
import urllib.error
import urllib.parse
import urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--user", default="Akshat")
ap.add_argument("--novel", default="the-final-empire")
ap.add_argument("--base", default="https://34.3.108.45.sslip.io")
ap.add_argument("--ask", default="What does burning tin do?")
a = ap.parse_args()
token = None


def call(path, body=None):
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(a.base + path, headers=headers,
                                 data=None if body is None else json.dumps(body).encode())
    start = time.time()
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            code, raw = r.status, r.read()
    except urllib.error.HTTPError as e:
        code, raw = e.code, e.read()
    try:
        data = json.loads(raw or b"null")
    except ValueError:
        data = None
    return code, data, time.time() - start


failed = 0


def show(name, path, body=None, note=lambda d: "", ok=(200,)):
    global failed
    code, data, took = call(path, body)
    good = code in ok
    failed += not good
    text = note(data) if code == 200 else (data or {}).get("detail", "") if isinstance(data, dict) or data is None else ""
    print(f"{'PASS' if good else 'FAIL'}  {name:<22} {code}  {took:4.1f}s  {text}")


code, login, _ = call("/userLogin", {"username": a.user, "password": getpass.getpass(f"Password for {a.user}: ")})
if code != 200:
    raise SystemExit(f"Sign-in failed ({code})")
token = login.get("access_token") or login.get("token") or login.get("accessToken")
n = urllib.parse.quote(a.novel)
print("-- calls older app versions make")
show("library", "/novels", note=lambda d: f"{len(d)} entries")
show("chapter list", f"/chapters-with-pages/{n}?page=1")
show("chapter text", f"/chapter?chapterNumber=3&novelName={n}")
show("reading progress", "/user/progress")
print("-- new features")
show("AI status", "/ai/status", note=json.dumps)
show("analysed books", "/ai/analysis", note=lambda d: json.dumps(d.get("novels"))[:150])
show("recap", f"/ai/recap?novel={n}",
     note=lambda d: f"{len(d['chapters'])} chapters: " + (d["chapters"][-1]["summary"][:140] if d["chapters"] else ""))
show("characters", f"/ai/cast?novel={n}", note=lambda d: json.dumps(d)[:150])
show("ask", "/ai/ask", {"novel": a.novel, "question": a.ask}, note=lambda d: f"[{d['source']}] {d['answer'][:200]}")
print("ALL PASSED" if not failed else f"{failed} FAILED")
raise SystemExit(bool(failed))
