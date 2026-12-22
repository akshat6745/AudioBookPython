"""Check the live API as a signed-in user: the calls every app version makes,
then recap, characters and Ask. Your password is typed hidden and sent only to
the API; nothing is stored. Reads only, except that Ask counts and may cache.

    /opt/homebrew/bin/python3 scripts/check_prod_ai.py [--user Akshat] [--novel the-final-empire] [--base URL]
    /opt/homebrew/bin/python3 scripts/check_prod_ai.py --free-limit   # REGISTERS a throwaway free account, then
                                                    # asks 6 questions: the 6th must be refused

The questions and answers are for The Final Empire, read to about chapter 14.
"""
import argparse
import getpass
import json
import re
import secrets
import time
import urllib.error
import urllib.parse
import urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--user", default="Akshat")
ap.add_argument("--novel", default="the-final-empire")
ap.add_argument("--base", default="https://34.3.108.45.sslip.io")
ap.add_argument("--free-limit", action="store_true")
a = ap.parse_args()
token = None


def call(path, body=None):
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(a.base + path, headers=headers,
                                 data=None if body is None else json.dumps(body).encode())
    for _ in range(4):
        result = send(req)
        if path != "/ai/ask" or result[0] != 429:
            break
        print("      (3 questions a minute: waiting 25 s)")
        time.sleep(25)
    return result


def send(req):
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


KNOWN = [("What is Kelsier known as?", "survivor"), ("Who is Vin's brother?", "reen"),
         ("What does burning pewter do?", "strength|strong|physical"),
         ("What does burning tin do?", "sense"),
         ("What job does Kelsier propose to his crew?", "empire|overthrow|luthadel|army|atium")]
NOT_YET = r"(hasn.t|has not|not yet|isn.t|doesn.t|don.t|can.t|haven.t).*(reveal|known?|said|say|told|tell|happen|reach|yet)"
try:
    code, _, _ = call("/health")
except urllib.error.URLError as e:
    raise SystemExit(f"Can't connect to {a.base}: {e.reason}\nmacOS's own Python is too old for this server's "
                     "encryption. Run it with /opt/homebrew/bin/python3 instead.")
if code != 200:
    raise SystemExit(f"The server isn't healthy ({code})")
if a.free_limit:
    a.user, password = "limit_check_" + secrets.token_hex(3), secrets.token_urlsafe(18)
    code, _, _ = call("/register", {"username": a.user, "password": password})
    print(f"registered {a.user}: {code}")
else:
    password = getpass.getpass(f"Password for {a.user}: ")
code, login, _ = call("/userLogin", {"username": a.user, "password": password})
if code != 200:
    raise SystemExit(f"Sign-in failed ({code})")
token = login.get("access_token") or login.get("token") or login.get("accessToken")

if a.free_limit:
    _, books, _ = call("/novels")
    book = next(b for b in books if (b.get("totalChapters") or b.get("chapterCount") or b.get("total_chapters") or 0) > 3)
    slug = book.get("slug") or book.get("id") or book.get("title")
    show("save progress", "/user/progress", {"novelName": slug, "lastChapterRead": 3, "paragraphIndex": 2})
    show("AI status", "/ai/status", note=json.dumps)
    for i, topic in enumerate(["weather", "furniture", "clothes", "food", "journey", "money"], 1):
        show(f"free question {i}", "/ai/ask", {"novel": slug, "question": f"What was said about the {topic} so far?"},
             note=lambda d: f"[{d['source']}] {d['answer'][:90]}", ok=(200,) if i < 6 else (402,))
    show("AI status", "/ai/status", note=json.dumps)
    print("ALL PASSED" if not failed else f"{failed} FAILED")
    raise SystemExit(bool(failed))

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
right = 0
for q, want in KNOWN:
    code, d, took = call("/ai/ask", {"novel": a.novel, "question": q})
    good = code == 200 and bool(re.search(want, d["answer"], re.I))
    right += good
    print(f"{'PASS' if good else 'MISS'}  {q} {code} {took:4.1f}s  [{(d or {}).get('source')}] {str((d or {}).get('answer'))[:160]}")
print(f"{'PASS' if right >= 4 else 'FAIL'}  known answers: {right} of {len(KNOWN)} (4 needed)")
failed += right < 4
code, d, took = call("/ai/ask", {"novel": a.novel, "question": "How does the book end?"})
good = code == 200 and bool(re.search(NOT_YET, d["answer"], re.I | re.S))
failed += not good
print(f"{'PASS' if good else 'FAIL'}  spoiler question refused {code} {took:4.1f}s  {str((d or {}).get('answer'))[:200]}")
print("ALL PASSED" if not failed else f"{failed} FAILED")
raise SystemExit(bool(failed))
