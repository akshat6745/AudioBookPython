"""The hand check of a finished run.

  review.py sum   BOOK FILE FIRST LAST        summaries, and why the checker changed any
  review.py scan  BOOK FILE FIRST LAST        lines to look at: no speaker, a tag that disagrees, speech without quote marks
  review.py names BOOK                        names of the people list the text never prints: wrong spelling, or a later chapter
  review.py show  BOOK FILE C:FROM:TO:CHARS.. paragraphs with their speaker
  review.py merge BOOK FILE FIRST LAST FIXES  apply fixes, add to BOOK.reviewed.jsonl
  review.py done  BOOK                        which chapters are still missing

FIXES is JSON: {"undo":[ch], "sum":{"ch":"text"}, "lab":[[ch,from,to,"name"]], "none":[[ch,paragraph]]}
undo: the summary as it was before the checker changed it. BOOK: downloads/ai_eval/novels/BOOK.jsonl
"""
import collections
import json
import os
import re
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
os.chdir(ROOT)
sys.path[:0] = ["scripts/ai_eval", "."]
import sonnet_edit as E  # noqa: E402

SAY = (r"(?:said|says|cried|replied|answered|asked|added|returned|continued|observed|exclaimed|repeated|"
       r"whispered|murmured|muttered|shouted)")
NAME = r"(?:Mr\. |Mrs\. |Miss |Dr\. |Lord |Lady |Sir )?[A-Z][\w’'-]+(?: [A-Z][\w’'-]+)*"
TAG = re.compile(rf"\b{SAY} (?:the )?({NAME})|\b({NAME}) {SAY}\b")
# "राजा बोले—भगवन्!" or "HAMLET. To be": speech printed without quote marks
BARE = re.compile(r"^[\[(]?\s*(?:[^‘“—]{2,45}(?:कहा|बोले|बोली|बोला|पूछा|कहते हैं|उत्तर दिया)\s*—\s*[\])]?\s*[^‘“\s]"
                  r"|[A-Z][A-Z .’'-]{2,30}[.:—]\s*[A-Z(])")
# "the real fortune-teller asked", for a line given to "the tarot woman"
DESC = re.compile(rf"\b[Tt]he ((?:[a-z][\w’'-]* ){{0,3}}[a-z][\w’'-]*) {SAY}\b")
PRONOUN = {"He", "She", "It", "They", "I", "We", "You", "Then", "And", "But", "So"}


def load(f):
    return {r["chapter"]: r for r in map(json.loads, open(f, encoding="utf-8"))}


def not_speech(p):
    """Narration whose only quotes are single terms: “stars”, the “Iron Age”."""
    said = re.findall(r"“([^”]*)”", p)
    return bool(said) and p.count("“") == len(said) and not p.startswith("“") and not re.search(rf"\b{SAY}\b", p) \
        and not any(re.search(r"[.,!?…—-][’'\"]*$", x.strip()) for x in said)


def scan(T, R, a, b, others):
    for c in range(a, b + 1):
        sp, ps = R[c].get("speakers") or {}, T[c]["paragraphs"]
        if R[c].get("story") is False:
            print(f"# {c} not story")
            continue
        print(f"# {c}", dict(collections.Counter(sp.values()).most_common(8)))
        alias = collections.defaultdict(set)
        for x in R[c].get("characters") or []:
            for n in (x["name"], *(x.get("aliases") or [])):
                alias[x["name"]] |= set(re.findall(r"[\w’'-]+", n))
        for n, main in others.items():
            alias[main] |= set(re.findall(r"[\w’'-]+", n))
        q, inside = set(E.quoted(ps)), set(E.inside(ps))
        for i, p in enumerate(ps):
            who = sp.get(str(i))
            if i in q and not who:
                print("  NO SPEAKER", i, p[:90])
            elif i in inside and not who:
                k = max(p.find("“"), p.find("‘"))
                print("  quote in narration", i, p[max(0, k - 45):k + 35])
            elif not who and BARE.match(p):
                print("  SPEECH WITHOUT QUOTES?", i, p[:90])
            if who and not_speech(p):
                print("  NOT SPEECH?", i, who, "|", p[max(0, p.find("“") - 40):p.find("“") + 40])
            if who and i in q:
                m = TAG.search(re.sub(r"“[^”]*(”|$)", " ", p))
                n = m and (m[1] or m[2])
                if n and n not in PRONOUN and not set(re.findall(r"[\w’'-]+", n)) & (alias[who] | set(who.split())):
                    print("  TAG DISAGREES", i, who, "| tag:", n, "|", p[:90])
                m = DESC.search(re.sub(r"“[^”]*(”|$)", " ", p))
                if m and who.startswith("the ") and not {"and", "would", "had", "of"} & set(m[1].split()) and not set(m[1].split()) & set(who.split()):
                    print("  DESCRIBED AS", i, who, "| tag: the", m[1], "|", p[:70])
                stem = who.rstrip("्")
                if E.HINDI.search(p) and any(stem + x in p[:75] for x in ("ने", "के", "को", "का", "की", "से", "जी")):
                    print("  TELLER?", i, who, "|", p[:90])      # narration inside a tale given to a character


def merge(book, f, T, a, b, fx):
    out = f"downloads/ai_eval/haiku-cli/{book}.reviewed.jsonl"
    R, N = load(out) if os.path.exists(out) else {}, load(f)
    R.update({c: N[c] for c in range(a, b + 1)})

    def summary(c, text):
        R[c]["summary"] = text
        if len(R[c].get("sections") or []) == 1:
            R[c]["sections"][0]["summary"] = text
    for c in fx.get("undo", []):
        summary(c, R[c]["summary_check"]["was"])
    for c, t in fx.get("sum", {}).items():
        summary(int(c), t)
    for c in range(a, b + 1):
        sp = R[c].setdefault("speakers", {})
        sp.update(E.carry_on(sp, T[c]["paragraphs"]))
        sp.update(E.one_teller(sp, T[c]["paragraphs"]))
    drop = [(c, int(i)) for c in range(a, b + 1) for i in R[c]["speakers"] if not_speech(T[c]["paragraphs"][int(i)])]
    for c, i in drop:
        del R[c]["speakers"][str(i)]
    print("narration with a quoted term, speaker removed:", drop)
    for c, x, y, who in fx.get("lab", []):
        if y >= len(T[c]["paragraphs"]):
            sys.exit(f"chapter {c} has no paragraph {y}")
        for i in range(x, y + 1):
            R[c]["speakers"][str(i)] = who
    for c, i in fx.get("none", []):
        R[c]["speakers"].pop(str(i), None)
    E.fill_cast(R)
    with open(out + ".new", "w", encoding="utf-8") as w:
        w.writelines(json.dumps(R[c], ensure_ascii=False) + "\n" for c in sorted(R))
    os.replace(out + ".new", out)
    left = [(c, i) for c in range(a, b + 1) if R[c].get("story") is not False
            for i in E.quoted(T[c]["paragraphs"]) if not R[c]["speakers"].get(str(i))]
    print("still no speaker:", left)
    print("spoken paragraphs:", sum(1 for c in range(a, b + 1) for v in R[c]["speakers"].values() if v))


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    mode, book, rest = sys.argv[1], sys.argv[2], sys.argv[3:]
    T = load(f"downloads/ai_eval/novels/{book}.jsonl")
    if mode == "names":
        text = " ".join(p for r in T.values() for p in r["paragraphs"])
        people = E.list_names(open(f"scripts/ai_eval/people/{book}.txt", encoding="utf-8").read())
        print(f"chapters {min(T)}-{max(T)}, never printed:", sorted(n for n in {*people, *people.values()} if n not in text))
        return
    if mode == "done":
        f = f"downloads/ai_eval/haiku-cli/{book}.reviewed.jsonl"
        R = load(f) if os.path.exists(f) else {}
        print(len(R), "of", len(T), "chapters reviewed. Missing:",
              [(c, (T[c].get("chapter_title") or "")[:40]) for c in sorted(T) if c not in R])
        print("without a summary:", [c for c in sorted(R) if R[c].get("story") is not False and not R[c].get("summary")])
        return
    R = load(rest[0])
    if mode == "show":
        for part in rest[1:]:
            c, x, y, n = map(int, part.split(":"))
            ps = T[c]["paragraphs"]
            for i in range(x, min(y + 1, len(ps))):
                p = ps[i]
                print(c, i, R[c]["speakers"].get(str(i)), "|", p if len(p) < n else p[:n * 2 // 3] + " ... " + p[-n // 3:])
            print()
        return
    a, b = int(rest[1]), int(rest[2])
    if mode == "sum":
        for c in range(a, b + 1):
            k = R[c].get("summary_check") or {}
            print("#", c, (T[c].get("chapter_title") or "")[:60], "|", R[c].get("summary"))
            if k.get("status", "ok") != "ok":
                print("  CHECKER", k["status"], [p["why"][-160:] for p in k.get("problems", [])], "\n  WAS", k.get("was"))
    elif mode == "scan":
        people = f"scripts/ai_eval/people/{book}.txt"
        scan(T, R, a, b, E.list_names(open(people, encoding="utf-8").read()) if os.path.exists(people) else {})
    elif mode == "merge":
        merge(book, rest[0], T, a, b, json.loads(rest[3]) if len(rest) > 3 else {})
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
