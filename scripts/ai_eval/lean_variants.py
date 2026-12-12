"""Compare lean variants (one setting off each) against the all-on run on the
same chapters: cost table, thread labels, and every disputed speaker line once.

    python3 scripts/ai_eval/lean_variants.py CHAPTERS.jsonl BOOK [BOOK ...]
        [--ref lean-all] [--disputes out.json] [--verdicts verdicts.json]

Without --verdicts: writes the disputed lines (any variant differing from the
reference, by person) with their context, to be judged once each.
With --verdicts {"book:chapter:para": ["acceptable name", ...] | "none"}:
scores each variant on the judged lines (right / wrong / blank).
"""
import argparse
import glob
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("EVAL_INPUT_ROOT", os.path.join(HERE, "..", "..", "downloads", "ai_eval",
                                                      "qwen4ar", "input"))
sys.path.insert(0, os.path.join(HERE, "kaggle"))
sys.path.insert(0, HERE)
import run_eval as R  # noqa: E402
import lean_calls_fix as F  # noqa: E402

I = R.load_insights()
RUNS = os.path.join(HERE, "..", "..", "downloads", "ai_eval", "haiku-cli")


def recs(path):
    return {r["chapter"]: r for r in map(json.loads, open(path, encoding="utf-8"))}


def same(a, b):
    if a == b:
        return True
    if not a or not b:
        return False
    wa, wb = I._name_words(a), I._name_words(b)
    return bool(wa) and bool(wb) and (wa <= wb or wb <= wa)


def short(t, n=200):
    t = re.sub(r"\s+", " ", t)
    return t if len(t) <= n else t[:n] + "…"


def cost_of(book, tag):
    s = json.load(open(os.path.join(RUNS, f"{book}.{tag}.summary.json")))
    cp = os.path.join(RUNS, f"{book}.{tag}.calls.json")
    if os.path.exists(cp):
        t, _ = F.totals(F.fix(json.load(open(cp))))
        return {"calls": len(json.load(open(cp))), "cost": t["cost"], "out": t["output"],
                "in": t["input"] + t["cache_read"] + t["cache_write"], "seconds": s["seconds"],
                "invalid": s["invalid"]}
    return {"calls": s["calls"], "cost": s["list_cost_usd"], "out": s["completion_tokens"],
            "in": s["prompt_tokens"], "seconds": s["seconds"], "invalid": s["invalid"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("chapters")
    ap.add_argument("books", nargs="+")
    ap.add_argument("--ref", default="lean-all")
    ap.add_argument("--disputes")
    ap.add_argument("--verdicts")
    a = ap.parse_args()
    text = {}
    for r in map(json.loads, open(a.chapters, encoding="utf-8")):
        text[(r["book"], r["chapter"])] = r
    tags = sorted({os.path.basename(p).split(".", 1)[1][:-len(".summary.json")]
                   for b in a.books for p in glob.glob(os.path.join(RUNS, f"{b}.lean-*.summary.json"))})
    variants = [t for t in tags if t != a.ref]

    print("## Cost (all books together)\n")
    print("| setting | calls | in k | out k | list $ | vs all-on | seconds | invalid |")
    print("|---|---|---|---|---|---|---|---|")
    base = None
    for t in [a.ref] + variants:
        c = [cost_of(b, t) for b in a.books if os.path.exists(os.path.join(RUNS, f"{b}.{t}.summary.json"))]
        s = {k: sum(x[k] for x in c) for k in c[0]}
        if base is None:
            base = s["cost"]
        print(f"| {t} | {s['calls']} | {s['in'] / 1000:.0f} | {s['out'] / 1000:.1f} | {s['cost']:.4f} | "
              f"{(s['cost'] / base - 1) * 100:+.0f}% | {s['seconds']:.0f} | {s['invalid']} |")

    print("\n## Thread labels (chapter: label by setting; differing only)\n")
    for b in a.books:
        per = {t: recs(os.path.join(RUNS, f"{b}.{t}.jsonl")) for t in [a.ref] + variants
               if os.path.exists(os.path.join(RUNS, f"{b}.{t}.jsonl"))}
        for ch in sorted(per[a.ref]):
            lab = {t: (per[t].get(ch) or {}).get("thread_label") for t in per}
            if len({v for v in lab.values() if v}) > 1:
                print(f"- {b} ch {ch}: " + "; ".join(f"{t}={v}" for t, v in lab.items()))

    disputes = {}
    totals = {}
    per_run = {}
    for b in a.books:
        for t in [a.ref] + variants:
            path = os.path.join(RUNS, f"{b}.{t}.jsonl")
            if os.path.exists(path):
                per_run[(b, t)] = recs(path)
    for b in a.books:
        ref = per_run[(b, a.ref)]
        for t in variants:
            var = per_run.get((b, t))
            if var is None:
                continue
            tt = totals.setdefault(t, {"lines": 0, "dis": 0, "only_v": 0, "only_ref": 0})
            for ch, rr in ref.items():
                sr, sv = rr.get("speakers") or {}, (var.get(ch) or {}).get("speakers") or {}
                for k in set(sr) | set(sv):
                    x, y = sr.get(k), sv.get(k)
                    tt["lines"] += 1
                    if x and y and same(x, y):
                        continue
                    tt["dis"] += 1
                    tt["only_v"] += bool(y and not x)
                    tt["only_ref"] += bool(x and not y)
                    disputes[f"{b}:{ch}:{k}"] = None
    for key in list(disputes):
        b, ch, k = key.split(":")
        ch = int(ch)
        paras = text[(b, ch)]["paragraphs"]
        d = {"key": key, "prev": short(paras[int(k) - 1], 160) if int(k) else "",
             "line": short(paras[int(k)]), "answers": {}}
        for t in [a.ref] + variants:
            rr = per_run.get((b, t))
            if rr is None:
                continue
            name = ((rr.get(ch) or {}).get("speakers") or {}).get(k) or "(blank)"
            d["answers"].setdefault(name, []).append(t)
        disputes[key] = d
    print("\n## Disagreements with the reference (by person)\n")
    print("| setting | attributed lines (either) | disagree | variant only | reference only |")
    print("|---|---|---|---|---|")
    for t, v in totals.items():
        print(f"| {t} | {v['lines']} | {v['dis']} | {v['only_v']} | {v['only_ref']} |")
    ds = sorted(disputes.values(), key=lambda d: (d["key"].split(":")[0], int(d["key"].split(":")[1]),
                                                    int(d["key"].split(":")[2])))
    print(f"\n{len(ds)} distinct disputed lines")
    if a.disputes:
        json.dump(ds, open(a.disputes, "w"), indent=1, ensure_ascii=False)
    if a.verdicts:
        ver = json.load(open(a.verdicts))
        print("\n## Scores on judged disputed lines (right / wrong / blank)\n")
        print("| setting | right | wrong | blank | judged |")
        print("|---|---|---|---|---|")
        score = {t: [0, 0, 0] for t in [a.ref] + variants}
        for d in ds:
            ok = ver.get(d["key"])
            if ok is None:
                continue
            for name, who in d["answers"].items():
                for t in who:
                    if name == "(blank)":
                        score[t][2] += 1
                        if ok == "none":
                            score[t][0] += 1
                            score[t][2] -= 1
                    elif ok != "none" and any(same(name, g) for g in ok):
                        score[t][0] += 1
                    else:
                        score[t][1] += 1
        for t, (r_, w_, b_) in score.items():
            print(f"| {t} | {r_} | {w_} | {b_} | {r_ + w_ + b_} |")


if __name__ == "__main__":
    main()
