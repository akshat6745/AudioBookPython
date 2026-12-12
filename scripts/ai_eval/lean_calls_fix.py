"""Per-turn tokens and cost from a lean .calls.json written before the
runtime recorded deltas. On --resume the Claude CLI reports the session's
cumulative usage and cost; a resumed entry belongs to the session whose last
entry has the same uncached input (+2 tokens per turn).

    python3 scripts/ai_eval/lean_calls_fix.py X.calls.json   (prints corrected totals)
"""
import json
import sys

KEYS = ("input", "cache_read", "cache_write", "output", "cost")


def fix(entries):
    sessions, out = [], []
    for e in entries:
        if e.get("delta"):          # already per turn
            out.append(e)
            continue
        if not e["resume"]:
            d = dict(e)
            if e["session"]:
                sessions.append(e)
        else:
            cands = [s for s in sessions if 0 < e["input"] - s["input"] <= 4]
            if not cands:
                raise SystemExit(f"no session for {e}")
            s = cands[-1]
            d = {**e, **{k: e[k] - s[k] for k in KEYS}}
            sessions[sessions.index(s)] = e
        out.append(d)
    return out


def totals(entries):
    t = {k: 0 for k in KEYS}
    by = {}
    for e in entries:
        tag = e["tag"].split("/")[0] + ("/retry" if "/retry" in e["tag"] else "")
        b = by.setdefault(tag, {"calls": 0, **{k: 0 for k in KEYS}})
        b["calls"] += 1
        for k in KEYS:
            t[k] += e[k]
            b[k] += e[k]
    return t, by


if __name__ == "__main__":
    for p in sys.argv[1:]:
        t, by = totals(fix(json.load(open(p))))
        print(p.split("/")[-1], {k: round(v, 4) if k == "cost" else v for k, v in t.items()})
        for tag, b in by.items():
            print("   ", tag.ljust(14), {k: round(v, 4) if k == "cost" else v for k, v in b.items()})
