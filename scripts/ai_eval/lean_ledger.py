"""Ledger of the Haiku CLI runs: calls, tokens, list cost and the user's own
/usage readings, per run and per phase. Rebuilt from the run files, so run it
again after any new run:

    python3 scripts/ai_eval/lean_ledger.py        # writes results/haiku-usage-ledger.md

/usage is a Claude Code command only the user can run. Their readings go in
results/haiku-usage-log.json (one entry per phase: percent of the 5-hour
limit before and after, and the 7-day figure if wanted); the ledger shows
them next to the list cost, so the % per $ can be learned over time.

Lean runs written before the runtime logged per-turn usage have cumulative
numbers in their summary (the CLI reports session totals on --resume); those
are recomputed from <run>.calls.json (lean_calls_fix.fix).
"""
import glob
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
RUNS = os.path.join(ROOT, "downloads", "ai_eval", "haiku-cli")
RES = os.path.join(HERE, "results")
LOG = os.path.join(RES, "haiku-usage-log.json")
OUT = os.path.join(RES, "haiku-usage-ledger.md")
sys.path.insert(0, HERE)
import lean_calls_fix as F  # noqa: E402

# Pro 5-hour limit: the Sherlock 9-12 baseline ($0.116 list) moved /usage by 1%.
USD_PER_PCT = 0.116

PHASES = [  # (key, title, which runs)
    ("p0", "Phase 0: first CLI baselines (production prompts, --json-schema)",
     lambda n, tag: tag == ""),
    ("p1s", "Phase 1a: lean smoke test", lambda n, tag: n.startswith("smoke/")),
    ("p1", "Phase 1: baseline and first lean on WoK, Treasure Island, Sherlock",
     lambda n, tag: tag in ("baseline", "lean")),
    ("p3", "Phase 3: fixed lean on NEW chapters (continuing each book)",
     lambda n, tag: tag == "lean2"),
    ("p5", "Phase 5: Haiku thinking on vs off (same prompt)",
     lambda n, tag: tag.startswith(("think-", "lean-v", "lean-all-8", "probe"))),
    ("p6", "Phase 6: thread notes on vs off on Way of Kings (new chapters)",
     lambda n, tag: tag.startswith("wok-threads")),
    ("p7", "Phase 7: final settings on a whole new novel (The Shining)",
     lambda n, tag: tag.startswith("final")),
    ("p4", "Phase 4: single-setting runs (one lean piece off)",
     lambda n, tag: tag.startswith("lean-")),
    ("px", "Other runs", lambda n, tag: True),
]


def word_index():
    idx = {}
    files = glob.glob(os.path.join(ROOT, "downloads", "ai_eval", "lean", "*.jsonl")) + [
        os.path.join(ROOT, "downloads", "ai_eval", "qwen4ar", "input", "ds", "chapters.jsonl"),
        os.path.join(ROOT, "downloads", "ai_eval", "gutenberg_all", "chapters.jsonl")]
    for f in files:
        if not os.path.exists(f) or os.path.basename(f).startswith(("cmp", "estimate")):
            continue
        for line in open(f, encoding="utf-8"):
            try:
                r = json.loads(line)
                idx.setdefault((r["book"], r["chapter"]), sum(len(p.split()) for p in r["paragraphs"]))
            except (ValueError, KeyError):
                continue
    return idx


def run_info(summary_path, idx):
    s = json.load(open(summary_path))
    rel = os.path.relpath(summary_path, RUNS)
    base = rel[:-len(".summary.json")]
    book = s["book"]
    tag = base.split("/")[-1][len(book) + 1:] if base.split("/")[-1] != book else ""
    jl = summary_path.replace(".summary.json", ".jsonl")
    chs = [json.loads(line)["chapter"] for line in open(jl, encoding="utf-8")] if os.path.exists(jl) else []
    words = sum(idx.get((book, c), 0) for c in chs)
    tok = s.get("tokens")
    cost, calls = s["list_cost_usd"], s["calls"]
    note = ""
    calls_path = summary_path.replace(".summary.json", ".calls.json")
    if os.path.exists(calls_path):
        entries = json.load(open(calls_path))
        fixed = F.fix(entries)
        t, _ = F.totals(fixed)
        if any(not e.get("delta") for e in entries if e["resume"]):
            note = "recomputed per turn"
        tok = {k: t[k] for k in ("input", "cache_read", "cache_write", "output")}
        cost, calls = round(t["cost"], 4), len(entries)
    return {"run": base, "book": book, "tag": tag, "end": os.path.getmtime(summary_path),
            "seconds": s["seconds"], "chapters_run": len(chs), "words": words, "calls": calls,
            "invalid": s["invalid"], "tokens": tok, "prompt_tokens": s.get("prompt_tokens"),
            "completion_tokens": s.get("completion_tokens"), "cost": cost, "note": note}


def main():
    idx = word_index()
    runs = [run_info(p, idx) for p in sorted(glob.glob(os.path.join(RUNS, "**", "*.summary.json"),
                                                       recursive=True))]
    for r in runs:
        r["phase"] = next(k for k, _, f in PHASES if f(r["run"], r["tag"]))
    log = json.load(open(LOG)) if os.path.exists(LOG) else {"phases": {}}
    for k, title, _ in PHASES:       # make sure every phase has an entry to fill in
        log["phases"].setdefault(k, {"title": title, "usage_5h_before_pct": None,
                                      "usage_5h_after_pct": None, "note": ""})
    for k, e in log["phases"].items():   # phases added by usage_snapshot.py keep their title
        if k not in {x[0] for x in PHASES}:
            PHASES.insert(-1, (k, e.get("title", k), lambda n, tag: False))
    json.dump(log, open(LOG, "w"), indent=1)

    out = ["# Haiku CLI runs: cost ledger", "",
           f"Rebuilt {time.strftime('%Y-%m-%d %H:%M')} by `scripts/ai_eval/lean_ledger.py`. "
           "List cost = Claude's `total_cost_usd` (Haiku 5.5 API list prices, not what the "
           "subscription charges). `% 5h (est.)` = list cost / $0.116 per 1% (measured once: "
           "Sherlock 9-12 baseline). `% 5h (/usage)` = the difference of the readings the user "
           "typed into `haiku-usage-log.json`.", ""]
    tot_cost = 0.0
    for k, title, _ in PHASES:
        rs = [r for r in runs if r["phase"] == k]
        if not rs:
            continue
        pcost = sum(r["cost"] for r in rs)
        tot_cost += pcost
        e = log["phases"][k]
        b, a = e.get("usage_5h_before_pct"), e.get("usage_5h_after_pct")
        seen = f"{a - b:+.1f}%" if isinstance(a, (int, float)) and isinstance(b, (int, float)) else "not recorded"
        out += [f"## {title}", "",
                f"List cost ${pcost:.3f} (est. {pcost / USD_PER_PCT:.1f}% of the 5-hour limit); "
                f"/usage change: **{seen}**" + (f". {e['note']}" if e.get("note") else ""), "",
                "| run | ended | chapters | words | calls | in (uncached) | cache read | cache write | out | list $ | $ per 1k words | invalid |",
                "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in rs:
            t = r["tokens"] or {}
            inp = f"{t['input']:,}" if t else f"{r['prompt_tokens']:,} (all in)"
            out.append(
                f"| {r['run']}{' (' + r['note'] + ')' if r['note'] else ''} | "
                f"{time.strftime('%H:%M', time.localtime(r['end']))} | {r['chapters_run']} | "
                f"{r['words']:,} | {r['calls']} | {inp} | {t.get('cache_read', '')} | "
                f"{t.get('cache_write', '')} | "
                f"{(t.get('output') if t else r['completion_tokens']):,} | {r['cost']:.4f} | "
                f"{(r['cost'] / r['words'] * 1000) if r['words'] else 0:.4f} | {r['invalid']} |")
        out.append("")
    snaps = os.path.join(RES, "haiku-usage-snapshots.jsonl")
    if os.path.exists(snaps):
        out += ["## /usage snapshots (5-hour window includes ALL Claude Code use, this chat too)", "",
                "| time | 5h window | week | phase | note |", "|---|---|---|---|---|"]
        for line in open(snaps, encoding="utf-8"):
            x = json.loads(line)
            out.append(f"| {x['time']} | {x['session_pct']}% (resets {x['session_resets']}) | "
                       f"{x['week_pct']}% | {(x.get('phase') or '') + ' ' + (x.get('when') or '')} | "
                       f"{x.get('note') or ''} |")
        out.append("")
    out += [f"**All runs: ${tot_cost:.3f} list, est. {tot_cost / USD_PER_PCT:.1f}% of one 5-hour limit.**", "",
            "Around each phase: `python3 scripts/ai_eval/usage_snapshot.py --phase KEY --before` "
            "and `--after`, then `python3 scripts/ai_eval/lean_ledger.py`.", ""]
    open(OUT, "w", encoding="utf-8").write("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
