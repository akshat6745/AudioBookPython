"""Record the Claude Code /usage readings (no model call, no cost).

    python3 scripts/ai_eval/usage_snapshot.py                       # just record a reading
    python3 scripts/ai_eval/usage_snapshot.py --phase p3 --before   # start of a phase
    python3 scripts/ai_eval/usage_snapshot.py --phase p3 --after    # end of a phase
    python3 scripts/ai_eval/usage_snapshot.py --phase p5 --before --title "Phase 5: ..." --note "..."

Runs `claude -p "/usage"` (the slash command, printed without calling the
model) and appends the parsed readings to results/haiku-usage-snapshots.jsonl.
With --phase it also fills the phase's before/after in results/haiku-usage-log.json,
which lean_ledger.py shows next to the list cost. Run lean_ledger.py afterwards.

The "Current session" percentage is the 5-hour window and counts ALL Claude
Code use on the account in that window: Haiku runs, but also the interactive
conversation open at the time. The snapshot keeps the raw text so this can be
read back.
"""
import argparse
import json
import os
import re
import subprocess
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
SNAP = os.path.join(RES, "haiku-usage-snapshots.jsonl")
LOG = os.path.join(RES, "haiku-usage-log.json")


def read_usage() -> dict:
    env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
    p = subprocess.run(["claude", "-p", "/usage", "--output-format", "json", "--no-session-persistence"],
                       cwd=tempfile.gettempdir(), env=env, capture_output=True, text=True, timeout=90)
    text = (json.loads(p.stdout).get("result") or "") if p.stdout.strip() else ""
    if not text:
        raise SystemExit(f"/usage printed nothing: {p.stderr[:200]}")
    s = re.search(r"Current session:\s*(\d+)%\s*used(?:\s*·\s*resets\s*([^\n]+))?", text)
    w = re.search(r"Current week \(all models\):\s*(\d+)%\s*used(?:\s*·\s*resets\s*([^\n]+))?", text)
    return {"time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "session_pct": int(s.group(1)) if s else None, "session_resets": s.group(2) if s else None,
            "week_pct": int(w.group(1)) if w else None, "week_resets": w.group(2) if w else None,
            "raw": text}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--before", action="store_true")
    g.add_argument("--after", action="store_true")
    ap.add_argument("--title", default="")
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    if a.phase and not (a.before or a.after):
        ap.error("--phase needs --before or --after")
    snap = read_usage()
    snap.update(phase=a.phase, when=("before" if a.before else "after" if a.after else None),
                note=a.note)
    os.makedirs(RES, exist_ok=True)
    with open(SNAP, "a", encoding="utf-8") as f:
        f.write(json.dumps(snap, ensure_ascii=False) + "\n")
    if a.phase:
        log = json.load(open(LOG)) if os.path.exists(LOG) else {"phases": {}}
        e = log["phases"].setdefault(a.phase, {"title": a.title or a.phase, "usage_5h_before_pct": None,
                                                "usage_5h_after_pct": None, "note": ""})
        if a.title:
            e["title"] = a.title
        e["usage_5h_before_pct" if a.before else "usage_5h_after_pct"] = snap["session_pct"]
        e["usage_week_before_pct" if a.before else "usage_week_after_pct"] = snap["week_pct"]
        if a.note:
            e["note"] = (e.get("note", "") + " " + a.note).strip()
        json.dump(log, open(LOG, "w"), indent=1)
    print(f"{snap['time']}  5h window {snap['session_pct']}% (resets {snap['session_resets']}), "
          f"week {snap['week_pct']}%" + (f"  [{a.phase} {snap['when']}]" if a.phase else ""))


if __name__ == "__main__":
    main()
