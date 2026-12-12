"""Compare two Haiku CLI runs of the same chapters (baseline vs lean) for the
hand-check: every speaker disagreement with its context, lines only one run
attributed, thread labels, summaries, and the token/cost summaries.

    python3 scripts/ai_eval/lean_compare.py treasure-island downloads/ai_eval/lean/ti.jsonl \
        BASE.jsonl LEAN.jsonl [--md out.md]
"""
import argparse
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("EVAL_INPUT_ROOT", os.path.join(HERE, "..", "..", "downloads", "ai_eval",
                                                      "qwen4ar", "input"))
sys.path.insert(0, os.path.join(HERE, "kaggle"))
import run_eval as R  # noqa: E402

I = R.load_insights()


def recs(path):
    return {r["chapter"]: r for r in map(json.loads, open(path, encoding="utf-8"))}


def same(a, b):
    """Same person by name words ('Mr. Darcy' ~ 'Darcy'), for the loose rate."""
    if a == b:
        return True
    wa, wb = I._name_words(a), I._name_words(b)
    return bool(wa) and bool(wb) and (wa <= wb or wb <= wa)


def short(t, n=220):
    t = re.sub(r"\s+", " ", t)
    return t if len(t) <= n else t[:n] + "…"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("book")
    ap.add_argument("chapters")
    ap.add_argument("base")
    ap.add_argument("lean")
    ap.add_argument("--md")
    a = ap.parse_args()
    text = {r["chapter"]: r for r in map(json.loads, open(a.chapters, encoding="utf-8"))
            if r["book"] == a.book}
    B, L = recs(a.base), recs(a.lean)
    out = [f"# {a.book}: baseline vs lean\n"]
    for name, path in (("baseline", a.base), ("lean", a.lean)):
        sp = path.replace(".jsonl", ".summary.json")
        if os.path.exists(sp):
            s = json.load(open(sp))
            out.append(f"- {name}: {s['calls']} calls, {s['seconds']} s, invalid {s['invalid']}, "
                       f"tokens {s.get('tokens')}, ${s['list_cost_usd']}")
    tot = {"both": 0, "agree": 0, "loose": 0, "only_b": 0, "only_l": 0, "first3_dis": 0}
    out.append("\n## Threads\n")
    for ch in sorted(L):
        r = L[ch]
        if r.get("thread_id"):
            out.append(f"- ch {ch} {r['chapter_title'][:40]}: **{r['thread_id']} "
                       f"{r['thread_label']}** ({r['thread_how']}; model said "
                       f"{r.get('thread_pick')!r} {r.get('thread_label_raw')!r}; tail from "
                       f"{r.get('tail_from')}; shown {r.get('threads_shown')}, fresh "
                       f"{r.get('threads_fresh')}){' NOTE DROPPED' if r.get('note_dropped') else ''}"
                       f"\n  - note: {short(r.get('thread_note') or '', 500)}")
    out.append("\n## Speakers\n")
    for ch in sorted(set(B) | set(L)):
        b, l = B.get(ch, {}), L.get(ch, {})
        paras = text[ch]["paragraphs"]
        sb, sl = b.get("speakers") or {}, l.get("speakers") or {}
        quoted = I.quoted_paragraphs(paras)
        first3 = {str(i) for i in quoted[:3]}
        keys = sorted(set(sb) | set(sl), key=int)
        dis = []
        for k in keys:
            x, y = sb.get(k), sl.get(k)
            if x and y:
                tot["both"] += 1
                tot["agree"] += x == y
                tot["loose"] += same(x, y)
                if not same(x, y):
                    dis.append((k, x, y))
                    tot["first3_dis"] += k in first3
            elif x:
                tot["only_b"] += 1
                dis.append((k, x, None))
            else:
                tot["only_l"] += 1
                dis.append((k, None, y))
        out.append(f"### ch {ch} {text[ch]['chapter_title'][:50]}: {len(quoted)} quoted, "
                   f"baseline {len(sb)}, lean {len(sl)}, disagreements {len(dis)}"
                   + (f", lean missing rows {l.get('speaker_lines_missing')}" if l else "")
                   + (f", errors {b.get('error') or b.get('speaker_error') or ''} "
                      f"{l.get('error') or l.get('speaker_error') or ''}"
                      if (b.get('error') or l.get('error') or b.get('speaker_error')
                          or l.get('speaker_error')) else ""))
        for k, x, y in dis:
            i = int(k)
            prev = short(paras[i - 1], 160) if i else ""
            out.append(f"- [{k}]{' (first lines)' if k in first3 else ''} base={x!r} lean={y!r}\n"
                       f"  - prev: {prev}\n  - line: {short(paras[i])}")
    out.append("\n## Summaries\n")
    for ch in sorted(L):
        out.append(f"- ch {ch}\n  - base: {(B.get(ch) or {}).get('summary', '')}\n"
                   f"  - lean: {L[ch].get('summary', '')}")
    head = (f"\nTotals: both attributed {tot['both']}, exact agree {tot['agree']}, same person "
            f"{tot['loose']}, only baseline {tot['only_b']}, only lean {tot['only_l']}, "
            f"disagreements in first 3 lines {tot['first3_dis']}\n")
    out.insert(1, head)
    md = "\n".join(out)
    if a.md:
        open(a.md, "w", encoding="utf-8").write(md)
    print(head)


if __name__ == "__main__":
    main()
