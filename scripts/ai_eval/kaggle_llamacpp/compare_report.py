"""Side-by-side report of two models' analyses of the same chapters.

    python compare_report.py RUN_DIR CHAPTERS_JSONL [--a qwen4-35b-a3b] [--b qwen3-30b-a3b]

RUN_DIR holds <model>.jsonl and summary.json (run_llamacpp.py output).
Writes RUN_DIR/report.md: speed and failure totals, then per chapter the two
summaries, character lists (with facts) and speaker attributions, plus a few
mechanical consistency checks (speaker names not in the cast, speaker
coverage of quoted lines, characters whose name never appears in the text).
Quality is judged by reading the report; the checks only point at suspects.
"""
import argparse
import json
import os
import re


def load(path):
    rows = {}
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            rows[(r["book"], r["chapter"])] = r
    return rows


def quoted(paragraphs):
    return {i for i, p in enumerate(paragraphs) if re.search(r'[“"]', p)}


def checks(rec, paras):
    out = {}
    if not rec or not rec.get("ok"):
        return {"failed": (rec or {}).get("error", "missing")}
    text = "\n".join(paras).lower()
    names = set()
    for c in rec.get("characters", []):
        names.add(c["name"].lower())
        names.update(a.lower() for a in c.get("aliases", []))
    spk = rec.get("speakers", {})
    out["chars"] = len(rec.get("characters", []))
    out["facts"] = sum(len(c.get("facts", [])) for c in rec.get("characters", []))
    q = quoted(paras)
    out["speaker_cover"] = f"{len([k for k in spk if int(k) in q])}/{len(q)}"
    out["speaker_not_in_cast"] = sorted({v for v in spk.values()
                                         if v.lower() not in names and v.lower() != "narrator"})[:6]
    out["chars_not_in_text"] = [c["name"] for c in rec.get("characters", [])
                                if not any(part in text for part in c["name"].lower().split()
                                           if len(part) > 2)][:6]
    return out


def fmt_chars(rec):
    lines = []
    for c in (rec or {}).get("characters", []):
        al = f" ({', '.join(c['aliases'])})" if c.get("aliases") else ""
        facts = "; ".join(c.get("facts", []))[:300]
        lines.append(f"- **{c['name']}**{al}: {c.get('role', '')}" + (f" — facts: {facts}" if facts else ""))
    return "\n".join(lines) or "- (none)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("chapters")
    ap.add_argument("--a", default="qwen4-35b-a3b")
    ap.add_argument("--b", default="qwen3-30b-a3b")
    a = ap.parse_args()
    chapters = [json.loads(l) for l in open(a.chapters, encoding="utf-8")]
    A, B = load(os.path.join(a.run_dir, f"{a.a}.jsonl")), load(os.path.join(a.run_dir, f"{a.b}.jsonl"))
    summary = {}
    sp = os.path.join(a.run_dir, "summary.json")
    if os.path.exists(sp):
        summary = {s["model"]: s for s in json.load(open(sp))}

    out = [f"# {a.a} vs {a.b}: {len(chapters)} chapters\n", "## Totals\n",
           "| | " + " | ".join([a.a, a.b]) + " |", "|---|---|---|"]
    for key, label in [("chapters", "chapters done"), ("run_seconds", "analysis seconds"),
                       ("calls", "model calls"), ("invalid_json", "invalid JSON"),
                       ("timeouts", "timeouts"), ("completion_tokens", "output tokens"),
                       ("slots", "parallel slots"), ("error", "error")]:
        out.append(f"| {label} | " + " | ".join(str(summary.get(m, {}).get(key, "")) for m in (a.a, a.b)) + " |")
    for m, rows in ((a.a, A), (a.b, B)):
        s = summary.get(m, {})
        if s.get("run_seconds") and rows:
            out.append(f"\n{m}: {s['run_seconds'] / len(rows):.1f} s per chapter (wall clock, all books in parallel); "
                       f"failed chapters: {sum(1 for r in rows.values() if not r.get('ok'))}")

    out.append("\n## Per chapter\n")
    for c in chapters:
        k = (c["book"], c["chapter"])
        ra, rb = A.get(k), B.get(k)
        out.append(f"### {c['book']} ch{c['chapter']}: {c['chapter_title'][:60]}\n")
        for m, r in ((a.a, ra), (a.b, rb)):
            out.append(f"**{m}** checks: `{json.dumps(checks(r, c['paragraphs']))}`\n")
            out.append(f"> {(r or {}).get('summary', '(none)')}\n")
            out.append(fmt_chars(r) + "\n")
    path = os.path.join(a.run_dir, "report.md")
    open(path, "w", encoding="utf-8").write("\n".join(out))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
