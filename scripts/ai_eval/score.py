"""Score Kaggle eval outputs against the chapter text (no gold labels needed).

    python scripts/ai_eval/score.py chapters.jsonl OUT_DIR

Writes OUT_DIR/report.md (metrics table) and OUT_DIR/summaries.md (summaries
side by side, for reading against the book). Metrics:

- speakers vs silver labels: quoted paragraphs with exactly one explicit
  dialogue tag naming someone ("…,” Lindon said / said Lindon). Precision =
  attributed correctly / attributed; coverage = attributed / silver.
- names grounded: share of extracted characters whose name appears in the chapter.
- summary grounding: share of capitalised words in the summary (not first in a
  sentence) that appear in the chapter or the known cast. Low = invented names.
- agreement: pairwise share of quoted paragraphs given the same speaker.
"""
import glob
import itertools
import json
import os
import re
import sys

VERBS = ("said|asked|replied|whispered|shouted|muttered|called|answered|snapped|"
         "growled|added|yelled|murmured|demanded|continued|insisted|explained|"
         "admitted|agreed|sighed|told|cried|hissed|barked|laughed|repeated|began|"
         "protested|declared|announced|grunted|breathed|warned|offered")
NAME = r"((?:[A-Z][\w'’-]+)(?:\s+[A-Z][\w'’-]+){0,2})"
NOT_NAMES = {"he", "she", "they", "i", "you", "it", "we", "the", "his", "her", "a",
             "someone", "one", "but", "and", "then", "when", "as", "everyone"}
TAG_PATTERNS = [
    re.compile(rf"[,?!—…][”\"]\s+{NAME}\s+(?:{VERBS})\b"),
    re.compile(rf"[,?!—…][”\"]\s+(?:{VERBS})\s+{NAME}"),
    re.compile(rf"(?:^|[.!?]\s+){NAME}\s+(?:{VERBS})[,:]?\s+[“\"]"),
]
TITLES = {"sir", "ser", "lord", "lady", "king", "prince", "master", "mister", "mr",
          "mrs", "elder", "the", "of", "and"}


def tokens(name):
    return {t for t in re.findall(r"[a-z][a-z'’-]+", name.lower())
            if len(t) > 2 and t not in TITLES}


def silver_speaker(par):
    found = set()
    for pat in TAG_PATTERNS:
        for m in pat.finditer(par):
            n = m.group(1)
            if n.split()[0].lower() in NOT_NAMES:
                continue
            found.add(n)
    if len(found) != 1:
        return None
    return next(iter(found))


def same_person(a, b, chars):
    """a: model name, b: tag name. Match on shared name tokens, via aliases too."""
    names = [a]
    for c in chars:
        allnames = [c["name"], *c.get("aliases", [])]
        if any(tokens(x) & tokens(a) for x in allnames):
            names += allnames
    tb = tokens(b)
    return any(tokens(n) & tb for n in names)


def summary_grounding(summary, text_lower, cast_lower):
    words = []
    for sent in re.split(r"(?<=[.!?])\s+", summary):
        ws = sent.split()
        for w in ws[1:]:
            w = w.strip(".,;:!?\"“”'’()")
            if w[:1].isupper() and len(w) > 2:
                words.append(w)
    if not words:
        return None
    hit = sum(1 for w in words if w.lower() in text_lower or w.lower() in cast_lower)
    return hit / len(words)


def main(chapters_path, out_dir):
    chapters = {(r["book"], r["chapter"]): r
                for r in map(json.loads, open(chapters_path, encoding="utf-8"))}
    summary = {s["model"]: s for s in
               json.load(open(os.path.join(out_dir, "summary.json")))} \
        if os.path.exists(os.path.join(out_dir, "summary.json")) else {}
    runs = {}
    for p in sorted(glob.glob(os.path.join(out_dir, "*.jsonl"))):
        key = os.path.basename(p)[:-6]
        runs[key] = {(r["book"], r["chapter"]): r for r in map(json.loads, open(p, encoding="utf-8"))}

    rows = []
    for key, res in runs.items():
        sp_silver = sp_attr = sp_ok = 0
        names_total = names_hit = 0
        grounding, words = [], []
        cast_lower = {}
        failed = 0
        for (book, ch), r in sorted(res.items()):
            c = chapters[(book, ch)]
            text = "\n".join(c["paragraphs"])
            tl = text.lower()
            if not r.get("ok"):
                failed += 1
                continue
            chars = r["characters"]
            for x in chars:
                names_total += 1
                names_hit += bool(tokens(x["name"]) & tokens(text)) or x["name"].lower() in tl
            cl = cast_lower.setdefault(book, set())
            g = summary_grounding(r["summary"], tl, " ".join(cl))
            if g is not None:
                grounding.append(g)
            words.append(len(r["summary"].split()))
            for x in chars:
                cl.update(tokens(x["name"]))
            for i, par in enumerate(c["paragraphs"]):
                tag = silver_speaker(par)
                if not tag:
                    continue
                sp_silver += 1
                got = r["speakers"].get(str(i))
                if got:
                    sp_attr += 1
                    sp_ok += same_person(got, tag, chars)
        s = summary.get(key, {})
        rows.append({
            "model": key, "chapters": len(res), "failed": failed,
            "invalid_json": s.get("invalid_json", "?"),
            "speaker_precision": sp_ok / sp_attr if sp_attr else None,
            "speaker_coverage": sp_attr / sp_silver if sp_silver else None,
            "silver_n": sp_silver,
            "names_grounded": names_hit / names_total if names_total else None,
            "summary_grounded": sum(grounding) / len(grounding) if grounding else None,
            "summary_words": sum(words) / len(words) if words else None,
            "neurons_per_ch": s.get("workers_ai_neurons_per_chapter", "—"),
            "sec_per_ch": round(s["run_seconds"] / max(1, s["chapters"]), 1)
            if "run_seconds" in s else "?",
        })

    agree = []
    for a, b in itertools.combinations(runs, 2):
        same = n = 0
        for k, ra in runs[a].items():
            rb = runs[b].get(k)
            if not (rb and ra.get("ok") and rb.get("ok")):
                continue
            for i, name in ra["speakers"].items():
                if i in rb["speakers"]:
                    n += 1
                    same += bool(tokens(name) & tokens(rb["speakers"][i]))
        if n:
            agree.append((a, b, same / n, n))

    pct = lambda v: "—" if v is None else f"{v:.0%}"
    out = ["# Insights eval", "", "| model | ch | failed | bad JSON | speaker precision | "
           "speaker coverage | names grounded | summary grounded | summary words | "
           "neurons/ch (Workers AI) | s/ch (Kaggle) |", "|" + "---|" * 11]
    for r in rows:
        out.append(f"| {r['model']} | {r['chapters']} | {r['failed']} | {r['invalid_json']} | "
                   f"{pct(r['speaker_precision'])} | {pct(r['speaker_coverage'])} | "
                   f"{pct(r['names_grounded'])} | {pct(r['summary_grounded'])} | "
                   f"{r['summary_words'] and round(r['summary_words'])} | "
                   f"{r['neurons_per_ch']} | {r['sec_per_ch']} |")
    out.append(f"\nSilver speaker labels: {rows[0]['silver_n'] if rows else 0} paragraphs.\n")
    for key, res in runs.items():
        non = [f"{b} ch{c} {chapters[(b, c)]['chapter_title'][:30]!r}"
               for (b, c), r in sorted(res.items()) if r.get("ok") and r.get("story") is False]
        if non:
            out.append(f"{key} non-story ({len(non)}): " + "; ".join(non) + "\n")
    out += ["## Speaker agreement", "", "| a | b | same speaker | paragraphs |", "|---|---|---|---|"]
    out += [f"| {a} | {b} | {v:.0%} | {n} |" for a, b, v, n in agree]
    for k, s in summary.items():
        if "error" in s:
            out.append(f"\n**{k} error:** {s['error']}")
    open(os.path.join(out_dir, "report.md"), "w").write("\n".join(out) + "\n")

    side = ["# Summaries side by side", ""]
    for key in sorted(chapters):
        if not any(key in r for r in runs.values()):
            continue
        side.append(f"## {key[0]} ch{key[1]} — {chapters[key]['chapter_title']}")
        for m, res in runs.items():
            r = res.get(key)
            if r:
                side.append(f"- **{m}**: {r.get('summary') or r.get('error')}  "
                            f"_moods: {', '.join(r.get('mood_tags') or [])}_")
        side.append("")
    open(os.path.join(out_dir, "summaries.md"), "w").write("\n".join(side))
    print("\n".join(out))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
