"""Side-by-side report of several chat models answering the same Ask prompts.

    python scripts/ai_eval/ask_compare.py PROMPTS_DIR KAGGLE_OUT_DIR LABEL

PROMPTS_DIR has chat_prompts.jsonl and glossary.jsonl (ask_export_prompts.py);
KAGGLE_OUT_DIR has <model>.chat.jsonl (run_eval.py EVAL_MODE=chat).
Writes downloads/ai_eval/ask_compare_<LABEL>.md. The keyword check is a first
pass only: read the answers.
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from ask_eval import CASES, OUT_DIR, check  # noqa: E402


def main(prompts_dir: str, kaggle_out: str, label: str) -> None:
    cases = {c["id"]: c for c in json.load(open(CASES))["cases"]}
    gloss = {json.loads(l)["id"]: json.loads(l)["answer"]
             for l in open(os.path.join(prompts_dir, "glossary.jsonl"))}
    models = {}
    for f in sorted(glob.glob(os.path.join(kaggle_out, "*.chat.jsonl"))):
        key = os.path.basename(f)[:-len(".chat.jsonl")]
        models[key] = {json.loads(l)["id"]: json.loads(l) for l in open(f)}
    keys = list(models)
    lines = [f"# Ask chat models compared: {label}", "",
             "Same prompts for every model. Keyword check is a first pass; grade by reading.", "",
             "| model | keyword pass | median seconds | cut off (length) |", "|---|---|---|---|"]
    per_case = {}
    for k in keys:
        passed, secs, cut = 0, [], 0
        for cid, c in cases.items():
            if cid in gloss:
                continue
            o = models[k].get(cid, {})
            ans = o.get("answer") or f"ERROR {o.get('error', 'missing')}"
            ok = "answer" in o and not check(c, ans)
            passed += ok
            secs.append(o.get("seconds", 0))
            cut += o.get("finish") == "length"
            per_case.setdefault(cid, []).append((k, ok, ans))
        secs.sort()
        n = len([c for c in cases if c not in gloss])
        lines.append(f"| {k} | {passed}/{n} | {secs[len(secs)//2] if secs else '-'} | {cut} |")
    lines.append("")
    for cid, c in cases.items():
        lines.append(f"## {cid} ({c['kind']}): {c['question']}")
        if cid in gloss:
            lines.append(f"- glossary (all models): {gloss[cid]}")
        for k, ok, ans in per_case.get(cid, []):
            lines.append(f"- **{k}** [{'ok' if ok else 'check'}]: {ans}")
        lines.append("")
    out = os.path.join(OUT_DIR, f"ask_compare_{label}.md")
    open(out, "w").write("\n".join(lines))
    print("\n".join(lines[4:4 + len(keys) + 2]))
    print(f"Report: {os.path.abspath(out)}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
