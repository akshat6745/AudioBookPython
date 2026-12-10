"""Push the Qwen 4 vs Qwen 3 (llama.cpp) comparison to Kaggle. All private.

    python push_llamacpp.py data  INPUT_DIR     # dataset: chapters.jsonl + insights.py + run_eval.py
    python push_llamacpp.py dry   BUILD_DIR [KEY=VALUE ...]   # CPU, no GPU quota
    python push_llamacpp.py gpu   BUILD_DIR [KEY=VALUE ...]   # 2x T4 (ask first)

The dataset ships the current, unchanged app/services/ai/insights.py and
scripts/ai_eval/kaggle/run_eval.py, so the comparison runs production's
analysis code. Its own dataset and notebook slugs: the existing eval's
dataset and notebooks are never touched. KEY=VALUE pairs become env defaults
(CMP_DRY_QWEN4=1, EVAL_ANALYSIS_MIN=40, EVAL_TOTAL_MIN=170, ...).
Env KAGGLE: path to the kaggle CLI (default "kaggle").
"""
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(HERE, "..", "kaggle"))
from push_kernel import USER, push  # noqa: E402  (existing helper, unchanged)

DATASET = f"{USER}/audiobook-ai-qwen4-compare"
RUNNER = os.path.join(HERE, "run_llamacpp.py")


def kaggle(*args):
    subprocess.run([os.environ.get("KAGGLE", "kaggle"), *args], check=True)


def push_data(src):
    build = os.path.join(src, "_dataset")
    os.makedirs(build, exist_ok=True)
    shutil.copy(os.path.join(src, "chapters.jsonl"), build)
    shutil.copy(os.path.join(ROOT, "app", "services", "ai", "insights.py"), build)
    shutil.copy(os.path.join(ROOT, "scripts", "ai_eval", "kaggle", "run_eval.py"), build)
    json.dump({"title": DATASET.split("/")[1], "id": DATASET,
               "licenses": [{"name": "other"}]},
              open(os.path.join(build, "dataset-metadata.json"), "w"), indent=1)
    r = subprocess.run([os.environ.get("KAGGLE", "kaggle"), "datasets", "status", DATASET],
                       capture_output=True, text=True)
    if r.returncode == 0 and "ready" in r.stdout.lower():
        kaggle("datasets", "version", "-p", build, "-m", "update")
    else:
        kaggle("datasets", "create", "-p", build)


def main():
    kind, path, *rest = sys.argv[1:]
    if kind == "data":
        push_data(path)
        return
    env = dict(kv.split("=", 1) for kv in rest)
    if kind == "dry":
        env["CMP_DRY"] = "1"
        push(path, f"{USER}/audiobook-ai-qwen4-dry", RUNNER, env,
             gpu=False, internet=True, datasets=[DATASET])
    elif kind == "gpu":
        env.setdefault("EVAL_ANALYSIS_MIN", "40")   # per model, from when it serves
        env.setdefault("EVAL_TOTAL_MIN", "170")     # hard cap for the whole session
        push(path, f"{USER}/audiobook-ai-qwen4", RUNNER, env,
             gpu=True, internet=True, datasets=[DATASET])
    else:
        sys.exit(f"unknown kind {kind}")


if __name__ == "__main__":
    main()
