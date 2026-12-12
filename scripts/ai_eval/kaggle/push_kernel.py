"""Push one of the eval's Kaggle notebooks (all private).

    python push_kernel.py BUILD_DIR cache-vllm
    python push_kernel.py BUILD_DIR cache-model qwen3-30b-a3b
    python push_kernel.py BUILD_DIR dry   [KEY=VALUE ...]   # CPU
    python push_kernel.py BUILD_DIR gpu   [KEY=VALUE ...]   # GPU
    python push_kernel.py BUILD_DIR chat-dry|chat-gpu EVAL_MODELS=a,b  # chat comparison
    python push_kernel.py BUILD_DIR prune-dry|prune-gpu [KEY=VALUE ...]  # expert pruning
    python push_kernel.py BUILD_DIR speed-dry|speed-gpu [KEY=VALUE ...]  # layouts + whole shelf
    python push_kernel.py BUILD_DIR qwen4-dry|qwen4-gpu [KEY=VALUE ...]  # Qwen4 on the sm75 fork

vLLM's wheels come from the CPU cache notebook (no GPU quota). The eval
notebooks have internet only to download model weights from Hugging Face,
overlapped with the offline vLLM install (a notebook-output weights cache was
far slower: remote FUSE mount).
KEY=VALUE pairs become env defaults in the pushed script (EVAL_BOOKS=..., ...).
Env KAGGLE: path to the kaggle CLI (default "kaggle").
"""
import json
import os
import subprocess
import sys

USER = "akshataggarwal9812"
HERE = os.path.dirname(os.path.abspath(__file__))
DATASET = f"{USER}/audiobook-ai-eval-chapters"
CACHE_VLLM = f"{USER}/audiobook-cache-vllm"
PRUNE_DATASET = f"{USER}/audiobook-ai-prune"
SPEED_DATASET = f"{USER}/audiobook-ai-speed"
QWEN4_DATASET = f"{USER}/audiobook-ai-qwen4ar"


def cache_model_id(key):
    return f"{USER}/audiobook-cache-{key}"


def push(build, slug, code, env, gpu, internet, datasets=(), kernels=()):
    os.makedirs(build, exist_ok=True)
    name = slug.split("/")[1]
    lines = ["import os"] + [f"os.environ.setdefault({k!r}, {v!r})" for k, v in env.items()]
    src = open(os.path.join(HERE, code), encoding="utf-8").read()
    open(os.path.join(build, f"{name}.py"), "w").write("\n".join(lines) + "\n" + src)
    meta = {
        "id": slug, "title": name, "code_file": f"{name}.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": gpu,
        "enable_tpu": False, "enable_internet": internet,
        "dataset_sources": list(datasets), "kernel_sources": list(kernels),
        "competition_sources": [], "model_sources": [], "keywords": [],
    }
    if gpu:
        meta["machine_shape"] = "NvidiaTeslaT4"
    json.dump(meta, open(os.path.join(build, "kernel-metadata.json"), "w"), indent=1)
    subprocess.run([os.environ.get("KAGGLE", "kaggle"), "kernels", "push", "-p", build], check=True)


def main():
    build, kind, *rest = sys.argv[1:]
    if kind == "cache-vllm":
        push(build, CACHE_VLLM, "cache_vllm.py", {}, gpu=False, internet=True)
    elif kind == "cache-model":
        key = rest[0]
        sys.path.insert(0, HERE)
        from run_eval import MODELS
        push(build, cache_model_id(key), "cache_model.py",
             {"CACHE_REPO": MODELS[key][0], "CACHE_DIR": key}, gpu=False, internet=True)
    elif kind in ("chat-dry", "chat-gpu"):
        # Chat model comparison: its own notebook, so it never replaces a
        # running analysis notebook's version.
        env = dict(kv.split("=", 1) for kv in rest)
        env["EVAL_MODE"] = "chat"
        if not env.get("EVAL_MODELS"):
            sys.exit("EVAL_MODELS=... is required")
        if kind == "chat-dry":
            env["EVAL_DRY"] = "1"
        slug = f"{USER}/audiobook-ai-chat" + ("-dry" if kind == "chat-dry" else "")
        push(build, slug, "run_eval.py", env, gpu=(kind == "chat-gpu"), internet=True,
             datasets=[DATASET], kernels=[CACHE_VLLM])
    elif kind in ("dry", "gpu"):
        env = dict(kv.split("=", 1) for kv in rest)
        models = [m for m in env.get("EVAL_MODELS", "").split(",") if m]
        if not models:
            sys.exit("EVAL_MODELS=... is required")
        if kind == "dry":
            env["EVAL_DRY"] = "1"
        slug = f"{USER}/audiobook-ai-eval" + ("-dry" if kind == "dry" else "")
        push(build, slug, "run_eval.py", env, gpu=(kind == "gpu"), internet=True,
             datasets=[DATASET], kernels=[CACHE_VLLM])
    elif kind in ("prune-dry", "prune-gpu"):
        # Expert pruning test (prune_eval.py): its own dataset and notebook.
        env = dict(kv.split("=", 1) for kv in rest)
        if kind == "prune-dry":
            env["EVAL_DRY"] = "1"
        slug = f"{USER}/audiobook-ai-prune-" + ("dry" if kind == "prune-dry" else "gpu")
        push(build, slug, "prune_eval.py", env, gpu=(kind == "prune-gpu"), internet=True,
             datasets=[PRUNE_DATASET], kernels=[CACHE_VLLM])
    elif kind in ("speed-dry", "speed-gpu"):
        # Layout benchmark + whole-shelf timing (speed_eval.py).
        env = dict(kv.split("=", 1) for kv in rest)
        if kind == "speed-dry":
            env["EVAL_DRY"] = "1"
        slug = f"{USER}/audiobook-ai-speed-" + ("dry" if kind == "speed-dry" else "gpu")
        push(build, slug, "speed_eval.py", env, gpu=(kind == "speed-gpu"), internet=True,
             datasets=[SPEED_DATASET], kernels=[CACHE_VLLM])
    elif kind in ("qwen4-dry", "qwen4-gpu"):
        # Qwen4-35B-A3B speed-ups (qwen4_eval.py): the fork image and weights
        # are downloaded in the session, so no vLLM wheels cache is attached.
        env = dict(kv.split("=", 1) for kv in rest)
        if kind == "qwen4-dry":
            env["EVAL_DRY"] = "1"
        slug = f"{USER}/audiobook-ai-qwen4-" + ("dry" if kind == "qwen4-dry" else "gpu")
        push(build, slug, "qwen4_eval.py", env, gpu=(kind == "qwen4-gpu"), internet=True,
             datasets=[QWEN4_DATASET])
    else:
        sys.exit(f"unknown kind {kind}")


if __name__ == "__main__":
    main()
