"""Qwen 4 vs Qwen 3 (llama.cpp) on Modal, under a hard cost cap.

    modal run modal_llamacpp.py --step download          # CPU: GGUF weights onto the volume
    modal run modal_llamacpp.py --step check             # CPU: llama.cpp libraries + files present
    modal run modal_llamacpp.py --step gpu --data DIR --out OUT_DIR

DIR holds chapters.jsonl (make_chapters.py). The run uses the unchanged
app/services/ai/insights.py and scripts/ai_eval/kaggle/run_eval.py through
run_llamacpp.py; nothing existing is modified. Weights go under /models/gguf on
the existing "audiobook-models" volume (the vLLM weights there are untouched).

Cost cap (Modal list prices, 2026-12): the GPU function is killed by Modal at
GPU_TIMEOUT_MIN, and the run itself stops new work at EVAL_TOTAL_MIN, so the
worst case is about $1.95/h L40S + 4 CPU + 40 GiB RAM for 64 min = ~$2.6;
the CPU steps add a few cents.
"""
import os
import pathlib

import modal

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent.parent
TAG = "b13104"
REL = f"https://github.com/ggml-org/llama.cpp/releases/download/{TAG}"
GPU = "L40S"            # 48 GB: Qwen 4's ~24 GB of 4-bit weights + KV cache
GPU_TIMEOUT_MIN = 60    # hard: Modal kills the container here
TOTAL_MIN = 54          # run_llamacpp/run_eval: no new chapters after this (minus drain)
ANALYSIS_MIN = 20       # per model, from when it serves

# read weights sequentially from the network volume (no mmap)
EXTRA_ARGS = ["--load-mode", "none"]
# every llama-server flag run_llamacpp passes; check() proves each exists in this build
FLAGS = ["-m", "--host", "--port", "--alias", "--jinja", "-np", "-c", "-ngl", "-fa", "-ot",
         EXTRA_ARGS[0]]

GGUF = {  # same keys/files as run_llamacpp.GGUF
    "qwen4-35b-a3b": ("unsloth/Qwen4-35B-A3B-GGUF", ["UD-Q4_K_M/*"]),
    "qwen3-30b-a3b": ("unsloth/Qwen3-30B-A3B-GGUF", ["Qwen3-30B-A3B-Q4_K_M.gguf"]),
}

app = modal.App("audiobook-ai-qwen4")
volume = modal.Volume.from_name("audiobook-models", create_if_missing=True)
image = (
    # llama.cpp's Linux release is built on Ubuntu; match its glibc.
    modal.Image.from_registry("ubuntu:24.04", add_python="3.12")
    .apt_install("curl", "ca-certificates", "libgomp1")
    .run_commands(
        "mkdir -p /opt/llama",
        f"curl -fsSL {REL}/llama-{TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz | tar xz -C /opt/llama",
        f"curl -fsSL {REL}/cudart-llama-{TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz | tar xz -C /opt/llama",
    )
    .uv_pip_install("huggingface_hub", "httpx")
    .env({"HF_HUB_DISABLE_XET": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1",
          "CMP_LLAMA_DIR": "/opt/llama", "CMP_MODELS_DIR": "/models/gguf"})
    .add_local_file(HERE / "run_llamacpp.py", "/app/run_llamacpp.py")
    .add_local_file(ROOT / "scripts" / "ai_eval" / "kaggle" / "run_eval.py", "/app/run_eval.py")
    .add_local_file(ROOT / "app" / "services" / "ai" / "insights.py", "/app/insights.py")
)


@app.function(image=image, volumes={"/models": volume}, cpu=2, timeout=3600)
def download() -> dict:
    """CPU only: GGUF weights onto the volume (resumes; skips files already there)."""
    import time
    from huggingface_hub import snapshot_download
    out = {}
    for key, (repo, pats) in GGUF.items():
        t = time.time()
        dst = f"/models/gguf/{key}"
        snapshot_download(repo, local_dir=dst, allow_patterns=pats, max_workers=8)
        volume.commit()
        gb = sum(p.stat().st_size for p in pathlib.Path(dst).rglob("*.gguf")) / 1e9
        out[key] = {"gb": round(gb, 2), "seconds": round(time.time() - t)}
    return out


@app.function(image=image, volumes={"/models": volume}, cpu=1, timeout=600)
def check() -> dict:
    """CPU only: llama-server's libraries resolve (libcuda comes with the GPU)."""
    import glob
    import re
    import subprocess
    server = glob.glob("/opt/llama/**/llama-server", recursive=True)
    libdirs = sorted({os.path.dirname(p) for p in glob.glob("/opt/llama/**/*.so*", recursive=True)})
    env = {**os.environ, "LD_LIBRARY_PATH": ":".join(libdirs)}
    ldd = subprocess.run(["ldd", server[0]], capture_output=True, text=True, env=env).stdout if server else ""
    missing = sorted({l.split()[0] for l in ldd.splitlines() if "not found" in l})
    files = {k: sorted(str(p.relative_to("/models/gguf")) for p in pathlib.Path(f"/models/gguf/{k}").rglob("*.gguf"))
             for k in GGUF}
    helptext = subprocess.run([server[0], "--help"], capture_output=True, text=True,
                              env=env).stdout if server else ""
    unknown = [f for f in FLAGS if not re.search(rf"(^|[\s,]){re.escape(f)}([\s,]|$)", helptext, re.M)]
    ok = (bool(server) and set(missing) <= {"libcuda.so.1"} and all(files.values())
          and not unknown and len(helptext) > 1000)
    return {"ok": ok, "server": server[:1], "missing_libs": missing, "unknown_flags": unknown,
            "help_chars": len(helptext), "files": files}


@app.function(image=image, volumes={"/models": volume}, gpu=GPU, cpu=4, memory=40 * 1024,
              timeout=GPU_TIMEOUT_MIN * 60)
def gpu(chapters: str, env: dict) -> dict:
    import shutil
    import subprocess
    import sys
    data = pathlib.Path("/tmp/in/data")
    data.mkdir(parents=True, exist_ok=True)
    (data / "chapters.jsonl").write_text(chapters, encoding="utf-8")
    shutil.copy("/app/run_eval.py", data)
    shutil.copy("/app/insights.py", data)
    out = pathlib.Path("/tmp/out")
    full = {**os.environ, "EVAL_INPUT_ROOT": "/tmp/in", "EVAL_OUT": str(out), **env}
    proc = subprocess.run([sys.executable, "/app/run_llamacpp.py"], env=full,
                          capture_output=True, text=True)
    results = {"run.log": proc.stdout[-300_000:] + "\n--- stderr ---\n" + proc.stderr[-50_000:],
               "exit_code": str(proc.returncode)}
    if out.exists():
        for p in out.rglob("*"):
            if p.is_file():
                results[str(p.relative_to(out))] = p.read_text(errors="replace")
    return results


@app.local_entrypoint()
def main(step: str, data: str = "", out: str = ""):
    if step == "download":
        print(download.remote())
        return
    if step == "check":
        print(check.remote())
        return
    chapters = (pathlib.Path(data) / "chapters.jsonl").read_text(encoding="utf-8")
    env = {"CMP_MODELS": ",".join(GGUF), "CMP_EXTRA_ARGS": " ".join(EXTRA_ARGS),
           "EVAL_ANALYSIS_MIN": str(ANALYSIS_MIN), "EVAL_TOTAL_MIN": str(TOTAL_MIN)}
    results = gpu.remote(chapters, env)
    dst = pathlib.Path(out or "modal_qwen4_out")
    for name, text in results.items():
        p = dst / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    log = results["run.log"]
    print("\n".join(l for l in log.splitlines()
                    if l.startswith(("RUN", "STOP")) or "probe" in l or '"model"' in l)[-4000:])
    print(f"exit {results['exit_code']}; outputs in {dst.resolve()}")
