"""Run the analysis eval (kaggle/run_eval.py, unchanged logic) on Modal.

GPU time is spent only on loading weights and analysing:
  - vLLM is installed when the image is built (CPU, cached by Modal);
  - weights are downloaded once by a CPU function onto a Modal Volume;
  - vLLM's compile cache lives on the same volume, so later runs skip it.

    modal run scripts/ai_eval/modal_eval.py --step download            # CPU, once per model
    modal run scripts/ai_eval/modal_eval.py --step dry --data DIR      # CPU: install, schemas, fake model
    modal run scripts/ai_eval/modal_eval.py --step gpu --data DIR --out OUT_DIR \
        [--books a,b] [--max-chapters 10] [--analysis-min 19] [--total-min 30]

DIR holds chapters.jsonl and insights.py (as for the Kaggle dataset).
OUT_DIR receives <model>.jsonl, summary.json and logs, like a Kaggle run.
"""
import os
import pathlib

import modal

HERE = pathlib.Path(__file__).resolve().parent
MODEL = "qwen3-30b-a3b"
REPO = "Qwen/Qwen3-30B-A3B-GPTQ-Int4"
GPU = os.environ.get("EVAL_GPU", "L40S")

app = modal.App("audiobook-ai-eval")
volume = modal.Volume.from_name("audiobook-models", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("vllm==0.34.0", "huggingface_hub", "httpx")
    .env({"HF_HUB_DISABLE_XET": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1",
          "VLLM_CACHE_ROOT": "/models/vllm-cache"})
    .add_local_file(HERE / "kaggle" / "run_eval.py", "/app/run_eval.py")
)


@app.function(image=image, volumes={"/models": volume}, cpu=4, timeout=3600)
def download(model: str = MODEL, repo: str = REPO) -> dict:
    """CPU only: weights onto the volume (resumes; skips files already there)."""
    import time
    from huggingface_hub import snapshot_download
    t = time.time()
    dst = f"/models/{model}"
    snapshot_download(repo, local_dir=dst, max_workers=8)
    volume.commit()
    gb = sum(p.stat().st_size for p in pathlib.Path(dst).rglob("*") if p.is_file()) / 1e9
    return {"model": model, "gb": round(gb, 2), "seconds": round(time.time() - t)}


def _run(files: dict, env: dict) -> dict:
    """Run run_eval.py with the given inputs; return every output file."""
    import subprocess
    import sys
    data = pathlib.Path("/tmp/in/data")
    data.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (data / name).write_text(text, encoding="utf-8")
    out = pathlib.Path("/tmp/out")
    full = {**os.environ, "EVAL_INPUT_ROOT": "/tmp/in", "EVAL_OUT": str(out),
            "EVAL_PREINSTALLED": "1", "EVAL_STAGED_ROOT": "/models", **env}
    proc = subprocess.run([sys.executable, "/app/run_eval.py"], env=full,
                          capture_output=True, text=True)
    results = {"run_eval.log": proc.stdout[-200_000:] + "\n--- stderr ---\n" + proc.stderr[-50_000:],
               "exit_code": str(proc.returncode)}
    if out.exists():
        for p in out.rglob("*"):
            if p.is_file():
                results[str(p.relative_to(out))] = p.read_text(errors="replace")
    return results


@app.function(image=image, volumes={"/models": volume}, cpu=4, timeout=1800)
def dry(files: dict, env: dict) -> dict:
    return _run(files, {**env, "EVAL_DRY": "1"})


@app.function(image=image, volumes={"/models": volume}, gpu=GPU, timeout=2400)
def gpu(files: dict, env: dict) -> dict:
    try:
        return _run(files, env)
    finally:
        volume.commit()   # keep vLLM's compile cache for the next run


@app.local_entrypoint()
def main(step: str, data: str = "", out: str = "", books: str = "", max_chapters: int = 0,
         analysis_min: float = 0, total_min: float = 0):
    if step == "download":
        print(download.remote())
        return
    files = {n: (pathlib.Path(data) / n).read_text(encoding="utf-8")
             for n in ("chapters.jsonl", "insights.py")}
    env = {"EVAL_MODELS": MODEL, "EVAL_BOOKS": books,
           "EVAL_MAX_CHAPTERS": str(max_chapters),
           "EVAL_ANALYSIS_MIN": str(analysis_min), "EVAL_TOTAL_MIN": str(total_min)}
    results = (dry if step == "dry" else gpu).remote(files, env)
    dst = pathlib.Path(out or f"modal_out_{step}")
    for name, text in results.items():
        p = dst / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    log = results["run_eval.log"]
    print("\n".join(l for l in log.splitlines()
                    if l.startswith(("DRY RUN", "setup", "staged", "STOP", "machine"))
                    or "summary" in l)[-3000:])
    print(f"exit {results['exit_code']}; outputs in {dst.resolve()}")
