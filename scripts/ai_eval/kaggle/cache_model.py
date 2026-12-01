"""CPU-only Kaggle notebook: download one model's weights, saved as notebook output.

The GPU eval attaches this output and loads the model from local disk, so no
GPU time is spent downloading. Uses no GPU quota. The Hub sometimes answers 429
or 500 mid-download, so it retries with waits (as PersonaVoice's cache does).

Env: CACHE_REPO (HF repo), CACHE_DIR (folder name under /kaggle/working).
"""
import json
import os
import sys
import time

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

from huggingface_hub import snapshot_download  # noqa: E402

repo = os.environ["CACHE_REPO"]
dest = os.path.join("/kaggle/working", os.environ["CACHE_DIR"])

for attempt in range(1, 7):
    try:
        snapshot_download(repo, local_dir=dest, max_workers=4)
        break
    except Exception as e:  # rate limit / server error: wait and resume
        print(f"attempt {attempt} failed: {type(e).__name__}: {e}", flush=True)
        if attempt == 6:
            sys.exit(1)
        time.sleep(30 * attempt)

# Drop the Hub's download bookkeeping so only the model is saved.
for root, dirs, _ in os.walk(dest):
    if ".cache" in dirs:
        import shutil
        shutil.rmtree(os.path.join(root, ".cache"))
files = [os.path.join(r, f) for r, _, fs in os.walk(dest) for f in fs]
info = {"repo": repo, "files": len(files),
        "gb": round(sum(os.path.getsize(f) for f in files) / 1e9, 2)}
json.dump(info, open(os.path.join(dest, "CACHE_INFO.json"), "w"))
print(json.dumps(info), flush=True)
