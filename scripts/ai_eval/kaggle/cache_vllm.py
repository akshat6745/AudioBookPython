"""CPU-only Kaggle notebook: build every wheel vLLM needs, saved as notebook output.

The GPU eval attaches this output and installs offline (`pip install --no-index`),
so no GPU time is spent downloading. Uses no GPU quota.
"""
import json
import os
import subprocess
import sys

VLLM = "0.34.0"  # the version the GPU runs installed (vLLM log: "v0.34.0")
OUT = "/kaggle/working/wheels"

os.makedirs(OUT, exist_ok=True)
print(sys.version, flush=True)
# `pip wheel` fetches (or builds) the whole dependency closure, including
# packages the image already has, so the offline install never misses one.
subprocess.run([sys.executable, "-m", "pip", "wheel", "--quiet", f"vllm=={VLLM}", "-w", OUT],
               check=True)
files = sorted(os.listdir(OUT))
size = sum(os.path.getsize(os.path.join(OUT, f)) for f in files)
info = {"vllm": VLLM, "python": f"{sys.version_info.major}.{sys.version_info.minor}",
        "wheels": len(files), "gb": round(size / 1e9, 2)}
json.dump(info, open(os.path.join(OUT, "CACHE_INFO.json"), "w"))
print(json.dumps(info), flush=True)
