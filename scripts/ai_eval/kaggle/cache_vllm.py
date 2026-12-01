"""CPU-only Kaggle notebook: vLLM installed into a folder, saved as notebook output.

The GPU eval attaches this output and puts the folder first on PYTHONPATH, so
it installs nothing (unpacking the wheels alone took ~4 min). Uses no GPU quota.
"""
import json
import os
import subprocess
import sys

VLLM = "0.34.0"  # the version the GPU runs installed (vLLM log: "v0.34.0")
OUT = "/kaggle/working/site"

os.makedirs(OUT, exist_ok=True)
print(sys.version, flush=True)
# --target installs the whole dependency closure into OUT, including packages
# the image already has, so nothing resolves to the image's own versions.
subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--target", OUT,
                f"vllm=={VLLM}"], check=True)
size = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(OUT) for f in fs)
info = {"vllm": VLLM, "python": f"{sys.version_info.major}.{sys.version_info.minor}",
        "gb": round(size / 1e9, 2)}
json.dump(info, open(os.path.join(OUT, "CACHE_INFO.json"), "w"))
print(json.dumps(info), flush=True)
