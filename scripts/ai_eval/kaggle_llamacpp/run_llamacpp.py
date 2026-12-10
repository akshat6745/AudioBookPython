"""Kaggle: Qwen 4 vs Qwen 3 chapter analysis, both served by llama.cpp.

Qwen4-35B-A3B has no 4-bit build that vLLM can fit on Kaggle's 2x T4 (the
AWQ is 47 GB), but its 4-bit GGUF fits: ~24 GB of weights on the GPUs and
its 11.5 GB n-gram table ("engram") in system RAM. Qwen3-30B-A3B runs on the
same engine, same chapters and same session, so the speed and quality
comparison is fair.

Nothing here changes the existing pipeline. The analysis loop, prompts,
schemas, Runtime, deadlines and summary come unchanged from run_eval.py and
insights.py (both shipped in the dataset); only the server is swapped, by
replacing run_eval.start_server / MODELS / STAGED / Runtime in memory.

Env:
  CMP_MODELS         comma keys from GGUF (default qwen4-35b-a3b,qwen3-30b-a3b)
  CMP_DRY=1          CPU dry run: CPU llama.cpp build + a tiny real model, the
                     full analysis path on CMP_MAX_CHAPTERS per book (default 1)
  CMP_DRY_QWEN4=1    in the dry run, also download Qwen 4 and prove it loads
                     and answers one schema-constrained request on CPU
  CMP_MAX_CHAPTERS   chapters per book (0 = all)
  CMP_SLOTS          parallel slots to try, best first (default 8,4,2)
  CMP_LLAMA_DIR      use an unpacked llama.cpp folder (local test, Modal image), else download
  CMP_MODELS_DIR     models already on disk as <dir>/<key>/<files> (Modal volume): no download
  CMP_EXTRA_ARGS     extra llama-server flags (e.g. --load-mode none on a network volume)
  EVAL_ANALYSIS_MIN / EVAL_TOTAL_MIN / EVAL_INPUT_ROOT / EVAL_OUT: as run_eval.py
Outputs (EVAL_OUT, default /kaggle/working/out): <key>.jsonl, <key>.log,
summary.json, cmp_report.json.
"""
import asyncio
import glob
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import urllib.request

LLAMA_TAG = "b13104"  # first release checked to load Qwen4 (2026-12-09)
REL = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}"
GPU_TARS = [f"llama-{LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz",
            f"cudart-llama-{LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz"]
CPU_TARS = [f"llama-{LLAMA_TAG}-bin-ubuntu-x64.tar.gz"]

# key -> (HF repo, files to download, file passed to -m, extra server args)
GGUF = {
    "qwen4-35b-a3b": ("unsloth/Qwen4-35B-A3B-GGUF", ["UD-Q4_K_M/*"],
                      "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
                      # n-gram table stays in system RAM (unsloth's README)
                      ["-ot", "per_layer_token_embd=CPU"]),
    "qwen3-30b-a3b": ("unsloth/Qwen3-30B-A3B-GGUF", ["Qwen3-30B-A3B-Q4_K_M.gguf"],
                      "Qwen3-30B-A3B-Q4_K_M.gguf", []),
    # dry run only: tiny real model that exercises the same code path
    "tiny-qwen3-0.6b": ("unsloth/Qwen3-0.6B-GGUF", ["Qwen3-0.6B-Q8_0.gguf"],
                        "Qwen3-0.6B-Q8_0.gguf", []),
}

DRY = os.environ.get("CMP_DRY") == "1"
ON_KAGGLE = os.path.isdir("/kaggle/working")
WORK = "/tmp/cmp" if ON_KAGGLE else os.path.abspath(os.environ.get("CMP_WORK", "cmp_work"))
MODELS_DIR = os.environ.get("CMP_MODELS_DIR")
SLOTS = [int(s) for s in os.environ.get("CMP_SLOTS", "2" if DRY else "8,4,2").split(",") if s]
T_START = time.time()
REPORT = {"llama_tag": LLAMA_TAG, "dry": DRY}


def log(*a):
    print(f"[{time.time() - T_START:6.0f}s]", *a, flush=True)


def load_run_eval():
    """Import the shipped, unchanged run_eval.py (it finds chapters.jsonl itself)."""
    root = os.environ.get("EVAL_INPUT_ROOT", "/kaggle/input")
    hit = None
    for depth in range(1, 5):
        hits = sorted(glob.glob(os.path.join(root, *["*"] * depth, "run_eval.py")))
        if hits:
            hit = hits[0]
            break
    if not hit:
        sys.exit("STOP: run_eval.py not found in the inputs")
    spec = importlib.util.spec_from_file_location("run_eval", hit)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["run_eval"] = mod
    spec.loader.exec_module(mod)
    return mod


# ── llama.cpp binaries ───────────────────────────────────────────────────────

def fetch_llama():
    dest = os.environ.get("CMP_LLAMA_DIR")  # already unpacked (local test, Modal image)
    t = time.time()
    if dest:
        return _find_server(dest)
    dest = os.path.join(WORK, "llama")
    os.makedirs(dest, exist_ok=True)
    for name in (CPU_TARS if DRY else GPU_TARS):
        path = os.path.join(WORK, name)
        for attempt in range(1, 4):
            try:
                urllib.request.urlretrieve(f"{REL}/{name}", path)
                break
            except Exception as e:  # noqa: BLE001
                log(f"download {name} attempt {attempt}: {e}")
                if attempt == 3:
                    raise
                time.sleep(10 * attempt)
        with tarfile.open(path) as tf:
            tf.extractall(dest)
        os.remove(path)
    REPORT["llama_fetch_seconds"] = round(time.time() - t)
    return _find_server(dest)


def _find_server(dest):
    server = next(iter(glob.glob(os.path.join(dest, "**", "llama-server"), recursive=True)), None)
    if not server:
        raise RuntimeError(f"llama-server not found under {dest}")
    libdirs = sorted({os.path.dirname(p) for p in glob.glob(os.path.join(dest, "**", "*.so*"),
                                                             recursive=True)})
    return server, ":".join(libdirs or [os.path.dirname(server)])


# ── Weights ──────────────────────────────────────────────────────────────────

def model_size_gb(key):
    from huggingface_hub import HfApi
    import fnmatch
    repo, pats, _, _ = GGUF[key]
    info = HfApi().model_info(repo, files_metadata=True)
    return sum((s.size or 0) for s in info.siblings
               if any(fnmatch.fnmatch(s.rfilename, p) for p in pats)) / 1e9


def download(key, staged):
    if MODELS_DIR:  # weights put on a volume by a CPU step: nothing to download
        path = os.path.join(MODELS_DIR, key, GGUF[key][2])
        staged[key] = ({"path": path, "seconds": 0, "on_volume": True} if os.path.exists(path)
                       else {"error": f"{path} missing (run the download step)", "seconds": 0})
        log(f"staged {key}: {json.dumps(staged[key])}")
        return
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    from huggingface_hub import snapshot_download
    repo, pats, main, _ = GGUF[key]
    dst = os.path.join(WORK, "models", key)
    t = time.time()
    try:
        for attempt in range(1, 5):
            try:
                snapshot_download(repo, local_dir=dst, allow_patterns=pats, max_workers=8)
                break
            except Exception as e:  # noqa: BLE001  rate limit / server error: resume
                log(f"download {key} attempt {attempt}: {type(e).__name__}: {e}")
                if attempt == 4:
                    raise
                time.sleep(15 * attempt)
        gb = sum(os.path.getsize(p) for p in glob.glob(os.path.join(dst, "**", "*.gguf"),
                                                       recursive=True)) / 1e9
        secs = time.time() - t
        staged[key] = {"path": os.path.join(dst, main), "seconds": round(secs),
                       "gb": round(gb, 2), "gb_per_s": round(gb / max(secs, 0.001), 2)}
    except Exception as e:  # noqa: BLE001
        staged[key] = {"error": f"{type(e).__name__}: {e}"[:300], "seconds": round(time.time() - t)}
    log(f"staged {key}: {json.dumps(staged[key])}")


def free_gb(path):
    os.makedirs(path, exist_ok=True)
    return shutil.disk_usage(path).free / 1e9


# ── Server swap ──────────────────────────────────────────────────────────────

RUNNING = {}  # key -> server process started by the probe, handed to eval_model


def make_start_server(ev, server, libpath, key, gpu):
    extra_args = GGUF[key][3]

    def start_server(path, _extra, log_path):
        if key in RUNNING:  # the probe's server is already loaded and serving
            return RUNNING.pop(key)
        slots = REPORT.setdefault("slots", {}).get(key, SLOTS[0])
        cmd = [server, "-m", path, "--host", "127.0.0.1", "--port", str(ev.PORT),
               "--alias", "m", "--jinja", "-np", str(slots), "-c", str(slots * ev.MAX_LEN),
               "-ngl", "999" if gpu else "0", "-fa", "auto" if gpu else "off",
               *extra_args, *os.environ.get("CMP_EXTRA_ARGS", "").split()]
        log("+", " ".join(cmd))
        env = {**os.environ, "LD_LIBRARY_PATH": f"{libpath}:{os.environ.get('LD_LIBRARY_PATH', '')}"}
        return subprocess.Popen(cmd, stdout=open(log_path, "w"), stderr=subprocess.STDOUT, env=env)
    return start_server


def server_works(ev, key, gpu, server, libpath):
    """Start the server with the most slots that fit and keep it running for
    eval_model (no second load). Out-of-memory fails at load, so a smaller
    slot count is tried at once."""
    start = make_start_server(ev, server, libpath, key, gpu)
    for slots in SLOTS:
        REPORT.setdefault("slots", {})[key] = slots
        log_path = os.path.join(ev.OUT, f"{key}.log")  # eval_model trims this file
        t = time.time()
        proc = start(ev.STAGED[key]["path"], [], log_path)
        ok = ev.wait_ready(proc, timeout=1800)
        if ok:
            RUNNING[key] = proc
        else:
            ev.stop_server(proc)
        tail = open(log_path, errors="replace").read().splitlines()[-30:]
        REPORT.setdefault("probe", {})[f"{key}@{slots}"] = {
            "ok": ok, "seconds": round(time.time() - t), "log_tail": tail[-8:]}
        log(f"probe {key} slots={slots}: {'ok' if ok else 'failed'}")
        if ok:
            return True
    return False


class SlotLimitedRuntime:
    """run_eval.Runtime, with at most `slots` requests in flight, so llama.cpp's
    queue never eats into the 600 s request timeout."""

    def __init__(self, base_cls, slots):
        self.base_cls, self.slots = base_cls, slots

    def __call__(self, http, model):
        rt = self.base_cls(http, model)
        sem = asyncio.Semaphore(self.slots)
        inner = rt.complete

        async def complete(*a, **k):
            async with sem:
                return await inner(*a, **k)
        rt.complete = complete
        return rt


# ── Dry run extras ───────────────────────────────────────────────────────────

def qwen4_cpu_check(ev, server, libpath, staged):
    """Qwen 4 loads in this llama.cpp build and answers one schema request."""
    import httpx
    key = "qwen4-35b-a3b"
    download(key, staged)
    if "error" in staged[key]:
        return {"error": staged[key]["error"]}
    REPORT.setdefault("slots", {})[key] = 1
    start = make_start_server(ev, server, libpath, key, gpu=False)
    log_path = os.path.join(ev.OUT, f"{key}.cpu-check.log")
    t = time.time()
    proc = start(staged[key]["path"], [], log_path)
    out = {"staged": staged[key]}
    try:
        out["loaded"] = ev.wait_ready(proc, timeout=3600)
        out["load_seconds"] = round(time.time() - t)
        if out["loaded"]:
            body = {"model": "m", "max_tokens": 60, "temperature": 0.2,
                    "messages": [{"role": "user", "content":
                                  "Who is the narrator of 'Call me Ishmael'? Answer in JSON."}],
                    "response_format": {"type": "json_schema", "json_schema": {
                        "name": "out", "schema": {"type": "object", "properties": {
                            "name": {"type": "string", "maxLength": 40}},
                            "required": ["name"], "additionalProperties": False}}},
                    "chat_template_kwargs": {"enable_thinking": False}}
            t = time.time()
            r = httpx.post(f"http://127.0.0.1:{ev.PORT}/v1/chat/completions", json=body, timeout=3000)
            out["answer"] = r.json()["choices"][0]["message"]["content"][:200]
            out["answer_seconds"] = round(time.time() - t)
            json.loads(out["answer"])
            out["ok"] = True
    except Exception as e:  # noqa: BLE001
        out["error"] = f"{type(e).__name__}: {e}"[:300]
    finally:
        ev.stop_server(proc)
        out["log_tail"] = open(log_path, errors="replace").read().splitlines()[-12:]
        shutil.rmtree(os.path.join(WORK, "models", key), ignore_errors=True)
    return out


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    ev = load_run_eval()
    os.makedirs(ev.OUT, exist_ok=True)
    keys = (["tiny-qwen3-0.6b"] if DRY else
            [k for k in os.environ.get("CMP_MODELS", "qwen4-35b-a3b,qwen3-30b-a3b").split(",") if k])
    gpu = not DRY
    REPORT["machine"] = ev.machine_report()
    if gpu:
        r = subprocess.run("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv",
                           shell=True, capture_output=True, text=True)
        REPORT["gpus"] = r.stdout.strip().splitlines()[1:]
        log("gpus", REPORT["gpus"])

    staged = ev.STAGED  # run_eval.eval_model reads STAGED[key]["path"]
    sizes = {k: (0.0 if MODELS_DIR else model_size_gb(k)) for k in keys}
    REPORT["model_gb"] = {k: round(v, 1) for k, v in sizes.items()}
    room = free_gb(WORK) - 5
    together = sum(sizes.values()) <= room
    REPORT["download_all_at_start"] = together
    log(f"sizes {REPORT['model_gb']}, free {room + 5:.0f} GB, all at start: {together}")
    if sizes[keys[0]] > room:
        print("STOP: not enough disk for " + keys[0], flush=True)
        sys.exit(1)

    # Weights download while llama.cpp is fetched (network vs disk).
    threads = {k: threading.Thread(target=download, args=(k, staged))
               for k in (keys if together else keys[:1])}
    for th in threads.values():
        th.start()
    server, libpath = fetch_llama()
    log(f"llama.cpp {server}")

    cap = int(os.environ.get("CMP_MAX_CHAPTERS", "1" if DRY else "0"))
    ins = ev.load_insights()
    rows = [json.loads(l) for l in open(os.path.join(ev.IN_DIR, "chapters.jsonl"), encoding="utf-8")]
    books = {}
    for r in rows:
        books.setdefault(r["book"], []).append(r)
    for b in books:
        books[b].sort(key=lambda r: r["chapter"])
        if cap:
            books[b] = books[b][:cap]
    REPORT["chapters"] = {b: len(v) for b, v in books.items()}

    base_runtime = ev.Runtime
    results = []
    for i, key in enumerate(keys):
        if key not in threads:          # not enough disk for both: free the last one
            prev = keys[i - 1]
            shutil.rmtree(os.path.join(WORK, "models", prev), ignore_errors=True)
            threads[key] = threading.Thread(target=download, args=(key, staged))
            threads[key].start()
        threads[key].join()
        if "error" in staged.get(key, {"error": "missing"}):
            results.append({"model": key, "error": staged[key]["error"]})
            continue
        log(f"setup for {key} done at {time.time() - T_START:.0f}s")
        if not server_works(ev, key, gpu, server, libpath):
            results.append({"model": key, "error": "server failed at every slot count",
                            "staged": staged[key]})
            json.dump(results, open(f"{ev.OUT}/summary.json", "w"), indent=1)
            continue
        slots = REPORT["slots"][key]
        ev.MODELS[key] = (GGUF[key][0], [], None)
        ev.start_server = make_start_server(ev, server, libpath, key, gpu)
        ev.Runtime = SlotLimitedRuntime(base_runtime, slots)
        ev.STOP_AT = None
        log(f"== {key} ({slots} slots)")
        # deep-copy chapter rows: run_book adds italic labels to paragraphs in place
        fresh = {b: [dict(r, paragraphs=list(r["paragraphs"])) for r in v] for b, v in books.items()}
        res = asyncio.run(ev.eval_model(ins, key, fresh))
        res["slots"] = slots
        results.append(res)
        log(json.dumps(res))
        json.dump(results, open(f"{ev.OUT}/summary.json", "w"), indent=1)

    if DRY and os.environ.get("CMP_DRY_QWEN4") == "1":
        REPORT["qwen4_cpu_check"] = qwen4_cpu_check(ev, server, libpath, staged)
        log("qwen4 cpu check", json.dumps({k: v for k, v in REPORT["qwen4_cpu_check"].items()
                                           if k != "log_tail"}))
    REPORT["results"] = results
    REPORT["total_seconds"] = round(time.time() - T_START)
    json.dump(REPORT, open(f"{ev.OUT}/cmp_report.json", "w"), indent=1)
    ok = all("error" not in r and r.get("chapters") for r in results)
    if DRY:
        q4 = REPORT.get("qwen4_cpu_check")
        ok = ok and (q4 is None or q4.get("ok"))
    print(("DRY RUN " if DRY else "RUN ") + ("OK" if ok else "FAILED"), flush=True)


if __name__ == "__main__":
    main()
