"""Kaggle 2xT4: does Qwen3-30B-A3B keep its quality with experts pruned so it
fits one T4 (free Colab)?

Phase 1, full model on both GPUs (tensor parallel, CUDA graphs), vLLM's own
routed-expert capture on (--enable-return-routed-experts):
  - calibration: every chapter of 8 books that are NOT in the test set,
    analysed as production does (cast carried chapter to chapter), at vLLM
    priority 0, so it finishes first; every response's routing is counted
    (tokens per expert per layer);
  - test: the 61 test chapters (first chapters of 8 other books), each with
    the cast run15 had (built from run15's own outputs), so all run at once
    and every model version gets identical inputs; priority 1 fills the GPUs
    while calibration runs.
  As soon as calibration is done the CPU builds the pruned checkpoints
  (prune_experts.py, reversible: expert_map.json) while the GPUs finish the
  test chapters.
Phase 2, one pruned model per GPU (TP=1), both at once, on the test chapters;
a GPU that finishes first repeats the test set until the other is done, so
neither idles. A model that does not fit its T4 falls back to the spare size.

Quality is scored locally against run15 (same model, same inputs) and this
run's full-model pass (run-to-run noise). nvidia-smi is logged every 2 s.

Inputs (dataset): chapters.jsonl (test chapters + "cast"), calib.jsonl,
insights.py, run_eval.py, prune_experts.py. Outputs (/kaggle/working/out):
full.jsonl, calib.jsonl, pruned-K.jsonl (+ .rep2), counts_*.npy,
expert_map-K.json, gpu.csv, summary.json, *.log (server log head and tail).

Env: PRUNE_KEEP=80,64 (GPU0, GPU1 sizes), PRUNE_SPARE=72, EVAL_TOTAL_MIN
(hard cap from start), PRUNE_PHASE1_MIN / PRUNE_PHASE2_MIN (caps from each
phase's first request), EVAL_DRY=1 (CPU: install, download, prune the real
weights with stand-in counts, data path with a fake model).
"""
import asyncio
import base64
import glob
import io
import json
import os
import subprocess
import sys
import threading
import time

INPUT = os.environ.get("EVAL_INPUT_ROOT", "/kaggle/input")


def _find(rel):
    for depth in range(1, 5):
        hits = sorted(glob.glob(os.path.join(INPUT, *["*"] * depth, rel)))
        if hits:
            return hits[0]
    return None


DS = os.path.dirname(os.path.abspath(_find("prune_experts.py") or "prune_experts.py"))
sys.path.insert(0, DS)
import run_eval as R  # noqa: E402

KEY = "qwen3-30b-a3b"
KEEP = [int(k) for k in os.environ.get("PRUNE_KEEP", "80,64").split(",")]
SPARE = int(os.environ.get("PRUNE_SPARE", "72"))
PHASE1 = float(os.environ.get("PRUNE_PHASE1_MIN", "35")) * 60
PHASE2 = float(os.environ.get("PRUNE_PHASE2_MIN", "40")) * 60
OUT = R.OUT
ROUTES = "/tmp/routes"
PRUNED = os.path.join(R.LOCAL_MODELS, "pruned-{k}")
SUMMARY = {"keep": KEEP, "spare": SPARE, "phases": {}}
LOCK = threading.RLock()   # the pruner thread marks phases too


def save_summary():
    with LOCK:
        text = json.dumps(SUMMARY, indent=1)
    open(f"{OUT}/summary.json", "w").write(text)


def mark(name, **kw):
    with LOCK:
        SUMMARY["phases"].setdefault(name, {}).update(t=round(time.time() - R.T0, 1), **kw)
    save_summary()
    print(f"[{time.time() - R.T0:7.0f}s] {name} {json.dumps(kw)}", flush=True)


# ── Routing counts ──────────────────────────────────────────────────────────

class Counter:
    """Tokens routed to each expert of each layer, from vLLM's routed_experts
    (a base64 .npy per choice: [tokens, layers, top_k] expert ids)."""

    def __init__(self, layers, experts, keep_dir=None):
        import numpy as np
        self.np, self.experts = np, experts
        self.c = np.zeros((layers, experts), np.int64)
        self.tokens = self.responses = self.missing = 0
        self.keep_dir = keep_dir
        if keep_dir:
            import shutil
            shutil.rmtree(keep_dir, ignore_errors=True)
            os.makedirs(keep_dir)

    def add(self, data):
        np = self.np
        s = (data.get("choices") or [{}])[0].get("routed_experts")
        if not s:
            self.missing += 1
            return
        a = np.load(io.BytesIO(base64.b64decode(s)), allow_pickle=False)
        offs = (np.arange(a.shape[1], dtype=np.int64) * self.experts)[None, :, None]
        self.c += np.bincount((a.astype(np.int64) + offs).ravel(),
                              minlength=self.c.size).reshape(self.c.shape)
        self.tokens += a.shape[0]
        self.responses += 1
        if self.keep_dir:   # test routing, for exact-token coverage later
            np.save(os.path.join(self.keep_dir, f"{self.responses:05d}.npy"), a)

    def report(self):
        return {"responses": self.responses, "tokens": self.tokens, "missing": self.missing}


def exact_coverage(route_dir, keep):
    """Share of (token, layer) routings whose top-k experts were all kept."""
    import numpy as np
    kept = np.zeros((len(keep), 256), bool)   # ids are uint8
    for l, ids in enumerate(keep):
        kept[l, ids] = True
    hit = total = 0
    for f in sorted(glob.glob(os.path.join(route_dir, "*.npy"))):
        a = np.load(f).astype(np.int64)            # [T, L, k]
        ok = kept[np.arange(a.shape[1])[None, :, None], a].all(axis=2)
        hit += int(ok.sum())
        total += ok.size
    return round(hit / total, 5) if total else None   # None: plugin mode, no per-token data


# ── Plugin fallback (if vLLM's capture is refused): count in the router ─────

PLUGIN = r'''
import os, threading, time

def register():
    out = os.environ.get("EXPERT_COUNT_OUT")
    if not out:
        return
    import torch
    from vllm.model_executor.layers.fused_moe.router.base_router import BaseRouter
    if getattr(BaseRouter, "_ec_patched", False):
        return
    BaseRouter._ec_patched = True
    orig = BaseRouter._select_experts
    st = {"ids": {}, "c": None}

    def dump():
        import numpy as np
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        while True:
            time.sleep(5)
            if st["c"] is not None and rank == 0:
                n = len(st["ids"])
                np.save(out + ".tmp.npy", st["c"][:n].cpu().numpy())
                os.replace(out + ".tmp.npy", out)

    def wrapped(self, *a, **kw):
        w, ids = orig(self, *a, **kw)
        if torch.cuda.is_current_stream_capturing():
            return w, ids
        lid = st["ids"].setdefault(id(self), len(st["ids"]))
        if st["c"] is None:
            st["c"] = torch.zeros((256, 128), dtype=torch.int64, device=ids.device)
            threading.Thread(target=dump, daemon=True).start()
        st["c"][lid] += torch.bincount(ids.reshape(-1).long(), minlength=128)[:128]
        return w, ids

    BaseRouter._select_experts = wrapped
'''


def write_plugin(root="/tmp/ecplug"):
    os.makedirs(os.path.join(root, "expert_count_plugin-0.1.dist-info"), exist_ok=True)
    open(os.path.join(root, "expert_count_plugin.py"), "w").write(PLUGIN)
    di = os.path.join(root, "expert_count_plugin-0.1.dist-info")
    open(os.path.join(di, "METADATA"), "w").write(
        "Metadata-Version: 2.1\nName: expert-count-plugin\nVersion: 0.1\n")
    open(os.path.join(di, "entry_points.txt"), "w").write(
        "[vllm.general_plugins]\nexpert_count = expert_count_plugin:register\n")
    return root


# ── Servers, GPU log ────────────────────────────────────────────────────────

def gpu_logger():
    f = open(f"{OUT}/gpu.csv", "w")
    return subprocess.Popen(
        ["nvidia-smi", "--query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw",
         "--format=csv,noheader,nounits", "-l", "2"], stdout=f, stderr=subprocess.DEVNULL)


def keep_log(path):
    """Head (load, memory, KV cache) and tail (throughput) of a server log."""
    lines = open(path, errors="replace").read().splitlines()
    if len(lines) > 400:
        lines = lines[:250] + ["... cut ..."] + lines[-150:]
    open(path, "w").write("\n".join(lines))
    keys = ("Model loading took", "Available KV cache memory", "GPU KV cache size",
            "Maximum concurrency", "Graph capturing finished", "OutOfMemory", "Error", "error:")
    return [l[-220:] for l in lines if any(k in l for k in keys)][:12]


async def serve(path, log, port=None, gpus=None, mem="0.90", extra=(), env_extra=None, **kw):
    proc = R.start_server(path, list(extra), log, port=port, gpus=gpus, mem=mem,
                          env_extra=env_extra, **kw)
    t = time.time()
    timeout = min(1500, (R.T0 + R.TOTAL - 300 - t) if R.TOTAL else 1500)
    ok = await asyncio.to_thread(R.wait_ready, proc, timeout, port)
    return proc, ok, round(time.time() - t, 1)


async def stop(proc, log):
    await asyncio.to_thread(R.stop_server, proc)
    return keep_log(log)


# ── One chapter with a fixed cast (the test set) ────────────────────────────

async def run_fixed(ins, rt, c, sink, tag):
    t = time.time()
    rec = {"book": c["book"], "chapter": c["chapter"], "chapter_title": c["chapter_title"],
           "prompt_version": ins.PROMPT_VERSION, "run": tag}
    paragraphs = ins.with_italic_marks(list(c["paragraphs"]), c.get("italic"))
    cast = c["cast"]
    try:
        story = await ins.analyse_story(rt, paragraphs, cast, casting=True)
    except Exception as e:  # noqa: BLE001  (failures are part of the score)
        rec.update(ok=False, error=f"{type(e).__name__}: {e}"[:300], seconds=round(time.time() - t, 1))
        sink.write(json.dumps(rec, ensure_ascii=False) + "\n")
        sink.flush()
        return
    rec.update(ok=True, **story)
    rec["speakers"] = {}
    if story.get("story", True):
        delivery = {}
        try:
            speakers, failed = await ins.analyse_speakers(rt, paragraphs, cast, story["characters"],
                                                          delivery=delivery)
            rec.update(speakers={str(k): v for k, v in sorted(speakers.items())},
                       speaker_parts_failed=failed,
                       delivery={str(k): v for k, v in sorted(delivery.items())})
        except Exception as e:  # noqa: BLE001
            rec["speaker_error"] = f"{type(e).__name__}: {e}"[:300]
    rec["seconds"] = round(time.time() - t, 1)
    sink.write(json.dumps(rec, ensure_ascii=False) + "\n")
    sink.flush()


async def run_pass(ins, rt, test, path, tag):
    with open(path, "a", encoding="utf-8") as sink:
        await asyncio.gather(*(run_fixed(ins, rt, c, sink, tag) for c in test))


def runtime_totals(rt):
    return {"calls": rt.calls, "invalid_json": rt.invalid, "prompt_tokens": rt.prompt_tokens,
            "completion_tokens": rt.completion_tokens, "timeouts": getattr(rt, "timeouts", 0)}


# ── Pruning on the CPU while the GPUs work ──────────────────────────────────

class Pruner(threading.Thread):
    def __init__(self, src, counts_path, sizes):
        super().__init__(daemon=True)
        self.src, self.counts_path, self.sizes = src, counts_path, sizes
        self.done = {k: threading.Event() for k in sizes}
        self.result = {}

    def run(self):
        for k in self.sizes:
            t = time.time()
            dst = PRUNED.format(k=k)
            r = subprocess.run(["nice", "-n", "10", sys.executable, os.path.join(DS, "prune_experts.py"),
                                "prune", self.src, dst, str(k), self.counts_path],
                               capture_output=True, text=True)
            if r.returncode:
                self.result[k] = {"error": (r.stderr or r.stdout)[-400:]}
            else:
                self.result[k] = {**json.loads(r.stdout.strip().splitlines()[-1]),
                                  "seconds": round(time.time() - t), "path": dst}
                import shutil
                shutil.copy(os.path.join(dst, "expert_map.json"), f"{OUT}/expert_map-{k}.json")
            mark(f"pruned-{k}", **{a: b for a, b in self.result[k].items() if a != "path"})
            self.done[k].set()


# ── Phases ──────────────────────────────────────────────────────────────────

async def probe_routing(port=R.PORT):
    import httpx
    body = {"model": "m", "max_tokens": 4, "messages": [{"role": "user", "content": "Hi"}],
            "chat_template_kwargs": {"enable_thinking": False}}
    try:
        async with httpx.AsyncClient(timeout=120) as http:
            r = await http.post(f"http://127.0.0.1:{port}/v1/chat/completions", json=body)
            return bool(r.json()["choices"][0].get("routed_experts"))
    except Exception as e:  # noqa: BLE001
        print(f"probe failed: {e}", flush=True)
        return False


async def phase1(ins, calib_books, test, cfg, model_path):
    import httpx
    import numpy as np
    L, E = cfg["num_hidden_layers"], cfg["num_experts"]
    log = f"{OUT}/full.log"
    mark("phase1_load")
    proc, ok, secs = await serve(model_path, log, extra=["--enable-return-routed-experts",
                                                         "--scheduling-policy", "priority"])
    mode = "builtin"
    if ok and not await probe_routing():
        ok = False
    if not ok:
        SUMMARY["builtin_capture_log"] = await stop(proc, log)
        mode, log = "plugin", f"{OUT}/full-plugin.log"
        counts_file = "/tmp/expert_counts.npy"
        plug = write_plugin()
        proc, ok, secs = await serve(model_path, log, extra=["--enforce-eager"], env_extra={
            "PYTHONPATH": plug + os.pathsep + os.environ.get("PYTHONPATH", ""),
            "EXPERT_COUNT_OUT": counts_file})
        if not ok:
            mark("phase1_failed", log=await stop(proc, log))
            return None
    mark("phase1_ready", mode=mode, load_seconds=secs)
    R.STOP_AT = time.time() + PHASE1
    cal = Counter(L, E)
    tst = Counter(L, E, keep_dir=ROUTES)
    pruner = None
    limits = httpx.Limits(max_connections=128, max_keepalive_connections=128)
    async with httpx.AsyncClient(timeout=900, limits=limits) as http:
        prio = mode == "builtin"
        rt_cal = R.Runtime(http, "m", extra={"priority": 0} if prio else {},
                           on_response=cal.add if prio else None)
        rt_test = R.Runtime(http, "m", extra={"priority": 1} if prio else {},
                            on_response=tst.add if prio else None)
        skipped = {}

        def plugin_counts():
            return np.load(counts_file)[:L, :E].astype(np.int64)

        async def calibrate():
            with open(f"{OUT}/calib.jsonl", "w", encoding="utf-8") as sink:
                await asyncio.gather(*(R.run_book(ins, rt_cal, ch, sink, skipped)
                                       for ch in calib_books.values()))

        async def calibrated():
            nonlocal pruner
            if mode == "plugin":
                await asyncio.sleep(8)        # last dump of the counters
                cal.c = plugin_counts() - base
            np.save(f"{OUT}/counts_calib.npy", cal.c)
            mark("calibration_done", skipped=skipped, **cal.report(), **runtime_totals(rt_cal))
            pruner = Pruner(model_path, f"{OUT}/counts_calib.npy", [*KEEP, SPARE])
            pruner.start()

        limit = R.STOP_AT - time.time() + 120
        try:
            if mode == "builtin":
                test_task = asyncio.create_task(run_pass(ins, rt_test, test, f"{OUT}/full.jsonl", "full"))
                await asyncio.wait_for(calibrate(), timeout=limit)
                await calibrated()
                await asyncio.wait_for(test_task, timeout=max(60, R.STOP_AT - time.time() + 120))
            else:
                await asyncio.sleep(8)
                base = plugin_counts() if os.path.exists(counts_file) else np.zeros((L, E), np.int64)
                await asyncio.wait_for(calibrate(), timeout=limit)
                await calibrated()
                await asyncio.wait_for(run_pass(ins, rt_test, test, f"{OUT}/full.jsonl", "full"),
                                       timeout=max(60, R.STOP_AT - time.time() + 120))
                await asyncio.sleep(8)
                tst.c = plugin_counts() - base - cal.c
        except asyncio.TimeoutError:
            SUMMARY["phase1_cut"] = True
            if pruner is None:
                await calibrated()
    np.save(f"{OUT}/counts_test.npy", tst.c)
    mark("phase1_done", **tst.report(), **runtime_totals(rt_test),
         log=await stop(proc, log))
    return pruner, tst


async def phase2(ins, test, pruner):
    import httpx
    mark("phase2_load")
    plan = [("0", 8000, KEEP[0], [SPARE]), ("1", 8001, KEEP[1], [])]

    async def bring_up(gpu, port, k, spares):
        for size in [k, *spares]:
            await asyncio.to_thread(pruner.done[size].wait)
            if "error" in pruner.result[size]:
                continue
            log = f"{OUT}/pruned-{size}.log"
            proc, ok, secs = await serve(PRUNED.format(k=size), log, port=port, gpus=gpu, mem="0.95")
            if ok:
                return {"gpu": gpu, "port": port, "k": size, "proc": proc, "log": log,
                        "load_seconds": secs}
            SUMMARY.setdefault("failed_to_serve", {})[str(size)] = await stop(proc, log)
            save_summary()
        return None

    servers = [s for s in await asyncio.gather(*(bring_up(*p) for p in plan)) if s]
    if not servers:
        mark("phase2_failed")
        return
    mark("phase2_ready", serving={s["gpu"]: s["k"] for s in servers},
         load_seconds={s["gpu"]: s["load_seconds"] for s in servers})
    deadline = time.time() + PHASE2
    if R.TOTAL:
        deadline = min(deadline, R.T0 + R.TOTAL - 150)
    all_first = asyncio.Event()
    firsts = []
    limits = httpx.Limits(max_connections=128, max_keepalive_connections=128)
    async with httpx.AsyncClient(timeout=900, limits=limits) as http:

        async def work(s):
            s["rt"] = R.Runtime(http, "m", port=s["port"])
            t = time.time()
            await run_pass(ins, s["rt"], test, f"{OUT}/pruned-{s['k']}.jsonl", f"pruned-{s['k']}")
            s["first_pass_seconds"] = round(time.time() - t, 1)
            s["first_pass_totals"] = runtime_totals(s["rt"])
            firsts.append(s["gpu"])
            mark(f"pruned-{s['k']}_pass1", seconds=s["first_pass_seconds"], **s["first_pass_totals"])
            if len(firsts) == len(servers):
                all_first.set()
                return
            # Keep this GPU busy until the other one finishes: a repeat pass
            # (the pruned model's own run-to-run noise).
            rep = asyncio.create_task(run_pass(ins, s["rt"], test,
                                               f"{OUT}/pruned-{s['k']}.rep2.jsonl", "rep2"))
            await all_first.wait()
            rep.cancel()

        try:
            await asyncio.wait_for(asyncio.gather(*(work(s) for s in servers)),
                                   timeout=max(60, deadline - time.time()))
        except asyncio.TimeoutError:
            SUMMARY["phase2_cut"] = True
    logs = await asyncio.gather(*(stop(s["proc"], s["log"]) for s in servers))
    for s, log in zip(servers, logs):
        SUMMARY[f"pruned-{s['k']}"] = {
            "gpu": s["gpu"], "load_seconds": s["load_seconds"],
            "first_pass_seconds": s.get("first_pass_seconds"),
            "totals": runtime_totals(s["rt"]) if "rt" in s else None, "log": log}
    mark("phase2_done")


def gpu_report():
    """Mean utilisation and peak memory per GPU within each phase window."""
    rows = []
    for line in open(f"{OUT}/gpu.csv"):
        p = [x.strip() for x in line.split(",")]
        if len(p) == 5 and p[2].replace(".", "").isdigit():
            rows.append((time.mktime(time.strptime(p[0].split(".")[0], "%Y/%m/%d %H:%M:%S")),
                         p[1], float(p[2]), float(p[3])))
    ph = SUMMARY["phases"]
    spans = {"phase1": ("phase1_ready", "phase1_done"), "phase2": ("phase2_ready", "phase2_done")}
    out = {}
    for name, (a, b) in spans.items():
        if a not in ph or b not in ph:
            continue
        lo, hi = R.T0 + ph[a]["t"], R.T0 + ph[b]["t"]
        for gpu in sorted({r[1] for r in rows}):
            sel = [r for r in rows if r[1] == gpu and lo <= r[0] <= hi]
            if sel:
                out[f"{name}_gpu{gpu}"] = {
                    "util_mean": round(sum(r[2] for r in sel) / len(sel), 1),
                    "util_ge_90_share": round(sum(r[2] >= 90 for r in sel) / len(sel), 2),
                    "mem_peak_mib": max(r[3] for r in sel), "samples": len(sel)}
    return out


# ── Main ────────────────────────────────────────────────────────────────────

def load_inputs():
    ins = R.load_insights()
    test = [json.loads(l) for l in open(os.path.join(DS, "chapters.jsonl"), encoding="utf-8")]
    books = {}
    for r in map(json.loads, open(os.path.join(DS, "calib.jsonl"), encoding="utf-8")):
        books.setdefault(r["book"], []).append(r)
    for b in books.values():
        b.sort(key=lambda r: r["chapter"])
    return ins, test, books


def hard_stop():
    """Last resort at the total cap: save what exists, end the session."""
    print("HARD STOP at the total cap", flush=True)
    SUMMARY["hard_stop"] = True
    subprocess.run("pkill -f 'vllm serve'; pkill -f nvidia-smi", shell=True)
    SUMMARY["total_seconds"] = round(time.time() - R.T0)
    save_summary()
    os._exit(0)


def main():
    os.makedirs(OUT, exist_ok=True)
    cap = None
    if R.TOTAL and not R.DRY:
        cap = threading.Timer(R.TOTAL, hard_stop)
        cap.daemon = True       # never keeps the session alive after the work
        cap.start()
    wd = R.check_caches([KEY])
    SUMMARY["machine"] = R.machine_report()
    stager = threading.Thread(target=R.stage_model, args=(KEY,))
    stager.start()
    mon = None if R.DRY else gpu_logger()
    install = 0 if R.PREINSTALLED else R.install_offline(wd)
    stager.join()
    if "error" in R.STAGED.get(KEY, {"error": "missing"}):
        print("STOP: staging failed " + json.dumps(R.STAGED.get(KEY)), flush=True)
        sys.exit(1)
    model_path = R.STAGED[KEY]["path"]
    cfg = json.load(open(os.path.join(model_path, "config.json")))
    ins, test, calib_books = load_inputs()
    mark("setup", install_seconds=install, staged=R.STAGED[KEY], test_chapters=len(test),
         calib_chapters=sum(map(len, calib_books.values())))
    if R.DRY:
        dry_run(ins, test, calib_books, cfg, model_path)
        return
    try:
        p1 = asyncio.run(phase1(ins, calib_books, test, cfg, model_path))
        if p1:
            pruner, tst = p1
            # Exact coverage of the test routing, on the CPU during phase 2.
            cov = {}

            def coverage():
                for k in [*KEEP, SPARE]:
                    pruner.done[k].wait()
                    if "error" not in pruner.result[k]:
                        keep = json.load(open(f"{OUT}/expert_map-{k}.json"))["kept"]
                        import prune_experts as PE
                        cov[k] = {"test_pairs": round(PE.coverage(tst.c, keep), 5),
                                  "test_tokens_all_kept": exact_coverage(ROUTES, keep)}
            cth = threading.Thread(target=coverage, daemon=True)
            cth.start()
            asyncio.run(phase2(ins, test, pruner))
            cth.join(timeout=120)
            SUMMARY["test_coverage"] = cov
    finally:
        if cap:
            cap.cancel()
        if mon:
            mon.terminate()
            time.sleep(1)
            try:
                SUMMARY["gpu"] = gpu_report()
            except Exception as e:  # noqa: BLE001
                SUMMARY["gpu"] = f"{type(e).__name__}: {e}"
        SUMMARY["total_seconds"] = round(time.time() - R.T0)
        SUMMARY["cloudflare_requests_blocked"] = len(R.CLOUDFLARE_BLOCKED)
        save_summary()
        print("SUMMARY " + json.dumps(SUMMARY), flush=True)


def dry_run(ins, test, calib_books, cfg, model_path):
    """CPU: everything but serving. Prunes the real checkpoint (stand-in
    counts) to time it and prove the tensor names; checks vLLM accepts the
    serve flags, the fallback plugin is discoverable, the schemas compile,
    the routing decoder, and the fixed-cast data path with a fake model."""
    import numpy as np
    import shutil
    report = {}
    L, E = cfg["num_hidden_layers"], cfg["num_experts"]
    # vLLM has every engine option both phases use (parsing them needs a
    # GPU to infer the device, so read the option list instead).
    code = ("import dataclasses\n"
            "from vllm.engine.arg_utils import EngineArgs\n"
            "f = {x.name for x in dataclasses.fields(EngineArgs)}\n"
            "print(all(n in f for n in ('enable_return_routed_experts', 'scheduling_policy',"
            " 'enforce_eager')))\n")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600)
    report["serve_flags"] = r.stdout.strip() if r.returncode == 0 else "ERR " + r.stderr[-400:]
    # Plugin entry point visible to a fresh process, and its patch applies.
    plug = write_plugin()
    r = subprocess.run([sys.executable, "-c",
                        "import importlib.metadata as m, os;"
                        "eps=[e for e in m.entry_points(group='vllm.general_plugins') if e.name=='expert_count'];"
                        "os.environ['EXPERT_COUNT_OUT']='/tmp/x.npy'; eps[0].load()();"
                        "from vllm.model_executor.layers.fused_moe.router.base_router import BaseRouter;"
                        "print(len(eps), BaseRouter._ec_patched)"],
                       capture_output=True, text=True, timeout=600,
                       env={**os.environ, "PYTHONPATH": plug})
    report["plugin"] = r.stdout.strip() if r.returncode == 0 else r.stderr[-400:]
    # Routing decoder on a synthetic response.
    a = np.random.default_rng(0).integers(0, E, (50, L, cfg["num_experts_per_tok"])).astype(np.uint8)
    buf = io.BytesIO()
    np.save(buf, a)
    c = Counter(L, E, keep_dir="/tmp/routes-dry")
    c.add({"choices": [{"routed_experts": base64.b64encode(buf.getvalue()).decode()}]})
    expect = np.stack([np.bincount(a[:, l, :].ravel(), minlength=E) for l in range(L)])
    report["counter_ok"] = bool((c.c == expect).all())
    # Prune the real weights (stand-in counts), timed; then check the result.
    counts = np.random.default_rng(1).integers(0, 10**6, (L, E))
    np.save("/tmp/counts-dry.npy", counts)
    p = Pruner(model_path, "/tmp/counts-dry.npy", [KEEP[1]])
    p.run()
    res = p.result[KEEP[1]]
    report["prune"] = res
    if "error" not in res:
        from transformers import AutoConfig
        pc = AutoConfig.from_pretrained(res["path"], local_files_only=True)
        idx = json.load(open(os.path.join(res["path"], "model.safetensors.index.json")))
        names = idx["weight_map"]
        report["pruned_config_experts"] = pc.num_experts
        report["pruned_max_expert_id"] = max(int(n.split(".experts.")[1].split(".")[0])
                                             for n in names if ".experts." in n)
        report["pruned_tensors"] = len(names)
        report["exact_cov_ok"] = 0 <= (exact_coverage("/tmp/routes-dry",
                                                     json.load(open(f"{OUT}/expert_map-{KEEP[1]}.json"))["kept"]) or -1) <= 1
        shutil.rmtree(res["path"])
    report["machine_after"] = R.machine_report()
    # Schemas compile with this tokenizer.
    from transformers import AutoTokenizer
    import xgrammar as xgr
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    comp = xgr.GrammarCompiler(xgr.TokenizerInfo.from_huggingface(tok))
    for n in (0, 3):
        comp.compile_json_schema(json.dumps(ins.story_schema(n, casting=True)))
    comp.compile_json_schema(json.dumps(ins.speaker_schema(True)))
    report["schemas"] = "ok"
    # Fixed-cast and calibration paths with a fake model.
    rt = R.FakeRuntime()

    async def go():
        await run_pass(ins, rt, test[:6], f"{OUT}/dry-fixed.jsonl", "dry")
        with open(f"{OUT}/dry-calib.jsonl", "w") as sink:
            await asyncio.gather(*(R.run_book(ins, rt, ch[:2], sink, {})
                                   for ch in calib_books.values()))
    asyncio.run(go())
    fixed = [json.loads(l) for l in open(f"{OUT}/dry-fixed.jsonl")]
    report["fixed_ok"] = sum(r["ok"] for r in fixed)
    report["fixed_with_cast"] = sum(bool(c["cast"]) for c in test)
    report["calib_ok"] = sum(json.loads(l)["ok"] for l in open(f"{OUT}/dry-calib.jsonl"))
    good = (report["counter_ok"] and "error" not in res and report["fixed_ok"] == 6
            and report["pruned_config_experts"] == KEEP[1]
            and report["pruned_max_expert_id"] == KEEP[1] - 1
            and report["plugin"].endswith("1 True")
            and report["serve_flags"] == "True")
    report["cloudflare_requests_blocked"] = len(R.CLOUDFLARE_BLOCKED)
    SUMMARY["dry"] = report
    save_summary()
    print(("DRY RUN OK " if good else "DRY RUN FAILED ") + json.dumps(report), flush=True)
    if not good:
        sys.exit(1)


if __name__ == "__main__":
    main()
