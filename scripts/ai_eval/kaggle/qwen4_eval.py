"""Kaggle 2xT4: Qwen4-35B-A3B with every lossless speed-up, timed and checked.

Weights: ultimaterex/Qwen4-35B-A3B-W4A16-AutoRound (all 256 experts, INT4
group 128 AutoRound; Qwen's own FP8 n-gram table; Qwen's updated MTP layer).
Runtime: the Turing vLLM fork (fork_runtime.py), tensor parallel over both T4s,
fp16 compute (T4 has no bf16 math), fp16 KV cache (vLLM requires it to match
the compute type; no FP8/NVFP4 KV, which would round the cache).

Speed-ups that keep the output distribution (each benchmarked):
  base     no speculation
  mtp1/3   Qwen's built-in multi-token-prediction head drafts 1 / 3 tokens
  dflash7  RadixArk's DFlash2 block draft model drafts 7 tokens
  Speculative tokens are verified by the full model (rejection sampling), so
  what is generated is what the model alone would generate; only speed changes.
  Always on: CUDA graphs for decode, chunked prefill, vision tower not loaded
  (text only), n-gram table read from local disk (page cache) instead of GPU,
  thinking off, in-flight cap so nothing times out in vLLM's queue.

1. Bench: bench.jsonl (fixed casts, all chapters at once) per config at
   temperature 0. base runs twice: two greedy runs of the same model differ a
   little (batch order changes fp16 rounding); that is the noise floor. A
   config whose outputs differ from base by more than base differs from itself
   (+QWEN4_TOL) is reported as not lossless and never wins.
2. Quality: the fastest lossless config on chapters.jsonl (the 40 chapters of
   the Modal Qwen 4 vs Qwen 3 comparison), production settings (temperature
   0.2, cast carried chapter to chapter, books in parallel). Scored locally
   against the Modal Qwen 4 (llama.cpp UD-Q4_K_M) and Qwen 3 outputs.

Books come only from the dataset files; run_eval refuses any Cloudflare lookup.
Env: QWEN4_SMALL=1 (quick speed check vs Qwen 3, see below), QWEN4_CONFIGS=base,mtp1,mtp3,dflash7  QWEN4_SEQS=16 (max-num-seqs)
QWEN4_INFLIGHT=16  QWEN4_KV=auto  QWEN4_MEM=0.94  QWEN4_TOL=0.03
QWEN4_QUALITY=1  EVAL_TOTAL_MIN (hard cap)  EVAL_DRY=1 (CPU dry run).
Outputs (/kaggle/working/out): bench-<cfg>[-2].jsonl, quality-<cfg>.jsonl,
<cfg>.log, gpu.csv, summary.json.
"""
import asyncio
import glob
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


DS = os.path.dirname(os.path.abspath(_find("fork_runtime.py") or "fork_runtime.py"))
sys.path.insert(0, DS)
os.environ.setdefault("EVAL_ARCS", "0")   # as in the Modal comparison
import run_eval as R  # noqa: E402
import prune_eval as P  # noqa: E402  (serve/stop/run_pass/logging helpers)
import fork_runtime as F  # noqa: E402

KEY, DRAFT = "qwen4-35b-a3b-ar", "qwen4-dflash2"
R.MODELS[KEY] = ("ultimaterex/Qwen4-35B-A3B-W4A16-AutoRound", [], None)
R.MODELS[DRAFT] = ("RadixArk/Qwen4-35B-A3B-Dflash2", [], None)
SEQS = int(os.environ.get("QWEN4_SEQS", "16"))
INFLIGHT = int(os.environ.get("QWEN4_INFLIGHT", "16"))
# vLLM refuses a bf16 cache with fp16 compute (T4 has no bf16 math), so the
# cache is fp16 ("auto"): finer than bf16, unrounded (no FP8/NVFP4).
KV = os.environ.get("QWEN4_KV", "auto")
MEM = os.environ.get("QWEN4_MEM", "0.94")
TOL = float(os.environ.get("QWEN4_TOL", "0.03"))
# QWEN4_SMALL=1: the quick Qwen 4 vs Qwen 3 speed check. The same 12 bench
# chapters at production settings (temperature 0.2) as the Qwen 3 bench on
# these GPUs (speed test v2, tp2: 451.6 s, 88 output tok/s), no repeat, no
# quality phase. The losslessness check needs the full run (temperature 0).
SMALL = os.environ.get("QWEN4_SMALL") == "1"
QWEN3_BENCH_SECONDS = 451.6
QUALITY = os.environ.get("QWEN4_QUALITY", "0" if SMALL else "1") == "1"
CONFIGS = [c for c in os.environ.get(
    "QWEN4_CONFIGS", "dflash7" if SMALL else "base,mtp1,mtp3,dflash7").split(",") if c]
# Small check: the bench is cut after this long and compared on output
# tokens/s (Qwen 3 bench: 88.2 tok/s); 0 = run it to the end.
BENCH_MAX_S = float(os.environ.get("QWEN4_BENCH_MAX_S", "240" if SMALL else "2400"))
QWEN3_BENCH_TOK_S = 88.2
BENCH_TEMP = float(os.environ.get("QWEN4_BENCH_TEMP", "0.2" if SMALL else "0"))
FORK_DIR = os.environ.get("QWEN4_FORK_DIR", "/tmp/fork")
OUT = R.OUT
S = P.SUMMARY
S.clear()
S.update(small=SMALL, bench_temperature=BENCH_TEMP, qwen3_bench_seconds=QWEN3_BENCH_SECONDS,
         configs=CONFIGS, max_num_seqs=SEQS, inflight=INFLIGHT, kv_cache_dtype=KV,
         phases={}, bench={}, retries={})
FORK = {"env": {}, "root": None, "mtp_meta": False}


def spec_config(cfg):
    if cfg == "base":
        return None
    if cfg.startswith("mtp"):
        return {"method": "mtp", "num_speculative_tokens": int(cfg[3:]),
                "index_share_for_mtp_iteration": True}
    if cfg.startswith("dflash"):
        return {"method": "dflash", "model": R.STAGED[DRAFT]["path"],
                "num_speculative_tokens": int(cfg[6:])}
    raise ValueError(cfg)


def server_args(cfg, kv):
    """The fork's launcher flags for Qwen4 W4A16 TP2 on sm75 (launcher.sh
    build_args), minus FP8 KV and images."""
    a = ["--trust-remote-code", "--quantization", "compressed-tensors",
         "--kv-cache-dtype", kv, "--language-model-only",
         "--engram-config", json.dumps({"disk_offload": True}),
         "--kernel-config.enable_jit_warmup=false", "--no-enable-extensible-kv-cache",
         "--enable-chunked-prefill", "--max-num-batched-tokens", "4096",
         "--additional-config", json.dumps({"gdn_prefill_backend": "flashqla_legacy"}),
         "--compilation-config", json.dumps({"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"})]
    spec = spec_config(cfg)
    if spec:
        a += ["--speculative-config", json.dumps(spec)]
    return a


def server_env():
    return {**FORK["env"],
            "VLLM_SM75_PREFER_HUMMING": "1",            # the fork's sm75 MoE kernels
            "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB": "32",  # QSA prefill scratch fits a 16 GB card
            "VLLM_ENGINE_READY_TIMEOUT_S": "3600",      # first start compiles kernels
            "VLLM_USE_FLASHINFER_SAMPLER": "0",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}


async def start(cfg):
    """Start a config's server; one retry with the known fix for its failure
    (MTP draft OOM at load: meta-device init; KV dtype rejected: auto)."""
    kv = KV
    for attempt in (1, 2):
        log = f"{OUT}/{cfg}.log" if attempt == 1 else f"{OUT}/{cfg}-retry.log"
        proc, ok, secs = await P.serve(R.STAGED[KEY]["path"], log, mem=MEM, tp=2, seqs=SEQS,
                                       extra=server_args(cfg, kv), env_extra=server_env())
        if ok:
            return proc, log, secs
        lines = await P.stop(proc, log)
        text = open(log, errors="replace").read()
        fix = None
        if cfg.startswith("mtp") and not FORK["mtp_meta"] and "out of memory" in text.lower():
            FORK["mtp_meta"] = F.patch_mtp_meta(FORK["root"])
            fix = f"mtp meta init: {FORK['mtp_meta']}"
        elif kv != "auto" and "kv" in text.lower() and ("dtype" in text.lower()):
            kv, fix = "auto", "kv-cache-dtype auto"
        S["retries"][cfg] = {"first_error": lines[-6:], "fix": fix}
        P.save_summary()
        if not fix:
            return None, log, secs
    return None, log, secs


async def scrape_metrics():
    """vLLM's speculative-decoding counters (accepted / drafted tokens)."""
    import httpx
    try:
        async with httpx.AsyncClient(timeout=10) as c:
            text = (await c.get(f"http://127.0.0.1:{R.PORT}/metrics")).text
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)[:100]}
    out = {}
    for line in text.splitlines():
        if line.startswith("vllm:spec_decode") and not line.startswith("#"):
            name, _, val = line.rpartition(" ")
            key = name.split("{")[0].removeprefix("vllm:")
            try:
                out[key] = out.get(key, 0) + float(val)
            except ValueError:
                pass
    if out.get("spec_decode_num_draft_tokens_total"):
        out["acceptance_rate"] = round(out.get("spec_decode_num_accepted_tokens_total", 0)
                                       / out["spec_decode_num_draft_tokens_total"], 3)
    return out


async def bench_pass(cfg, ins, chapters, tag):
    import httpx
    path = f"{OUT}/bench-{tag}.jsonl"
    open(path, "w").close()
    t = time.time()
    limits = httpx.Limits(max_connections=INFLIGHT + 16, max_keepalive_connections=INFLIGHT + 16)
    async with httpx.AsyncClient(timeout=1800, limits=limits) as http:
        rt = R.Runtime(http, "m", extra={"temperature": BENCH_TEMP}, limit=asyncio.Semaphore(INFLIGHT))
        try:
            await asyncio.wait_for(P.run_pass(ins, rt, chapters, path, tag),
                                   timeout=BENCH_MAX_S or None)
            cut = False
        except asyncio.TimeoutError:
            cut = True
    seconds = round(time.time() - t, 1)
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    return {"seconds": seconds, "cut": cut, "ok": sum(r.get("ok", False) for r in rows),
            "chapters": len(chapters), **P.runtime_totals(rt),
            "completion_tokens_per_s": round(rt.completion_tokens / max(seconds, 0.1), 1)}


def _content(r):
    return {k: v for k, v in r.items() if k not in ("run", "seconds")}


def agreement(path_a, path_b):
    """How far two bench passes differ: whole chapters identical, and lines
    given the same speaker."""
    def load(p):
        return {(r["book"], r["chapter"]): r for r in map(json.loads, open(p, encoding="utf-8"))
                if r.get("ok")}
    a, b = load(path_a), load(path_b)
    both = sorted(set(a) & set(b))
    same_ch = sum(json.dumps(_content(a[k]), sort_keys=True) == json.dumps(_content(b[k]), sort_keys=True)
                  for k in both)
    lines = same = 0
    for k in both:
        sa, sb = a[k].get("speakers") or {}, b[k].get("speakers") or {}
        for i in set(sa) | set(sb):
            lines += 1
            same += sa.get(i) == sb.get(i)
    return {"chapters_compared": len(both), "chapters_identical": same_ch,
            "chapter_identical_share": round(same_ch / max(1, len(both)), 3),
            "speaker_lines": lines, "speaker_same_share": round(same / max(1, lines), 3)}


async def bench(cfg, ins, chapters):
    P.mark(f"bench_{cfg}_load")
    proc, log, secs = await start(cfg)
    if not proc:
        S["bench"][cfg] = {"error": "did not start", "log": P.keep_log(log)}
        P.save_summary()
        return
    P.mark(f"bench_{cfg}_ready", load_seconds=secs)
    res = {"load_seconds": secs, **await bench_pass(cfg, ins, chapters, cfg)}
    res["spec"] = await scrape_metrics()
    res["vs_qwen3_bench"] = None if res["cut"] else round(QWEN3_BENCH_SECONDS / max(res["seconds"], 0.1), 2)
    res["vs_qwen3_tok_s"] = round(res["completion_tokens_per_s"] / QWEN3_BENCH_TOK_S, 2)
    if cfg == "base" and not SMALL:   # noise floor: the same greedy run again
        res["repeat"] = await bench_pass(cfg, ins, chapters, "base-2")
    P.mark(f"bench_{cfg}_done")
    res["log"] = await P.stop(proc, log)
    S["bench"][cfg] = res
    P.save_summary()


def pick_winner():
    b = S["bench"]
    if SMALL:   # speed only (temperature 0.2 runs can't be compared line by line)
        good = {c: r for c, r in b.items() if "error" not in r and r["calls"]}
        return max(good, key=lambda c: good[c]["completion_tokens_per_s"]) if good else None
    if "base" not in b or "error" in b["base"]:
        return None
    noise = agreement(f"{OUT}/bench-base.jsonl", f"{OUT}/bench-base-2.jsonl")
    S["noise_base_vs_base"] = noise
    good = {}
    for cfg, r in b.items():
        if "error" in r or r["cut"] or r["ok"] < 0.9 * r["chapters"]:
            continue
        if cfg != "base":
            r["vs_base"] = agreement(f"{OUT}/bench-base.jsonl", f"{OUT}/bench-{cfg}.jsonl")
            r["lossless"] = r["vs_base"]["speaker_same_share"] >= noise["speaker_same_share"] - TOL
            if not r["lossless"]:
                continue
        good[cfg] = r
    P.save_summary()
    return min(good, key=lambda c: good[c]["seconds"]) if good else None


async def quality(cfg, ins, books):
    import httpx
    P.mark("quality_load", config=cfg)
    proc, log, secs = await start(cfg)
    if not proc:
        P.mark("quality_failed", log=P.keep_log(log))
        return
    P.mark("quality_ready", load_seconds=secs)
    R.STOP_AT = None
    t0 = time.time()
    path = f"{OUT}/quality-{cfg}.jsonl"
    limits = httpx.Limits(max_connections=INFLIGHT + 16, max_keepalive_connections=INFLIGHT + 16)
    async with httpx.AsyncClient(timeout=1800, limits=limits) as http:
        rt = R.Runtime(http, "m", limit=asyncio.Semaphore(INFLIGHT))   # temperature 0.2
        skipped = {}
        with open(path, "w", encoding="utf-8") as sink:
            limit = (R.T0 + R.TOTAL - 180 - time.time()) if R.TOTAL else None
            try:
                await asyncio.wait_for(asyncio.gather(
                    *(R.run_book(ins, rt, ch, sink, skipped) for ch in books.values())), timeout=limit)
                cut = False
            except asyncio.TimeoutError:
                cut = True
    seconds = round(time.time() - t0, 1)
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    n = sum(map(len, books.values()))
    S["quality"] = {"config": cfg, "load_seconds": secs, "seconds": seconds, "cut": cut,
                    "chapters": n, "done": len(rows), "ok": sum(r.get("ok", False) for r in rows),
                    "seconds_per_chapter": round(seconds / max(1, len(rows)), 2),
                    "modal_l40s_llamacpp_seconds_per_chapter": 11.4,
                    **P.runtime_totals(rt), "spec": await scrape_metrics()}
    P.mark("quality_done")
    S["quality"]["log"] = await P.stop(proc, log)
    P.save_summary()


def load_books():
    books = {}
    for r in map(json.loads, open(os.path.join(DS, "chapters.jsonl"), encoding="utf-8")):
        books.setdefault(r["book"], []).append(r)
    for b in books.values():
        b.sort(key=lambda r: r["chapter"])
    return books


async def main_async(ins, bench_set, books):
    for cfg in CONFIGS:
        await bench(cfg, ins, bench_set)
    if SMALL and "base" not in CONFIGS and all("error" in r for r in S["bench"].values()):
        await bench("base", ins, bench_set)   # speculation failed to start: plain model
    winner = pick_winner()
    S["winner"] = winner
    P.save_summary()
    if winner and QUALITY:
        await quality(winner, ins, books)


def setup():
    """Weights (main + draft) from Hugging Face and the fork image from
    ghcr.io, all at once; nothing is installed into the host Python."""
    def fork():
        t = time.time()
        try:
            FORK["root"] = F.fetch(FORK_DIR)
            FORK["env"] = F.runtime_env(FORK["root"])
            FORK["probe"] = F.probe(FORK["env"])
        except Exception as e:  # noqa: BLE001
            FORK["error"] = f"{type(e).__name__}: {e}"[:400]
        FORK["seconds"] = round(time.time() - t)
    threads = [threading.Thread(target=R.stage_model, args=(k,)) for k in (KEY, DRAFT)]
    threads.append(threading.Thread(target=fork))
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    S["fork"] = {k: v for k, v in FORK.items() if k not in ("env",)}
    S["staged"] = {k: R.STAGED.get(k) for k in (KEY, DRAFT)}
    bad = [k for k in (KEY, DRAFT) if "error" in R.STAGED.get(k, {"error": "missing"})]
    probe = FORK.get("probe") or {}
    if bad or "error" in FORK or not probe.get("qwen4_arch"):
        P.mark("setup_failed", bad=bad, fork=S["fork"])
        print("STOP: setup failed " + json.dumps(S["fork"])[:1500], flush=True)
        sys.exit(1)


def main():
    os.makedirs(OUT, exist_ok=True)
    S["machine"] = R.machine_report()
    mon = None if R.DRY else P.gpu_logger()
    cap = None
    if R.TOTAL and not R.DRY:
        cap = threading.Timer(R.TOTAL, P.hard_stop)
        cap.daemon = True
        cap.start()
    try:
        setup()
        ins = R.load_insights()
        bench_set = [json.loads(l) for l in open(os.path.join(DS, "bench.jsonl"), encoding="utf-8")]
        books = load_books()
        P.mark("setup", seconds=round(time.time() - R.T0), bench_chapters=len(bench_set),
               books=len(books), chapters=sum(map(len, books.values())))
        if R.DRY:
            dry_run(ins, bench_set, books)
            return
        asyncio.run(main_async(ins, bench_set, books))
    finally:
        if cap:
            cap.cancel()
        if mon:
            mon.terminate()
            time.sleep(1)
            spans = {f"bench_{c}": (f"bench_{c}_ready", f"bench_{c}_done") for c in CONFIGS}
            spans["quality"] = ("quality_ready", "quality_done")
            try:
                S["gpu"] = gpu_spans(spans)
            except Exception as e:  # noqa: BLE001
                S["gpu"] = f"{type(e).__name__}: {e}"
        S["total_seconds"] = round(time.time() - R.T0)
        S["cloudflare_requests_blocked"] = len(R.CLOUDFLARE_BLOCKED)
        P.save_summary()
        print("SUMMARY " + json.dumps({k: v for k, v in S.items() if k not in ("fork",)})[:6000],
              flush=True)


def gpu_spans(spans):
    """Mean utilisation / peak memory per GPU between named marks."""
    rows = []
    for line in open(f"{OUT}/gpu.csv"):
        p = [x.strip() for x in line.split(",")]
        if len(p) == 5 and p[2].replace(".", "").isdigit():
            rows.append((time.mktime(time.strptime(p[0].split(".")[0], "%Y/%m/%d %H:%M:%S")),
                         p[1], float(p[2]), float(p[3])))
    ph, out = S["phases"], {}
    for name, (a, b) in spans.items():
        if a not in ph or b not in ph:
            continue
        lo, hi = R.T0 + ph[a]["t"], R.T0 + ph[b]["t"]
        for gpu in sorted({r[1] for r in rows}):
            sel = [r for r in rows if r[1] == gpu and lo <= r[0] <= hi]
            if sel:
                out[f"{name}_gpu{gpu}"] = {"util_mean": round(sum(r[2] for r in sel) / len(sel), 1),
                                           "mem_peak_mib": max(r[3] for r in sel)}
    return out


DRY_CHECK = r"""
import json, sys, types
ds, model, out = sys.argv[1:4]
sys.path.insert(0, ds)
import run_eval as R
ins = R.load_insights()
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(model, trust_remote_code=True, local_files_only=True)
res = {"tokenizer": type(tok).__name__}
msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]
text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
res["template_tail"] = text[-120:]
rows = [json.loads(l) for l in open(ds + "/chapters.jsonl")] + [json.loads(l) for l in open(ds + "/bench.jsonl")]
longest = max(rows, key=lambda r: len(" ".join(r["paragraphs"]).split()))
res["longest_words"] = len(" ".join(longest["paragraphs"]).split())
res["longest_tokens"] = len(tok(" ".join(longest["paragraphs"]))["input_ids"])
import xgrammar as xgr
comp = xgr.GrammarCompiler(xgr.TokenizerInfo.from_huggingface(tok))
for n in (0, 3):
    comp.compile_json_schema(json.dumps(ins.story_schema(n, casting=True)))
comp.compile_json_schema(json.dumps(ins.speaker_schema(True)))
res["schemas"] = "ok"
print("CHECK " + json.dumps(res))
"""


def dry_run(ins, bench_set, books):
    """CPU: image unpacked and importable, weights + draft downloaded, the
    fork knows every flag used, tokenizer/template/grammar work with the
    fork's own libraries, the MTP fallback patch applies, and the bench +
    quality paths run end to end with a fake model."""
    report = {"fork": S["fork"], "staged": S["staged"]}
    env = {**os.environ, **FORK["env"]}
    r = subprocess.run(["python3.12", "-c", DRY_CHECK, DS, R.STAGED[KEY]["path"], OUT],
                       capture_output=True, text=True, env=env, timeout=1800)
    chk = next((json.loads(l[6:]) for l in r.stdout.splitlines() if l.startswith("CHECK ")),
               {"error": (r.stderr or r.stdout)[-1500:]})
    report["check"] = chk
    # Every CLI flag server_args uses, as the fork's parser spells them.
    h = subprocess.run(["vllm", "serve", "--help=all"], capture_output=True, text=True, env=env,
                       timeout=900)
    flags = sorted({a.split("=")[0] for a in server_args("dflash7", KV) if a.startswith("--")})
    helptext = h.stdout + h.stderr
    report["flags_in_help"] = {f: f in helptext for f in flags} if "--engram-config" in helptext \
        else f"help unavailable on CPU: {helptext[-300:]}"
    # The MTP meta-init fallback applies to the fork's file (then restored).
    p = os.path.join(FORK["root"], F.SITE, "vllm/models/qwen4_exp/nvidia/mtp.py")
    orig = open(p).read()
    ok = F.patch_mtp_meta(FORK["root"])
    c = subprocess.run(["python3.12", "-m", "py_compile", p], capture_output=True, text=True, env=env)
    open(p, "w").write(orig)
    report["mtp_meta_patch"] = ok and c.returncode == 0
    rt = R.FakeRuntime()
    rt.limit = asyncio.Semaphore(INFLIGHT)

    async def go():
        await P.run_pass(ins, rt, bench_set, f"{OUT}/dry-bench.jsonl", "dry")
        with open(f"{OUT}/dry-quality.jsonl", "w") as sink:
            await asyncio.gather(*(R.run_book(ins, rt, ch, sink, {}) for ch in books.values()))
    asyncio.run(go())
    rows = [json.loads(l) for l in open(f"{OUT}/dry-quality.jsonl")]
    report.update(bench_ok=sum(json.loads(l)["ok"] for l in open(f"{OUT}/dry-bench.jsonl")),
                  bench=len(bench_set), chapters=len(rows), ok=sum(r["ok"] for r in rows),
                  cloudflare_requests_blocked=len(R.CLOUDFLARE_BLOCKED),
                  machine_after=R.machine_report())
    probe = S["fork"].get("probe", {})
    good = (probe.get("qwen4_arch") and all(probe.get("engine_args", {}).values())
            and chk.get("schemas") == "ok" and report["mtp_meta_patch"]
            and report["bench_ok"] == len(bench_set)
            and report["ok"] == report["chapters"] == sum(map(len, books.values()))
            and not report["cloudflare_requests_blocked"])
    S["dry"] = report
    P.save_summary()
    print(("DRY RUN OK " if good else "DRY RUN FAILED ") + json.dumps(report)[:5000], flush=True)
    if not good:
        sys.exit(1)


if __name__ == "__main__":
    main()
