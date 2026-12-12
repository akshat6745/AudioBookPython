"""Kaggle 2xT4: fastest way to split Qwen3-30B-A3B over the two GPUs, then the
whole Gutenberg shelf analysed as production does, timed.

Same weights, same prompts: only how the model is laid out over the GPUs
changes, so quality is unaffected (scored afterwards anyway).

1. Benchmark: the same bench chapters (fixed casts, so all run at once) on
   each layout in SPEED_CONFIGS:
     tp2    tensor parallel (every layer split over both GPUs; today's setup)
     pp2    pipeline parallel (layers 0-23 on GPU0, 24-47 on GPU1)
     tp2ep  tensor parallel + expert parallel (each GPU holds half the experts)
   A layout that fails to start is skipped. Fastest bench wins.
2. Full run with the winner: every chapter of every book in chapters.jsonl,
   books at once, chapters in order with the cast carried forward, story +
   speakers + voice-studio fields + arcs (EVAL_ARCS=1), as process_chapter does.

Requests in flight are capped (SPEED_INFLIGHT) so none waits in vLLM's queue
long enough to time out. nvidia-smi is logged every 2 s. Books come only from
the dataset files; run_eval refuses any Cloudflare lookup.

Inputs (dataset): chapters.jsonl (books), bench.jsonl (bench chapters with
"cast"), insights.py, arcs.py, local_d1.py, sql files, run_eval.py,
prune_eval.py. Outputs (/kaggle/working/out): bench-<cfg>.jsonl, books.jsonl,
arcs.sqlite, gpu.csv, progress.jsonl, summary.json, *.log.

Env: Longest book first (full run): vLLM priority scheduling. A book's chain calls
(story, arcs: the next chapter waits on them) get priority by book length, the
longest first; speaker calls (nothing waits on them) come after every chain.
Same requests and outputs, only the order changes; the longest chain sets the
finish time, so it runs at near full speed and the rest fill the gaps.
SPEED_PRIORITY=0 turns it off.

SPEED_CONFIGS=tp2,pp2,tp2ep, SPEED_FORCE=<cfg> (skip the benchmark),
SPEED_INFLIGHT=64, SPEED_SEQS=48 (vLLM max-num-seqs), EVAL_TOTAL_MIN (hard cap),
EVAL_DRY=1 (CPU dry run).
"""
import asyncio
import glob
import json
import os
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


DS = os.path.dirname(os.path.abspath(_find("prune_eval.py") or "prune_eval.py"))
sys.path.insert(0, DS)
os.environ.setdefault("EVAL_ARCS", "1")
import run_eval as R  # noqa: E402
import prune_eval as P  # noqa: E402  (serve/stop/run_pass/logging helpers)

KEY = "qwen3-30b-a3b"
# name -> (tensor parallel size, extra vllm args)
LAYOUTS = {
    "tp2": (2, []),
    "pp2": (1, ["--pipeline-parallel-size", "2"]),
    "tp2ep": (2, ["--enable-expert-parallel"]),
}
CONFIGS = [c for c in os.environ.get("SPEED_CONFIGS", "tp2,pp2,tp2ep").split(",") if c]
FORCE = os.environ.get("SPEED_FORCE")
INFLIGHT = int(os.environ.get("SPEED_INFLIGHT", "64"))
SEQS = int(os.environ.get("SPEED_SEQS", "48"))
PRIORITY = os.environ.get("SPEED_PRIORITY", "1") == "1"
SPEAKER_PRIORITY = 1000      # after every book's chain calls


class BookRuntime(R.Runtime):
    """One per book: chain calls at the book's priority, speaker calls after
    all chains, each kind under its own in-flight cap (waiting speaker calls
    never hold a slot a chain call needs)."""

    def __init__(self, http, rank, chain_limit, speaker_limit):
        super().__init__(http, "m")
        self.rank, self.chain_limit, self.speaker_limit = rank, chain_limit, speaker_limit

    async def complete(self, system, user, schema, max_tokens):
        speaker = "speakers" in schema.get("properties", {})
        # Read by Runtime.complete before its first await (single event loop),
        # so concurrent calls on this runtime each get their own values.
        self.extra = {"priority": SPEAKER_PRIORITY + self.rank if speaker else self.rank} \
            if PRIORITY else {}
        self.limit = self.speaker_limit if speaker else self.chain_limit
        return await super().complete(system, user, schema, max_tokens)


def totals(rts):
    keys = ("calls", "invalid_json", "prompt_tokens", "completion_tokens", "timeouts")
    return {k: sum(P.runtime_totals(rt)[k] for rt in rts) for k in keys}
OUT = R.OUT
S = P.SUMMARY
S.clear()
S.update(configs=CONFIGS, inflight=INFLIGHT, max_num_seqs=SEQS, phases={}, bench={})


def gpu_spans(spans):
    """Mean utilisation / peak memory per GPU for named (start, end) marks."""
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
                out[f"{name}_gpu{gpu}"] = {
                    "util_mean": round(sum(r[2] for r in sel) / len(sel), 1),
                    "util_ge_90_share": round(sum(r[2] >= 90 for r in sel) / len(sel), 2),
                    "mem_peak_mib": max(r[3] for r in sel)}
    return out


async def bench(ins, cfg, chapters, model_path):
    import httpx
    tp, extra = LAYOUTS[cfg]
    log = f"{OUT}/bench-{cfg}.log"
    P.mark(f"bench_{cfg}_load")
    proc, ok, secs = await P.serve(model_path, log, extra=extra, tp=tp, seqs=SEQS)
    if not ok:
        S["bench"][cfg] = {"error": "did not start", "log": await P.stop(proc, log)}
        P.save_summary()
        return None
    P.mark(f"bench_{cfg}_ready", load_seconds=secs)
    t = time.time()
    limits = httpx.Limits(max_connections=INFLIGHT + 16, max_keepalive_connections=INFLIGHT + 16)
    async with httpx.AsyncClient(timeout=900, limits=limits) as http:
        rt = R.Runtime(http, "m", limit=asyncio.Semaphore(INFLIGHT))
        try:
            await asyncio.wait_for(P.run_pass(ins, rt, chapters, f"{OUT}/bench-{cfg}.jsonl", cfg),
                                   timeout=1500)
            cut = False
        except asyncio.TimeoutError:
            cut = True
    seconds = round(time.time() - t, 1)
    P.mark(f"bench_{cfg}_done")
    done = [json.loads(l) for l in open(f"{OUT}/bench-{cfg}.jsonl", encoding="utf-8")]
    res = {"load_seconds": secs, "seconds": seconds, "cut": cut,
           "ok": sum(r.get("ok", False) for r in done), "chapters": len(chapters),
           **P.runtime_totals(rt),
           "completion_tokens_per_s": round(rt.completion_tokens / seconds, 1),
           "log": await P.stop(proc, log)}
    S["bench"][cfg] = res
    P.save_summary()
    return res


async def full_run(ins, cfg, books, model_path):
    import httpx
    tp, extra = LAYOUTS[cfg]
    log = f"{OUT}/full-{cfg}.log"
    P.mark("full_load", layout=cfg, priority=PRIORITY)
    sched = ["--scheduling-policy", "priority"] if PRIORITY else []
    proc, ok, secs = await P.serve(model_path, log, extra=[*extra, *sched], tp=tp, seqs=SEQS)
    if not ok:
        P.mark("full_failed", log=await P.stop(proc, log))
        return
    P.mark("full_ready", load_seconds=secs)
    R.STOP_AT = None                     # only the total cap applies
    t0 = time.time()
    words = {b: sum(len(" ".join(c["paragraphs"]).split()) for c in ch) for b, ch in books.items()}
    finished = {}
    limits = httpx.Limits(max_connections=2 * INFLIGHT + 16, max_keepalive_connections=2 * INFLIGHT + 16)
    # Low-priority speaker calls may wait in vLLM's queue a long time by
    # design: no short client timeout (the total cap still applies).
    async with httpx.AsyncClient(timeout=7200, limits=limits) as http:
        chain_limit, speaker_limit = asyncio.Semaphore(INFLIGHT), asyncio.Semaphore(INFLIGHT)
        rts = {b: BookRuntime(http, rank, chain_limit, speaker_limit)
               for rank, b in enumerate(books)}       # books are longest first
        skipped = {}
        sink = open(f"{OUT}/books.jsonl", "w", encoding="utf-8")

        async def one(book, chapters):
            await R.run_book(ins, rts[book], chapters, sink, skipped)
            finished[book] = round(time.time() - t0)
            print(f"BOOK DONE {book} {finished[book]}s", flush=True)

        async def progress():
            with open(f"{OUT}/progress.jsonl", "w") as f:
                while True:
                    await asyncio.sleep(300)
                    sink.flush()
                    n = sum(1 for _ in open(f"{OUT}/books.jsonl", encoding="utf-8"))
                    f.write(json.dumps({"t": round(time.time() - t0), "chapters": n,
                                        "books_done": len(finished),
                                        **totals(rts.values())}) + "\n")
                    f.flush()

        prog = asyncio.create_task(progress())
        limit = (R.T0 + R.TOTAL - 120 - time.time()) if R.TOTAL else None
        try:
            await asyncio.wait_for(asyncio.gather(*(one(b, c) for b, c in books.items())),
                                   timeout=limit)
        except asyncio.TimeoutError:
            S["full_cut_at_cap"] = True
        prog.cancel()
        sink.close()
    seconds = round(time.time() - t0)
    rows = [json.loads(l) for l in open(f"{OUT}/books.jsonl", encoding="utf-8")]
    per_book = {}
    for b, ch in books.items():
        mine = [r for r in rows if r["book"] == b]
        per_book[b] = {"chapters": len(ch), "done": len(mine), "ok": sum(r.get("ok", False) for r in mine),
                       "words": words[b], "finished_s": finished.get(b),
                       "arcs_errors": sum(bool(r.get("arcs_error")) for r in mine)}
    done_words = sum(words[b] for b in finished)
    S["full"] = {"layout": cfg, "load_seconds": secs, "seconds": seconds,
                 "chapters_done": len(rows), "chapters_total": sum(map(len, books.values())),
                 "books_finished": len(finished), "skipped_after_deadline": skipped,
                 "words_per_min_finished_books": round(done_words / max(1, seconds) * 60),
                 "priority": PRIORITY, **totals(rts.values()), "per_book": per_book,
                 "log": await P.stop(proc, log)}
    P.mark("full_done")


def load_books():
    books = {}
    for r in map(json.loads, open(os.path.join(DS, "chapters.jsonl"), encoding="utf-8")):
        books.setdefault(r["book"], []).append(r)
    for b in books.values():
        b.sort(key=lambda r: r["chapter"])
    # Longest chains first (they set the finish time): one step per chapter,
    # plus about one more per 3,000 words (long chapters are split in parts).
    def chain(ch):
        return len(ch) + sum(len(" ".join(c["paragraphs"]).split()) for c in ch) / 3000
    return dict(sorted(books.items(), key=lambda kv: -chain(kv[1])))


async def main_async(ins, bench_set, books, model_path):
    if FORCE:
        winner = FORCE
    else:
        for cfg in CONFIGS:
            await bench(ins, cfg, bench_set, model_path)
        good = {c: r for c, r in S["bench"].items()
                if "error" not in r and not r["cut"] and r["ok"] >= 0.9 * r["chapters"]}
        if not good:
            P.mark("no_layout_worked")
            return
        winner = min(good, key=lambda c: good[c]["seconds"])
    S["winner"] = winner
    P.save_summary()
    await full_run(ins, winner, books, model_path)


def main():
    os.makedirs(OUT, exist_ok=True)
    wd = R.check_caches([KEY])
    S["machine"] = R.machine_report()
    stager = threading.Thread(target=R.stage_model, args=(KEY,))
    stager.start()
    mon = None if R.DRY else P.gpu_logger()
    install = 0 if R.PREINSTALLED else R.install_offline(wd)
    stager.join()
    if "error" in R.STAGED.get(KEY, {"error": "missing"}):
        print("STOP: staging failed " + json.dumps(R.STAGED.get(KEY)), flush=True)
        sys.exit(1)
    model_path = R.STAGED[KEY]["path"]
    ins = R.load_insights()
    R.load_arcs(ins, f"{OUT}/arcs.sqlite")
    bench_set = [json.loads(l) for l in open(os.path.join(DS, "bench.jsonl"), encoding="utf-8")]
    books = load_books()
    P.mark("setup", install_seconds=install, staged=R.STAGED[KEY], bench_chapters=len(bench_set),
           books=len(books), chapters=sum(map(len, books.values())))
    if R.DRY:
        dry_run(ins, bench_set, books)
        return
    cap = None
    if R.TOTAL:
        cap = threading.Timer(R.TOTAL, P.hard_stop)
        cap.daemon = True
        cap.start()
    try:
        asyncio.run(main_async(ins, bench_set, books, model_path))
    finally:
        if cap:
            cap.cancel()
        if mon:
            mon.terminate()
            time.sleep(1)
            spans = {f"bench_{c}": (f"bench_{c}_ready", f"bench_{c}_done") for c in CONFIGS}
            spans["full"] = ("full_ready", "full_done")
            try:
                S["gpu"] = gpu_spans(spans)
            except Exception as e:  # noqa: BLE001
                S["gpu"] = f"{type(e).__name__}: {e}"
        S["total_seconds"] = round(time.time() - R.T0)
        S["cloudflare_requests_blocked"] = len(R.CLOUDFLARE_BLOCKED)
        P.save_summary()
        print("SUMMARY " + json.dumps({k: v for k, v in S.items() if k != "full"}), flush=True)


def dry_run(ins, bench_set, books):
    """CPU: install, weights, vLLM knows every layout option, schemas compile,
    and the bench and whole-book paths (arcs included) with a fake model."""
    import subprocess
    report = {}
    code = ("import dataclasses\n"
            "from vllm.engine.arg_utils import EngineArgs\n"
            "f = {x.name for x in dataclasses.fields(EngineArgs)}\n"
            "print(all(n in f for n in ('pipeline_parallel_size', 'enable_expert_parallel',"
            " 'tensor_parallel_size', 'max_num_seqs')))\n")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600)
    report["layout_flags"] = r.stdout.strip() if r.returncode == 0 else "ERR " + r.stderr[-400:]
    from transformers import AutoTokenizer
    import xgrammar as xgr
    tok = AutoTokenizer.from_pretrained(R.STAGED[KEY]["path"], local_files_only=True)
    comp = xgr.GrammarCompiler(xgr.TokenizerInfo.from_huggingface(tok))
    for n in (0, 3):
        comp.compile_json_schema(json.dumps(ins.story_schema(n, casting=True)))
    comp.compile_json_schema(json.dumps(ins.speaker_schema(True)))
    for lvl in (1, 2, 3):
        comp.compile_json_schema(json.dumps(R.ARCS_MOD._summary_schema(lvl)))
    comp.compile_json_schema(json.dumps(R.ARCS_MOD._timeline_schema(["A", "B"])))
    report["schemas"] = "ok"
    # Longest prompt fits the context (whole chapters, every book).
    longest = max(len(" ".join(c["paragraphs"]).split()) for b in books.values() for c in b)
    report["longest_chapter_words"] = longest
    rt = R.FakeRuntime()
    rt.limit = asyncio.Semaphore(INFLIGHT)

    async def go():
        await P.run_pass(ins, rt, bench_set, f"{OUT}/dry-bench.jsonl", "dry")
        with open(f"{OUT}/dry-books.jsonl", "w") as sink:
            await asyncio.gather(*(R.run_book(ins, rt, ch, sink, {}) for ch in books.values()))
    asyncio.run(go())
    rows = [json.loads(l) for l in open(f"{OUT}/dry-books.jsonl")]
    report.update(bench_ok=sum(json.loads(l)["ok"] for l in open(f"{OUT}/dry-bench.jsonl")),
                  bench=len(bench_set), chapters=len(rows), ok=sum(r["ok"] for r in rows),
                  arcs_errors=sum(bool(r.get("arcs_error")) for r in rows),
                  arcs_built=sum(len(r.get("arcs_built") or []) for r in rows),
                  calls=rt.calls, cloudflare_requests_blocked=len(R.CLOUDFLARE_BLOCKED),
                  machine_after=R.machine_report())
    good = (report["layout_flags"] == "True" and report["bench_ok"] == len(bench_set)
            and report["ok"] == report["chapters"] == sum(map(len, books.values()))
            and not report["arcs_errors"] and report["arcs_built"]
            and not report["cloudflare_requests_blocked"])
    S["dry"] = report
    P.save_summary()
    print(("DRY RUN OK " if good else "DRY RUN FAILED ") + json.dumps(report), flush=True)
    if not good:
        sys.exit(1)


if __name__ == "__main__":
    main()
