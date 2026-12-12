"""Kaggle GPU eval: run the insights pass with several open models.

Runs `analyse()` from the shipped copy of app/services/ai/insights.py — the
same prompts, schemas, validation, splitting and retry as production — against
each model served by vLLM. Books run in order chapter by chapter (the known
cast carries forward like D1's known_cast); books run concurrently.

Inputs (Kaggle dataset): chapters.jsonl, insights.py
Outputs (/kaggle/working/out): <model-key>.jsonl (one line per chapter),
summary.json (per-model totals), <model-key>.log (vLLM server log tail).

Env knobs: EVAL_MODELS (comma keys), EVAL_BOOKS (comma book slugs),
EVAL_MAX_CHAPTERS (per book), EVAL_ANALYSIS_MIN (minutes of analysis, counted
from when the model is serving), EVAL_TOTAL_MIN (hard cap from script start;
no new chapter after it minus a drain margin), EVAL_DRY=1 (CPU dry run: prove
the offline install, the model files and the data path with a fake model),
EVAL_ARCS=1 (also build the summary pyramid and character timelines after every
chapter, as process_chapter does: the shipped arcs.py and local_d1.py over a
SQLite file, out/arcs.sqlite; needs arcs.py, local_d1.py and the sql files),
EVAL_STUDIO=0 (skip the voice studio fields that are on by default: gender and
age per character, and each attributed line's delivery, stored as "delivery").

Least GPU time: vLLM installs offline with uv from the wheels cache notebook
(built on CPU) while the weights download from Hugging Face to local disk at
the same time; vLLM then loads from local disk. Measured dead ends: reading
the weights from a Kaggle notebook-output cache (a remote FUSE mount) never
finished on GPU and took over an hour to copy on CPU. Caches are looked up at
fixed depths, never by a recursive search (walking a mount took minutes). Nothing is
downloaded here; a missing cache stops the run at once.

Speed: the story call is the only chain (its characters feed the next
chapter's cast); each chapter's speaker calls run in the background, and all
books run at once, so vLLM batches many requests.
"""
import asyncio
import glob
import json
import os
import subprocess
import sys
import time
import types

# ── No Cloudflare from an eval run ──────────────────────────────────────────
# Books come only from the attached dataset files (exported once from the
# local snapshot); production D1/R2 has request limits. Any lookup of a
# Cloudflare host fails here and is counted (CLOUDFLARE_BLOCKED).
import socket

CLOUDFLARE_HOSTS = ("cloudflare.com", "cloudflarestorage.com", "workers.dev", "pages.dev")
CLOUDFLARE_BLOCKED = []
_getaddrinfo = socket.getaddrinfo


def _guarded_getaddrinfo(host, *args, **kwargs):
    h = (host.decode() if isinstance(host, bytes) else str(host or "")).lower().rstrip(".")
    if any(h == d or h.endswith("." + d) for d in CLOUDFLARE_HOSTS):
        CLOUDFLARE_BLOCKED.append(h)
        raise OSError(f"blocked: eval runs never contact Cloudflare ({h})")
    return _getaddrinfo(host, *args, **kwargs)


socket.getaddrinfo = _guarded_getaddrinfo

# ── Models ───────────────────────────────────────────────────────────────────
# key -> (HF repo, extra vllm args, Workers AI rates (neurons per M in, out) or None)
# A model's cache notebook saves it under /kaggle/working/<key>.
MODELS = {
    # Same weights as @cf/meta/llama-3.1-8b-instruct(-fp8-fast); ungated mirror.
    "llama31-8b": ("unsloth/Meta-Llama-3.1-8B-Instruct", [], (4119, 34868)),
    # Closest to @cf/qwen/qwen3-30b-a3b-fp8 (4-bit here, fp8 there).
    "qwen3-30b-a3b": ("Qwen/Qwen3-30B-A3B-GPTQ-Int4", [], (4625, 30475)),
    # Cheapest Workers AI model: @cf/ibm-granite/granite-4.0-h-micro.
    "granite4-micro": ("ibm-granite/granite-4.0-h-micro", [], (1542, 10158)),
    # Kaggle-backfill candidate (not on Workers AI).
    "qwen25-14b": ("Qwen/Qwen2.5-14B-Instruct-AWQ", [], None),
    # Ask-the-book chat candidates (EVAL_MODE=chat): same prompts, compared.
    "qwen3-4b-it": ("Qwen/Qwen3-4B-Instruct-2507", [], None),
    "qwen3-8b-awq": ("Qwen/Qwen3-8B-AWQ", [], None),
    "qwen3-14b-awq": ("Qwen/Qwen3-14B-AWQ", [], None),
}
# EVAL_MODE=chat: answer chat_prompts.jsonl ({id, system, messages, max_tokens},
# built locally by scripts/ai_eval/ask_export_prompts.py) with each model.
MODE = os.environ.get("EVAL_MODE", "analysis")
ORDER = ["llama31-8b", "qwen25-14b", "qwen3-30b-a3b", "granite4-micro"]

INPUT = os.environ.get("EVAL_INPUT_ROOT", "/kaggle/input")


def find_input(rel):
    """`rel` under an attached input, 1 to 4 folders deep (Kaggle mounts at
    /kaggle/input/<slug> or /kaggle/input/<kind>/<user>/<slug>). No recursion."""
    for depth in range(1, 5):
        hits = sorted(glob.glob(os.path.join(INPUT, *["*"] * depth, rel)))
        if hits:
            return hits[0]
    return None


IN_DIR = os.path.dirname(os.path.abspath(find_input("chapters.jsonl") or "chapters.jsonl"))
OUT = os.environ.get("EVAL_OUT") or ("/kaggle/working/out" if os.path.isdir("/kaggle/working") else "out")
PORT = 8000
T0 = time.time()
ANALYSIS = float(os.environ.get("EVAL_ANALYSIS_MIN", "0")) * 60
TOTAL = float(os.environ.get("EVAL_TOTAL_MIN", "0")) * 60
DRAIN = 240  # in-flight speaker calls, server shutdown, output save
DRY = os.environ.get("EVAL_DRY") == "1"
STOP_AT = None  # set once the model serves


def hard_stop_at():
    return T0 + TOTAL - DRAIN if TOTAL else None


def past_deadline():
    limits = [t for t in (STOP_AT, hard_stop_at()) if t]
    return bool(limits) and time.time() > min(limits)


MAX_LEN = 12288


def find_cache(marker):
    hit = find_input(marker)
    return os.path.dirname(hit) if hit else None


def wheels_dir():
    return find_cache("wheels/CACHE_INFO.json")


def model_dir(key):
    return find_cache(f"{key}/CACHE_INFO.json")


def sh(cmd):
    print("+", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


# ── Load production insights.py with tiny stand-ins for its imports ──────────

class InvalidOutput(Exception):
    pass


class PermanentJobError(Exception):
    pass


def load_insights():
    for name in ("app", "app.services", "app.services.ai"):
        sys.modules.setdefault(name, types.ModuleType(name))
    jobs = types.ModuleType("app.services.ai.jobs")
    jobs.AIRuntime = object
    jobs.Job = object
    jobs.PermanentJobError = PermanentJobError
    prov = types.ModuleType("app.services.ai.provider")
    prov.InvalidOutput = InvalidOutput
    sys.modules["app.services.ai.jobs"] = jobs
    sys.modules["app.services.ai.provider"] = prov
    src = open(os.path.join(IN_DIR, "insights.py"), encoding="utf-8").read()
    mod = types.ModuleType("insights")
    exec(compile(src, "insights.py", "exec"), mod.__dict__)
    return mod


# ── Story arcs (EVAL_ARCS=1) ──────────────────────────────────────────────────
ARCS = os.environ.get("EVAL_ARCS") == "1"
# Voice studio fields (gender/age, per-line delivery): on unless EVAL_STUDIO=0.
STUDIO = os.environ.get("EVAL_STUDIO", "1") == "1"
ARCS_MOD = ARCS_DB = None


def load_arcs(ins, path):
    """arcs.py and local_d1.py as shipped, over a SQLite file at `path` with the
    app's schema (the sql files sit next to them in the dataset)."""
    global ARCS_MOD, ARCS_DB
    import pathlib
    try:
        import structlog  # noqa: F401
    except ImportError:
        log = types.ModuleType("structlog")

        class _Quiet:
            def __getattr__(self, _name):
                return lambda *a, **k: None
        log.get_logger = lambda *a, **k: _Quiet()
        sys.modules["structlog"] = log
    sys.modules["app.services.ai.insights"] = ins
    mods = {}
    for name in ("local_d1", "arcs"):
        mod = types.ModuleType(name)
        sys.modules[name] = mod
        mod.__file__ = os.path.join(IN_DIR, f"{name}.py")
        src = open(mod.__file__, encoding="utf-8").read()
        exec(compile(src, mod.__file__, "exec"), mod.__dict__)
        mods[name] = mod
        if name == "local_d1":
            mod.SQL_DIR = pathlib.Path(IN_DIR)
    if os.path.exists(path):
        os.remove(path)
    ARCS_DB = mods["local_d1"].LocalD1Client(path)
    ARCS_MOD = mods["arcs"]


async def arcs_add_book(chapters):
    for c in chapters:
        words = c.get("word_count") or sum(len(p.split()) for p in c["paragraphs"])
        await ARCS_DB.execute(
            "INSERT OR REPLACE INTO chapters (id, novel_id, chapter_number, title, "
            "r2_content_path, word_count) VALUES (?, ?, ?, ?, '', ?)",
            [f"{c['book']}_ch_{c['chapter']}", c["book"], c["chapter"], c["chapter_title"], words])


async def arcs_after_chapter(ins, rt, c, story):
    """Store the chapter's insights, then arcs.build_ready, as process_chapter
    does. Returns what was built."""
    await ARCS_DB.execute(
        "INSERT OR REPLACE INTO chapter_insights (novel_id, chapter_number, summary, "
        "sections, characters, speakers, mood_tags, is_story, model, prompt_version) "
        "VALUES (?, ?, ?, ?, ?, '{}', ?, ?, ?, ?)",
        [c["book"], c["chapter"], story.get("summary") or "",
         json.dumps(story.get("sections") or [], ensure_ascii=False),
         json.dumps(story.get("characters") or [], ensure_ascii=False),
         json.dumps(story.get("mood_tags") or []), int(story.get("story", True) is not False),
         rt.provider.model, getattr(ins, "PROMPT_VERSION", None)])
    return await ARCS_MOD.build_ready(rt, c["book"], c["chapter"])


# ── Runtime that talks to the local vLLM server ──────────────────────────────

class Runtime:
    def __init__(self, http, model, port=None, extra=None, on_response=None, limit=None):
        self.http, self.model = http, model
        # limit: asyncio.Semaphore capping requests in flight, so none waits
        # in vLLM's queue long enough to hit the client timeout.
        self.limit = limit
        # prune_eval.py: one server per GPU (port), request extras such as
        # vLLM's priority, and a hook that sees every raw response.
        self.port, self.extra, self.on_response = port or PORT, extra or {}, on_response
        self.calls = self.invalid = self.prompt_tokens = self.completion_tokens = 0
        self.latency = 0.0
        # What arcs.py reads from AIRuntime (EVAL_ARCS=1).
        self.d1 = self.ai_db = ARCS_DB
        self.provider = types.SimpleNamespace(model=os.environ.get("EVAL_MODEL_LABEL", model))

    async def complete(self, system, user, schema, max_tokens):
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "max_tokens": max_tokens,
            "temperature": 0.2,
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": "out", "schema": schema}},
            # Qwen3: answer directly, no <think> block. Other templates ignore it.
            "chat_template_kwargs": {"enable_thinking": False},
            **self.extra,
        }
        t = time.time()
        import httpx
        try:
            if self.limit:
                async with self.limit:
                    t = time.time()
                    r = await self.http.post(f"http://127.0.0.1:{self.port}/v1/chat/completions",
                                             json=body)
            else:
                r = await self.http.post(f"http://127.0.0.1:{self.port}/v1/chat/completions", json=body)
        except httpx.TimeoutException as e:
            # Retried once by insights._call_validated, like invalid output.
            self.calls += 1
            self.timeouts = getattr(self, "timeouts", 0) + 1
            raise InvalidOutput("request timed out") from e
        self.latency += time.time() - t
        self.calls += 1
        r.raise_for_status()
        data = r.json()
        if self.on_response:
            self.on_response(data)
        u = data.get("usage") or {}
        self.prompt_tokens += u.get("prompt_tokens", 0)
        self.completion_tokens += u.get("completion_tokens", 0)
        text = (data["choices"][0]["message"].get("content") or "").strip()
        if text.startswith("```"):
            text = text.strip("`").removeprefix("json").strip()
        try:
            out = json.loads(text)
        except ValueError as e:
            self.invalid += 1
            raise InvalidOutput(f"not JSON: {text[:80]!r}") from e
        if not isinstance(out, dict):
            self.invalid += 1
            raise InvalidOutput("not an object")
        return out


async def run_book(ins, rt, chapters, sink, skipped):
    cast_groups = []
    pending = []
    if ARCS:
        await arcs_add_book(chapters)

    async def finish(rec, paragraphs, cast, story, t):
        try:
            delivery = {} if STUDIO else None
            extra = {"delivery": delivery} if STUDIO else {}
            speakers, failed = await ins.analyse_speakers(rt, paragraphs, cast, story["characters"],
                                                          **extra)
            rec.update(speakers={str(k): v for k, v in sorted(speakers.items())},
                       speaker_parts_failed=failed)
            if STUDIO:
                rec["delivery"] = {str(k): v for k, v in sorted(delivery.items())}
        except Exception as e:
            rec.update(speakers={}, speaker_error=f"{type(e).__name__}: {e}"[:300])
        rec["seconds"] = round(time.time() - t, 1)
        sink.write(json.dumps(rec, ensure_ascii=False) + "\n")
        sink.flush()

    for c in chapters:
        if past_deadline():
            skipped[c["book"]] = skipped.get(c["book"], 0) + 1
            continue
        cast = ins.merge_characters(cast_groups)
        t = time.time()
        rec = {"book": c["book"], "chapter": c["chapter"], "chapter_title": c["chapter_title"],
               "prompt_version": getattr(ins, "PROMPT_VERSION", None)}
        try:
            # Wholly italic paragraphs labelled, as process_chapter does.
            mark = getattr(ins, "with_italic_marks", lambda p, _i: p)
            c["paragraphs"] = mark(c["paragraphs"], c.get("italic"))
            story = await ins.analyse_story(rt, c["paragraphs"], cast,
                                            **({"casting": True} if STUDIO else {}))
        except Exception as e:  # keep going; failures are part of the score
            rec.update(ok=False, error=f"{type(e).__name__}: {e}"[:300],
                       seconds=round(time.time() - t, 1))
            sink.write(json.dumps(rec, ensure_ascii=False) + "\n")
            continue
        cast_groups.append(story["characters"])
        rec.update(ok=True, **story)
        if ARCS:
            ta = time.time()
            try:
                rec["arcs_built"] = await arcs_after_chapter(ins, rt, c, story)
            except Exception as e:  # noqa: BLE001  (the chapter itself is kept)
                rec["arcs_error"] = f"{type(e).__name__}: {e}"[:300]
            rec["arcs_seconds"] = round(time.time() - ta, 1)
        if not story.get("story", True):  # front/back matter: no speaker call
            rec.update(speakers={}, seconds=round(time.time() - t, 1))
            sink.write(json.dumps(rec, ensure_ascii=False) + "\n")
            continue
        pending.append(asyncio.create_task(finish(rec, c["paragraphs"], cast, story, t)))
        print(f"  {c['book']} ch{c['chapter']} story {round(time.time() - t, 1)}s", flush=True)
    await asyncio.gather(*pending)


def start_server(path, extra, log_path, port=None, gpus=None, mem="0.90", env_extra=None,
                 tp=None, seqs=32):
    """All GPUs (tensor parallel), or only `gpus` (e.g. "1") on `port`.
    tp=1 with --pipeline-parallel-size 2 in `extra` splits by layers instead."""
    import torch
    if tp is None:
        tp = len(gpus.split(",")) if gpus else max(1, torch.cuda.device_count())
    cmd = ["vllm", "serve", path, "--port", str(port or PORT), "--dtype", "half",
           "--tensor-parallel-size", str(tp), "--max-model-len", str(MAX_LEN),
           "--gpu-memory-utilization", mem, "--max-num-seqs", str(seqs),
           "--served-model-name", "m", *extra]
    print("+", " ".join(cmd), flush=True)
    log = open(log_path, "w")
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", **(env_extra or {})}
    if gpus:
        env["CUDA_VISIBLE_DEVICES"] = gpus
    return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)


def wait_ready(proc, timeout=1800, port=None):
    import httpx
    t = time.time()
    if hard_stop_at():
        timeout = min(timeout, hard_stop_at() - t)
    while time.time() - t < timeout:
        if proc.poll() is not None:
            return False
        try:
            if httpx.get(f"http://127.0.0.1:{port or PORT}/health", timeout=5).status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(10)
    return False


def stop_server(proc):
    proc.terminate()
    try:
        proc.wait(60)
    except subprocess.TimeoutExpired:
        proc.kill()
    time.sleep(10)


async def eval_model(ins, key, books):
    global STOP_AT
    import httpx
    repo, extra, rates = MODELS[key]
    os.makedirs(OUT, exist_ok=True)
    log_path = f"{OUT}/{key}.log"
    proc = start_server(STAGED[key]["path"], extra, log_path)
    t0 = time.time()
    summary = {"model": key, "repo": repo, "staged": STAGED[key]}
    try:
        if not wait_ready(proc):
            summary["error"] = "server failed to start in time (see log)"
            return summary
        summary["load_seconds"] = round(time.time() - t0, 1)
        if ANALYSIS:
            STOP_AT = time.time() + ANALYSIS
        t1 = time.time()
        skipped = {}
        limits = httpx.Limits(max_connections=64, max_keepalive_connections=64)
        async with httpx.AsyncClient(timeout=600, limits=limits) as http:
            rt = Runtime(http, "m")
            # Firm end: one minute before the total cap, abandon whatever is
            # still in flight (counted as cut) so the session ends on time.
            limit = (T0 + TOTAL - 60 - time.time()) if TOTAL else None
            with open(f"{OUT}/{key}.jsonl", "w", encoding="utf-8") as sink:
                work = asyncio.gather(*(run_book(ins, rt, ch, sink, skipped)
                                        for ch in books.values()))
                try:
                    await asyncio.wait_for(work, timeout=limit)
                except asyncio.TimeoutError:
                    summary["cut_at_hard_stop"] = True
        n = sum(1 for _ in open(f"{OUT}/{key}.jsonl", encoding="utf-8"))
        summary["skipped_after_deadline"] = skipped
        summary["timeouts"] = getattr(rt, "timeouts", 0)
        summary.update(
            chapters=n, run_seconds=round(time.time() - t1, 1),
            calls=rt.calls, invalid_json=rt.invalid,
            prompt_tokens=rt.prompt_tokens, completion_tokens=rt.completion_tokens,
        )
        if rates:
            neurons = (rt.prompt_tokens * rates[0] + rt.completion_tokens * rates[1]) / 1e6
            summary["workers_ai_neurons"] = round(neurons)
            summary["workers_ai_neurons_per_chapter"] = round(neurons / max(1, n), 1)
        return summary
    except Exception as e:
        summary["error"] = f"{type(e).__name__}: {e}"[:300]
        return summary
    finally:
        stop_server(proc)
        # Keep only the tail of the server log.
        lines = open(log_path, errors="replace").read().splitlines()
        open(log_path, "w").write("\n".join(lines[-200:]))


async def chat_model(key, prompts):
    """Answer every prompt with one model (served like the analysis)."""
    import httpx
    repo = MODELS[key][0]
    log_path = f"{OUT}/{key}.log"
    proc = start_server(STAGED[key]["path"], MODELS[key][1], log_path)
    t0 = time.time()
    summary = {"model": key, "repo": repo, "staged": STAGED[key]}
    try:
        if not wait_ready(proc):
            summary["error"] = "server failed to start in time (see log)"
            return summary
        summary["load_seconds"] = round(time.time() - t0, 1)
        t1 = time.time()
        async with httpx.AsyncClient(timeout=300) as http:
            async def one(pr):
                body = {"model": "m", "temperature": 0.1, "max_tokens": pr.get("max_tokens", 350),
                        "messages": [{"role": "system", "content": pr["system"]}, *pr["messages"]],
                        "chat_template_kwargs": {"enable_thinking": False}}
                t = time.time()
                try:
                    r = await http.post(f"http://127.0.0.1:{PORT}/v1/chat/completions", json=body)
                    r.raise_for_status()
                    d = r.json()
                    c = d["choices"][0]
                    return {"id": pr["id"], "answer": (c["message"].get("content") or "").strip(),
                            "finish": c.get("finish_reason"), "usage": d.get("usage"),
                            "seconds": round(time.time() - t, 1)}
                except Exception as e:  # noqa: BLE001
                    return {"id": pr["id"], "error": f"{type(e).__name__}: {e}"[:300]}
            limit = (T0 + TOTAL - 60 - time.time()) if TOTAL else None
            try:
                out = await asyncio.wait_for(asyncio.gather(*(one(p) for p in prompts)), timeout=limit)
            except asyncio.TimeoutError:
                out, summary["cut_at_hard_stop"] = [], True
        with open(f"{OUT}/{key}.chat.jsonl", "w", encoding="utf-8") as f:
            for o in out:
                f.write(json.dumps(o, ensure_ascii=False) + "\n")
        summary.update(answers=len(out), errors=sum("error" in o for o in out),
                       run_seconds=round(time.time() - t1, 1))
        return summary
    except Exception as e:
        summary["error"] = f"{type(e).__name__}: {e}"[:300]
        return summary
    finally:
        stop_server(proc)
        lines = open(log_path, errors="replace").read().splitlines()
        open(log_path, "w").write("\n".join(lines[-200:]))


class FakeRuntime(Runtime):
    """Dry run: answers like a model, instantly, so the data path is exercised."""

    def __init__(self):
        super().__init__(None, "fake")

    async def complete(self, system, user, schema, max_tokens):
        import re
        self.calls += 1
        props = schema["properties"]
        if "speakers" in props:
            idx = [int(m) for m in re.findall(r"^\[(\d+)\]", user, re.M)]
            return {"speakers": [{"p": i, "name": "Holmes"} for i in idx]}
        if "characters" in props and "change" in props["characters"]["items"]["properties"]:
            names = props["characters"]["items"]["properties"]["name"]["enum"]
            return {"characters": [{"name": n, "change": f"{n} changed."} for n in names]}
        if "characters" in props:
            n = len(re.findall(r"^\[Section \d+\]$", user, re.M))
            # The chapter's most frequent capitalised word: a name the
            # spoiler guard keeps, with a grounded fact (timelines need one).
            caps = re.findall(r"(?<=[a-z,;] )([A-Z][a-z]{3,})", user)
            name = max(set(caps), key=caps.count) if caps else "Holmes"
            return {"summary": "Something happened.", "mood_tags": ["night"], "story": True,
                    "characters": [{"name": name, "aliases": [], "role": "someone",
                                    "facts": [f"{name} did something"]}],
                    "sections": [f"Section {k} happened." for k in range(1, n + 1)]}
        return {"summary": "Combined."}


# Modal (modal_eval.py): vLLM is in the image and the weights are on a volume
# downloaded by a CPU function, so the GPU only loads and runs.
PREINSTALLED = os.environ.get("EVAL_PREINSTALLED") == "1"
STAGED_ROOT = os.environ.get("EVAL_STAGED_ROOT")


def check_caches(keys):
    """Stop at once (seconds, not minutes) if anything would need a download."""
    if PREINSTALLED:
        return None
    wd = wheels_dir()
    problems = []
    if wd is None:
        problems.append("vLLM wheels cache not attached")
    else:
        info = json.load(open(os.path.join(wd, "CACHE_INFO.json")))
        here = f"{sys.version_info.major}.{sys.version_info.minor}"
        if info["python"] != here:
            problems.append(f"vLLM cache built for Python {info['python']}, this is {here}")
    if problems:
        print("STOP: " + "; ".join(problems), flush=True)
        sys.exit(1)
    return wd


IMAGE_TORCH = None
LOCAL_MODELS = os.environ.get("EVAL_LOCAL_MODELS", "/tmp/models")
STAGED = {}  # key -> {"path", "seconds", "gb", "error"}


def _copy_file_parallel(src, dst, threads=16, chunk=64 << 20):
    """Sequential ranged reads in parallel: fast on FUSE, unlike random reads."""
    from concurrent.futures import ThreadPoolExecutor
    size = os.path.getsize(src)
    fin = os.open(src, os.O_RDONLY)
    fout = os.open(dst, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    os.ftruncate(fout, size)

    def part(off):
        n = min(chunk, size - off)
        while n:
            buf = os.pread(fin, n, off)
            if not buf:
                raise IOError(f"short read at {off} in {src}")
            os.pwrite(fout, buf, off)
            off += len(buf)
            n -= len(buf)

    try:
        with ThreadPoolExecutor(threads) as pool:
            list(pool.map(part, range(0, size, chunk)))
    finally:
        os.close(fin)
        os.close(fout)
    return size


def stage_model(key):
    """Download a model from Hugging Face to local disk; timing in STAGED[key]."""
    t = time.time()
    if STAGED_ROOT:
        path = os.path.join(STAGED_ROOT, key)
        if os.path.exists(os.path.join(path, "config.json")):
            STAGED[key] = {"path": path, "seconds": 0, "on_volume": True}
        else:
            STAGED[key] = {"error": f"{key} not on the volume (run the download step)", "seconds": 0}
        print(f"staged {key}: {json.dumps(STAGED[key])}", flush=True)
        return
    repo, dst = MODELS[key][0], os.path.join(LOCAL_MODELS, key)
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")  # xet CDN gave 429/500s (PersonaVoice)
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    try:
        from huggingface_hub import snapshot_download
        for attempt in range(1, 5):
            try:
                snapshot_download(repo, local_dir=dst, max_workers=8)
                break
            except Exception as e:  # rate limit / server error: wait and resume
                print(f"download {key} attempt {attempt}: {type(e).__name__}: {e}", flush=True)
                if attempt == 4:
                    raise
                time.sleep(15 * attempt)
        total = sum(os.path.getsize(os.path.join(r, f))
                    for r, _, fs in os.walk(dst) for f in fs if ".cache" not in r)
        secs = time.time() - t
        STAGED[key] = {"path": dst, "seconds": round(secs), "gb": round(total / 1e9, 2),
                       "gb_per_s": round(total / 1e9 / max(secs, 0.001), 2)}
    except Exception as e:
        STAGED[key] = {"error": f"{type(e).__name__}: {e}"[:300], "seconds": round(time.time() - t)}
    print(f"staged {key}: {json.dumps(STAGED[key])}", flush=True)


def machine_report():
    import shutil
    free = {p: round(shutil.disk_usage(p).free / 1e9, 1)
            for p in ("/tmp", "/kaggle/working") if os.path.isdir(p)}
    mem = {}
    if os.path.exists("/proc/meminfo"):
        for line in open("/proc/meminfo"):
            k, v = line.split(":")
            if k in ("MemTotal", "MemAvailable"):
                mem[k] = round(int(v.split()[0]) / 1e6, 1)
    return {"disk_free_gb": free, "ram_gb": mem}


def install_offline(wd):
    """uv, then vLLM, from the attached wheels only. Returns seconds taken."""
    global IMAGE_TORCH
    r = subprocess.run([sys.executable, "-c", "import torch; print(torch.__version__)"],
                       capture_output=True, text=True)
    IMAGE_TORCH = r.stdout.strip() or "none"
    print(f"image torch {IMAGE_TORCH}", flush=True)
    t = time.time()
    sh(f"pip install -q --no-index --find-links {wd} uv")
    sh(f"uv pip install --system --quiet --no-index --find-links {wd} vllm==0.34.0 2>&1 | tail -3")
    return round(time.time() - t)


def main():
    keys = [k for k in os.environ.get("EVAL_MODELS", ",".join(ORDER)).split(",") if k]
    wd = check_caches(keys)
    import threading
    print("machine " + json.dumps(machine_report()), flush=True)
    # Download weights while vLLM installs (network vs CPU/disk bound).
    stagers = [threading.Thread(target=stage_model, args=(k,)) for k in keys]
    for th in stagers:
        th.start()
    if not DRY:
        sh("nvidia-smi --query-gpu=name,memory.total --format=csv")
    install_seconds = 0 if PREINSTALLED else install_offline(wd)
    for th in stagers:
        th.join()
    bad = [k for k in keys if "error" in STAGED.get(k, {"error": "missing"})]
    if bad:
        print("STOP: staging failed for " + ", ".join(bad), flush=True)
        sys.exit(1)
    print(f"setup {time.time() - T0:.0f}s (install {install_seconds}s)", flush=True)
    if MODE == "chat":
        prompts = [json.loads(l) for l in open(os.path.join(IN_DIR, "chat_prompts.jsonl"),
                                               encoding="utf-8")]
        os.makedirs(OUT, exist_ok=True)
        if DRY:
            dry_run_chat(keys, prompts, install_seconds)
            return
        results = []
        for key in keys:
            print(f"== chat {key}", flush=True)
            results.append(asyncio.run(chat_model(key, prompts)))
            print(json.dumps(results[-1]), flush=True)
            json.dump(results, open(f"{OUT}/summary.json", "w"), indent=1)
        return
    ins = load_insights()
    if ARCS:
        os.makedirs(OUT, exist_ok=True)
        load_arcs(ins, f"{OUT}/arcs.sqlite")
    rows = [json.loads(l) for l in open(os.path.join(IN_DIR, "chapters.jsonl"), encoding="utf-8")]
    want_books = [b for b in os.environ.get("EVAL_BOOKS", "").split(",") if b]
    cap = int(os.environ.get("EVAL_MAX_CHAPTERS", "0"))
    books = {}
    for r in rows:
        if want_books and r["book"] not in want_books:
            continue
        books.setdefault(r["book"], []).append(r)
    for b in books:
        books[b].sort(key=lambda r: r["chapter"])
        if cap:
            books[b] = books[b][:cap]
    print({b: len(v) for b, v in books.items()}, flush=True)
    os.makedirs(OUT, exist_ok=True)

    if DRY:
        dry_run(ins, keys, books, install_seconds)
        return

    results = []
    for key in keys:
        print(f"== {key}", flush=True)
        results.append(asyncio.run(eval_model(ins, key, books)))
        print(json.dumps(results[-1]), flush=True)
        json.dump(results, open(f"{OUT}/summary.json", "w"), indent=1)


def dry_run_chat(keys, prompts, install_seconds):
    """Chat mode dry run: install, imports, every model staged, and each
    model's chat template renders every prompt with thinking off."""
    import vllm
    from transformers import AutoTokenizer
    report = {"vllm": vllm.__version__, "install_seconds": install_seconds,
              "prompts": len(prompts), "setup_seconds": round(time.time() - T0)}
    for k in keys:
        tok = AutoTokenizer.from_pretrained(STAGED[k]["path"], local_files_only=True)
        longest = 0
        for pr in prompts:
            msgs = [{"role": "system", "content": pr["system"]}, *pr["messages"]]
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False)
            longest = max(longest, len(tok(text)["input_ids"]))
        report[k] = {"staged": STAGED[k], "longest_prompt_tokens": longest}
        if longest + 400 > MAX_LEN:
            print("DRY RUN FAILED " + json.dumps(report), flush=True)
            sys.exit(1)
    print("DRY RUN OK " + json.dumps(report), flush=True)


def dry_run(ins, keys, books, install_seconds):
    """Everything the GPU run does except serving the model."""
    t = time.time()
    import torch
    import vllm
    from transformers import AutoConfig, AutoTokenizer
    import_seconds = round(time.time() - t)
    t = time.time()
    # `vllm --version` needs a GPU to infer the device; on CPU check the CLI
    # entry point imports instead.
    cli = subprocess.run([sys.executable, "-c", "from vllm.entrypoints.cli.main import main"],
                         capture_output=True, text=True, timeout=300)
    report = {"vllm": vllm.__version__, "torch": torch.__version__,
              "install_seconds": install_seconds, "import_seconds": import_seconds,
              "cli_seconds": round(time.time() - t), "setup_seconds": round(time.time() - T0),
              "vllm_cli": "ok" if cli.returncode == 0 else cli.stderr.strip()[-200:],
              "image_torch_before_install": IMAGE_TORCH}
    if cli.returncode or vllm.__version__ != "0.34.0":
        print("DRY RUN FAILED " + json.dumps(report), flush=True)
        sys.exit(1)
    report["machine_after"] = machine_report()
    for k in keys:
        d = STAGED[k]["path"]
        report[f"staged_{k}"] = STAGED[k]
        AutoConfig.from_pretrained(d, local_files_only=True)
        tok = AutoTokenizer.from_pretrained(d, local_files_only=True)
        weights = glob.glob(os.path.join(d, "*.safetensors"))
        report[k] = {"dir": d, "safetensors": len(weights),
                     "chat_template": bool(tok.chat_template)}
        # vLLM compiles response_format json_schema with xgrammar: prove every
        # analysis schema (length limits included) compiles, on CPU.
        try:
            import xgrammar as xgr
            compiler = xgr.GrammarCompiler(xgr.TokenizerInfo.from_huggingface(tok))
            for name in ("STORY_SCHEMA", "SPEAKER_SCHEMA", "SUMMARY_SCHEMA"):
                compiler.compile_json_schema(json.dumps(getattr(ins, name)))
            if hasattr(ins, "story_schema"):   # per-part section caps, 0 included
                for n in (0, 3):
                    compiler.compile_json_schema(json.dumps(ins.story_schema(n)))
            if STUDIO:
                compiler.compile_json_schema(json.dumps(ins.speaker_schema(True)))
                for n in (0, 3):
                    compiler.compile_json_schema(json.dumps(ins.story_schema(n, casting=True)))
            if ARCS:
                for lvl in (1, 2, 3):
                    compiler.compile_json_schema(json.dumps(ARCS_MOD._summary_schema(lvl)))
                compiler.compile_json_schema(json.dumps(ARCS_MOD._timeline_schema(["A", "B"])))
            report[k]["schemas_compile"] = "ok"
        except Exception as e:  # noqa: BLE001
            report[k]["schemas_compile"] = f"{type(e).__name__}: {e}"[:300]
            print("DRY RUN FAILED " + json.dumps(report), flush=True)
            sys.exit(1)
    rt = FakeRuntime()
    # With arcs, whole books, so blocks, arcs and timelines get built.
    small = books if ARCS else {b: v[:2] for b, v in books.items()}
    skipped = {}
    with open(f"{OUT}/dry.jsonl", "w", encoding="utf-8") as sink:
        async def go():
            await asyncio.gather(*(run_book(ins, rt, ch, sink, skipped) for ch in small.values()))
        asyncio.run(go())
    done = [json.loads(l) for l in open(f"{OUT}/dry.jsonl", encoding="utf-8")]
    report.update(chapters=len(done), ok=sum(r["ok"] for r in done), calls=rt.calls)
    if ARCS:
        report["arcs_errors"] = [r["arcs_error"] for r in done if r.get("arcs_error")][:3]
        report["arcs_built"] = sum(len(r.get("arcs_built") or []) for r in done)
        report["timeline_lines"] = ARCS_DB.rows("SELECT count(*) n FROM character_timeline")[0]["n"]
        if report["arcs_errors"] or not report["arcs_built"] or not report["timeline_lines"]:
            print("DRY RUN FAILED " + json.dumps(report), flush=True)
            sys.exit(1)
    print("DRY RUN OK " + json.dumps(report), flush=True)
    json.dump(report, open(f"{OUT}/dry_report.json", "w"), indent=1)


if __name__ == "__main__":
    main()
