"""Kaggle GPU eval: run the insights pass with several open models.

Runs `analyse()` from the shipped copy of app/services/ai/insights.py — the
same prompts, schemas, validation, splitting and retry as production — against
each model served by vLLM. Books run in order chapter by chapter (the known
cast carries forward like D1's known_cast); books run concurrently.

Inputs (Kaggle dataset): chapters.jsonl, insights.py
Outputs (/kaggle/working/out): <model-key>.jsonl (one line per chapter),
summary.json (per-model totals), <model-key>.log (vLLM server log tail).

Env knobs: EVAL_MODELS (comma keys), EVAL_BOOKS (comma book slugs),
EVAL_MAX_CHAPTERS (per book, for smoke runs), EVAL_DEADLINE_MIN (minutes from
script start after which no new chapter starts; in-flight work finishes).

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

# ── Models ───────────────────────────────────────────────────────────────────
# key -> (HF repo, extra vllm args, Workers AI rates (neurons per M in, out) or None)
MODELS = {
    # Same weights as @cf/meta/llama-3.1-8b-instruct(-fp8-fast); ungated mirror.
    "llama31-8b": ("unsloth/Meta-Llama-3.1-8B-Instruct", [], (4119, 34868)),
    # Closest to @cf/qwen/qwen3-30b-a3b-fp8 (4-bit here, fp8 there).
    "qwen3-30b-a3b": ("Qwen/Qwen3-30B-A3B-GPTQ-Int4", [], (4625, 30475)),
    # Cheapest Workers AI model: @cf/ibm-granite/granite-4.0-h-micro.
    "granite4-micro": ("ibm-granite/granite-4.0-h-micro", [], (1542, 10158)),
    # Kaggle-backfill candidate (not on Workers AI).
    "qwen25-14b": ("Qwen/Qwen2.5-14B-Instruct-AWQ", [], None),
}
ORDER = ["llama31-8b", "qwen25-14b", "qwen3-30b-a3b", "granite4-micro"]

IN_DIR = next(iter(glob.glob("/kaggle/input/**/chapters.jsonl", recursive=True)), "chapters.jsonl")
IN_DIR = os.path.dirname(os.path.abspath(IN_DIR))
OUT = "/kaggle/working/out" if os.path.isdir("/kaggle/working") else "out"
PORT = 8000
T0 = time.time()
DEADLINE = float(os.environ.get("EVAL_DEADLINE_MIN", "0")) * 60


def past_deadline():
    return DEADLINE and time.time() - T0 > DEADLINE
MAX_LEN = 12288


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


# ── Runtime that talks to the local vLLM server ──────────────────────────────

class Runtime:
    def __init__(self, http, model):
        self.http, self.model = http, model
        self.calls = self.invalid = self.prompt_tokens = self.completion_tokens = 0
        self.latency = 0.0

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
        }
        t = time.time()
        r = await self.http.post(f"http://127.0.0.1:{PORT}/v1/chat/completions", json=body)
        self.latency += time.time() - t
        self.calls += 1
        r.raise_for_status()
        data = r.json()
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

    async def finish(rec, paragraphs, cast, story, t):
        try:
            speakers, failed = await ins.analyse_speakers(rt, paragraphs, cast, story["characters"])
            rec.update(speakers={str(k): v for k, v in sorted(speakers.items())},
                       speaker_parts_failed=failed)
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
        rec = {"book": c["book"], "chapter": c["chapter"], "chapter_title": c["chapter_title"]}
        try:
            story = await ins.analyse_story(rt, c["paragraphs"], cast)
        except Exception as e:  # keep going; failures are part of the score
            rec.update(ok=False, error=f"{type(e).__name__}: {e}"[:300],
                       seconds=round(time.time() - t, 1))
            sink.write(json.dumps(rec, ensure_ascii=False) + "\n")
            continue
        cast_groups.append(story["characters"])
        rec.update(ok=True, **story)
        if not story.get("story", True):  # front/back matter: no speaker call
            rec.update(speakers={}, seconds=round(time.time() - t, 1))
            sink.write(json.dumps(rec, ensure_ascii=False) + "\n")
            continue
        pending.append(asyncio.create_task(finish(rec, c["paragraphs"], cast, story, t)))
        print(f"  {c['book']} ch{c['chapter']} story {round(time.time() - t, 1)}s", flush=True)
    await asyncio.gather(*pending)


def start_server(repo, extra, log_path):
    import torch
    tp = max(1, torch.cuda.device_count())
    cmd = ["vllm", "serve", repo, "--port", str(PORT), "--dtype", "half",
           "--tensor-parallel-size", str(tp), "--max-model-len", str(MAX_LEN),
           "--gpu-memory-utilization", "0.90", "--max-num-seqs", "32",
           "--served-model-name", "m", *extra]
    print("+", " ".join(cmd), flush=True)
    log = open(log_path, "w")
    return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)


def wait_ready(proc, timeout=1800):
    import httpx
    t = time.time()
    while time.time() - t < timeout:
        if proc.poll() is not None:
            return False
        try:
            if httpx.get(f"http://127.0.0.1:{PORT}/health", timeout=5).status_code == 200:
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
    import httpx
    repo, extra, rates = MODELS[key]
    os.makedirs(OUT, exist_ok=True)
    log_path = f"{OUT}/{key}.log"
    proc = start_server(repo, extra, log_path)
    t0 = time.time()
    summary = {"model": key, "repo": repo}
    try:
        if not wait_ready(proc):
            summary["error"] = "server failed to start (see log)"
            return summary
        summary["load_seconds"] = round(time.time() - t0, 1)
        t1 = time.time()
        skipped = {}
        limits = httpx.Limits(max_connections=64, max_keepalive_connections=64)
        async with httpx.AsyncClient(timeout=300, limits=limits) as http:
            rt = Runtime(http, "m")
            with open(f"{OUT}/{key}.jsonl", "w", encoding="utf-8") as sink:
                await asyncio.gather(*(run_book(ins, rt, ch, sink, skipped)
                                       for ch in books.values()))
        n = sum(len(v) for v in books.values()) - sum(skipped.values())
        summary["skipped_after_deadline"] = skipped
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


def main():
    sh("nvidia-smi --query-gpu=name,memory.total --format=csv")
    try:
        import vllm  # noqa: F401
    except ImportError:
        sh("pip install -q vllm 2>&1 | tail -3")
    print(f"setup {time.time() - T0:.0f}s", flush=True)
    ins = load_insights()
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

    keys = [k for k in os.environ.get("EVAL_MODELS", ",".join(ORDER)).split(",") if k]
    results = []
    os.makedirs(OUT, exist_ok=True)
    for key in keys:
        print(f"== {key}", flush=True)
        results.append(asyncio.run(eval_model(ins, key, books)))
        print(json.dumps(results[-1]), flush=True)
        json.dump(results, open(f"{OUT}/summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
