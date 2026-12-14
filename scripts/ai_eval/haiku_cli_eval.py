"""Run the production insights pass through the Claude CLI (Haiku) on local chapters.

--lean runs the Haiku-only lean mode instead (haiku_lean.py); each piece can be
switched off: --no-session --no-big --no-prompt-json --no-compact
--no-effort-low --no-pack; --threads, --prev-summary and --think switch one on.
--first/--last pick a chapter range of the book.

Same prompts, schemas and validation as the Kaggle runs (run_eval.run_book +
insights.py from the eval dataset), so the output lines up with the Qwen
results for the same chapters. Books come from the local dataset files only.

    python3 scripts/ai_eval/haiku_cli_eval.py --book pride-and-prejudice \
        [--model haiku] [--chapters downloads/ai_eval/qwen4ar/input/ds/chapters.jsonl] \
        [--out downloads/ai_eval/haiku-cli] [--concurrency 3]
"""
import argparse
import asyncio
import json
import os
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
DS = os.path.join(HERE, "..", "..", "downloads", "ai_eval", "qwen4ar", "input", "ds")


class CLIRuntime:
    """insights.py's runtime interface (complete) backed by `claude -p`."""

    def __init__(self, model, concurrency, invalid_exc):
        self.model, self.invalid_exc = model, invalid_exc
        self.limit = asyncio.Semaphore(concurrency)
        self.cwd = tempfile.mkdtemp(prefix="haiku_cli_eval_")
        self.calls = self.invalid = self.prompt_tokens = self.completion_tokens = 0
        self.split = {"input": 0, "cache_read": 0, "cache_write": 0, "output": 0}
        self.cost = self.latency = 0.0
        self.d1 = self.ai_db = None

    async def complete(self, system, user, schema, max_tokens):
        env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
        cmd = ["claude", "-p", "--model", self.model, "--system-prompt", system, "--tools", "",
               "--strict-mcp-config", "--no-session-persistence", "--setting-sources", "",
               "--output-format", "json", "--json-schema", json.dumps(schema)]
        async with self.limit:
            t = time.time()
            proc = await asyncio.create_subprocess_exec(
                *cmd, cwd=self.cwd, env=env, stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
            try:
                out, err = await asyncio.wait_for(proc.communicate(user.encode()), timeout=300)
            except asyncio.TimeoutError as e:
                proc.kill()
                self.calls += 1
                raise self.invalid_exc("claude CLI timed out") from e
            self.latency += time.time() - t
        self.calls += 1
        try:
            data = json.loads(out)
        except ValueError as e:
            raise RuntimeError(f"claude CLI: {err.decode()[:200] or out[:200]!r}") from e
        if data.get("is_error"):
            raise RuntimeError(f"claude CLI: {str(data.get('result'))[:200]}")
        self.cost += float(data.get("total_cost_usd") or 0)
        for m in (data.get("modelUsage") or {}).values():
            self.prompt_tokens += int(m.get("inputTokens", 0)) + int(m.get("cacheReadInputTokens", 0)) \
                + int(m.get("cacheCreationInputTokens", 0))
            self.completion_tokens += int(m.get("outputTokens", 0))
            add_split(self.split, m)
        out = data.get("structured_output")
        if not isinstance(out, dict):
            self.invalid += 1
            raise self.invalid_exc(f"no structured output: {str(data.get('result'))[:80]!r}")
        return out


def add_split(split, m):
    split["input"] += int(m.get("inputTokens", 0))
    split["cache_read"] += int(m.get("cacheReadInputTokens", 0))
    split["cache_write"] += int(m.get("cacheCreationInputTokens", 0))
    split["output"] += int(m.get("outputTokens", 0))


class LeanCLI(CLIRuntime):
    """haiku_lean's runtime: turn() with optional session, effort and schema."""

    def __init__(self, model, concurrency, invalid_exc, env_extra=None):
        super().__init__(model, concurrency, invalid_exc)
        self.env_extra = env_extra or {}
        self.env_first, self.env_resume = {}, {}
        self.keep_replies = os.environ.get("LEAN_KEEP_REPLIES")
        self.log = []   # one entry per CLI call: tag, tokens, cost, seconds (this turn only)
        self.last = {}  # session -> its cumulative usage after the latest turn

    async def turn(self, system, user, session=None, resume=False, schema=None, effort=None,
                   tag=""):
        env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
        env.update(self.env_extra)
        env.update(self.env_resume if resume else self.env_first)
        cmd = ["claude", "-p", "--model", self.model, "--system-prompt", system, "--tools", "",
               "--strict-mcp-config", "--setting-sources", "", "--output-format", "json"]
        if session:
            cmd += ["--resume", session] if resume else ["--session-id", session]
        else:
            cmd += ["--no-session-persistence"]
        if effort:
            cmd += ["--effort", effort]
        if schema is not None:
            cmd += ["--json-schema", json.dumps(schema)]
        async with self.limit:
            t = time.time()
            proc = await asyncio.create_subprocess_exec(
                *cmd, cwd=self.cwd, env=env, stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
            try:
                out, err = await asyncio.wait_for(proc.communicate(user.encode()), timeout=600)
            except asyncio.TimeoutError as e:
                proc.kill()
                self.calls += 1
                raise self.invalid_exc("claude CLI timed out") from e
            secs = time.time() - t
            self.latency += secs
        self.calls += 1
        try:
            data = json.loads(out)
        except ValueError as e:
            raise RuntimeError(f"claude CLI: {err.decode()[:200] or out[:200]!r}") from e
        if data.get("is_error"):
            raise RuntimeError(f"claude CLI: {str(data.get('result'))[:200]}")
        if data.get("stop_reason") == "refusal":   # a declined reply: fail this turn clearly
            raise RuntimeError(f"REFUSED by the model: {str(data.get('stop_details'))[:150]}")
        import haiku_lean as L
        cum = {"cost": float(data.get("total_cost_usd") or 0), "input": 0, "cache_read": 0,
               "cache_write": 0, "output": 0}
        for m in (data.get("modelUsage") or {}).values():
            add_split(cum, m)
        # On --resume the CLI reports the session's running totals: keep this turn's share.
        d = L.usage_delta(self.last.get(session) if resume else None, cum)
        if session:
            self.last[session] = cum
        self.cost += d["cost"]
        self.prompt_tokens += d["input"] + d["cache_read"] + d["cache_write"]
        self.completion_tokens += d["output"]
        for k in self.split:
            self.split[k] += d[k]
        self.log.append({"tag": tag, "session": session, "resume": resume, "delta": True,
                         "seconds": round(secs, 1), **d, "turns": data.get("num_turns"),
                         "thinking_raw": ((data.get("usage") or {}).get("output_tokens_details")
                                          or {}).get("thinking_tokens"),
                         "stop_reason": data.get("stop_reason"),
                         "reply_chars": len(data.get("result") or "")})
        if self.keep_replies:   # raw replies, to see what the output tokens are spent on
            with open(self.keep_replies, "a", encoding="utf-8") as f:
                f.write(json.dumps({"tag": tag, "reply": data.get("result")}, ensure_ascii=False) + "\n")
        if schema is not None:
            res = data.get("structured_output")
            if not isinstance(res, dict):
                self.invalid += 1
                raise self.invalid_exc(f"no structured output: {str(data.get('result'))[:80]!r}")
            return res
        try:
            return L.parse_json_text(data.get("result") or "")
        except ValueError as e:
            self.invalid += 1
            raise self.invalid_exc(f"bad JSON: {e}; {str(data.get('result'))[-80:]!r}") from e


class AgyLean(LeanCLI):
    """The same lean turns through Google's `agy` CLI (Gemini, on the owner's AI
    Pro plan). agy has no system-prompt or no-tools flags: the instructions go at
    the top of the prompt, and it runs in an empty folder without auto-approved
    permissions, so it can't touch files. No sessions: run with --no-session."""

    # Quota guard: wait out the 5-hour window when it is nearly used; stop the run
    # (resume later with --seed) when the weekly quota falls to the floor, so
    # some is left for the owner's own use.
    FIVE_HOUR_FLOOR = float(os.environ.get("AGY_5H_FLOOR", "5"))
    WEEKLY_FLOOR = float(os.environ.get("AGY_WEEKLY_FLOOR", "20"))
    _checked = 0.0
    _guard = None

    @staticmethod
    async def quota():
        """{'Five Hour': (remaining %, reset datetime), 'Weekly': (...)} from `agy usage`."""
        from datetime import datetime
        proc = await asyncio.create_subprocess_exec(
            "agy", "usage", stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
        out, _ = await proc.communicate()
        got = {}
        for line in out.decode().splitlines():
            parts = line.split("\t")
            if len(parts) >= 4 and parts[2].rstrip("%").isdigit():
                kind = "Weekly" if "Weekly" in parts[1] else "Five Hour"
                got[kind] = (float(parts[2].rstrip("%")),
                             datetime.fromisoformat(parts[3].replace("Z", "+00:00")))
        return got

    async def guard(self):
        from datetime import datetime, timezone
        if self._guard is None:
            self._guard = asyncio.Lock()
        async with self._guard:
            while True:
                if time.time() - self._checked < 120:
                    return
                q = await self.quota()
                self._checked = time.time()
                week, five = q.get("Weekly"), q.get("Five Hour")
                if week and week[0] <= self.WEEKLY_FLOOR:
                    print(f"agy: weekly quota at {week[0]:.0f}% (floor {self.WEEKLY_FLOOR:.0f}%): "
                          f"stopping; resume after {week[1]:%Y-%m-%d %H:%MZ} with --seed", flush=True)
                    os._exit(3)
                if not five or five[0] > self.FIVE_HOUR_FLOOR:
                    return
                wait = max(60.0, (five[1] - datetime.now(timezone.utc)).total_seconds() + 60)
                print(f"agy: 5-hour quota at {five[0]:.0f}%: waiting {wait / 60:.0f} min", flush=True)
                # Short naps against the wall clock: a long sleep doesn't count
                # time the Mac spends asleep, so it would wake hours late.
                until = time.time() + wait
                while time.time() < until:
                    await asyncio.sleep(min(300.0, until - time.time()))
                self._checked = 0.0

    async def turn(self, system, user, session=None, resume=False, schema=None, effort=None,
                   tag=""):
        if session:
            raise SystemExit("agy: run with --no-session")
        await self.guard()
        import haiku_lean as L
        prompt = f"{system}\n\n---\n\n{user}"
        cmd = ["agy", "--model", self.model, "--output-format", "json",
               "--disable-slash-commands"]
        if schema is not None:
            cmd += ["--json-schema", json.dumps(schema)]
        cmd += [f"-p={prompt}"]
        async with self.limit:
            t = time.time()
            proc = await asyncio.create_subprocess_exec(
                *cmd, cwd=self.cwd, stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
            try:
                out, err = await asyncio.wait_for(proc.communicate(), timeout=600)
            except asyncio.TimeoutError as e:
                proc.kill()
                self.calls += 1
                raise self.invalid_exc("agy timed out") from e
            secs = time.time() - t
            self.latency += secs
        self.calls += 1
        try:
            data = json.loads(out)
        except ValueError as e:
            raise RuntimeError(f"agy: {err.decode()[:200] or out[:200]!r}") from e
        if data.get("status") != "SUCCESS":
            raise RuntimeError(f"agy: {data.get('status')} {str(data.get('response'))[:200]}")
        u = data.get("usage") or {}
        d = {"cost": 0.0, "input": int(u.get("input_tokens", 0)) - int(u.get("cache_read_tokens", 0)),
             "cache_read": int(u.get("cache_read_tokens", 0)), "cache_write": 0,
             "output": int(u.get("output_tokens", 0)) + int(u.get("thinking_tokens", 0))}
        self.prompt_tokens += d["input"] + d["cache_read"]
        self.completion_tokens += d["output"]
        for k in self.split:
            self.split[k] += d[k]
        self.log.append({"tag": tag, "seconds": round(secs, 1), **d,
                         "thinking": int(u.get("thinking_tokens", 0)),
                         "turns": data.get("num_turns"), "reply_chars": len(data.get("response") or "")})
        if self.keep_replies:
            with open(self.keep_replies, "a", encoding="utf-8") as f:
                f.write(json.dumps({"tag": tag, "reply": data.get("response")}, ensure_ascii=False) + "\n")
        try:
            return L.parse_json_text(data.get("response") or "")
        except ValueError as e:
            self.invalid += 1
            raise self.invalid_exc(f"bad JSON: {e}; {str(data.get('response'))[-80:]!r}") from e


def lean_from_args(args):
    import haiku_lean as L
    return L.Lean(session=not args.no_session, big=not args.no_big,
                  prompt_json=not args.no_prompt_json, compact=not args.no_compact,
                  effort_low=not args.no_effort_low, think_off=not args.think, pack=not args.no_pack,
                  threads=args.threads, prev_summary=args.prev_summary)


async def amain(args):
    os.environ.setdefault("EVAL_INPUT_ROOT", os.path.dirname(os.path.abspath(args.ds)))
    os.environ.setdefault("EVAL_OUT", args.out)
    sys.path.insert(0, os.path.join(HERE, "kaggle"))
    import run_eval as R  # noqa: E402  (also installs the Cloudflare guard)

    ins = R.load_insights()
    rows = [json.loads(line) for line in open(args.chapters, encoding="utf-8")]
    chapters = [r for r in rows if r["book"] == args.book
                and args.first <= r["chapter"] <= args.last]
    if not chapters:
        sys.exit(f"no chapters for {args.book}")
    os.makedirs(args.out, exist_ok=True)
    name = args.book + (f".{args.tag}" if args.tag else "")
    path = os.path.join(args.out, f"{name}.jsonl")
    t = time.time()
    skipped = {}
    lean = None
    if args.lean:
        sys.path.insert(0, HERE)
        import haiku_lean as L
        lean = lean_from_args(args).effective()
        env_extra, env_first, env_resume = {}, {}, {}
        if args.max_thinking is not None:
            env_extra["MAX_THINKING_TOKENS"] = str(args.max_thinking)
        if lean.think_off:
            # Measured: DISABLE_THINKING alone stops thinking in a session's first turn but
            # not in a resumed one; MAX_THINKING_TOKENS=0 alone stops it in a resumed turn but
            # not the first; both together left the first turn thinking. So one per turn kind.
            env_first["CLAUDE_CODE_DISABLE_THINKING"] = "1"
            env_resume["MAX_THINKING_TOKENS"] = "0"
        for kv in args.env:   # e.g. --env CLAUDE_CODE_DISABLE_THINKING=1
            k, _, v = kv.partition("=")
            env_extra[k] = v
        rt = (AgyLean if args.cli == "agy" else LeanCLI)(
            args.model, args.concurrency, R.InvalidOutput, env_extra)
        rt.env_first, rt.env_resume = env_first, env_resume
        with open(path, "w", encoding="utf-8") as sink:
            seed = {}
            if args.seed:   # continue a book: earlier finished chapters are loaded, not rerun
                seed = {r["chapter"]: r for r in map(json.loads, open(args.seed, encoding="utf-8"))}
            await L.LeanRun(ins, rt, chapters, sink, lean, seed).run()
        json.dump(rt.log, open(os.path.join(args.out, f"{name}.calls.json"), "w"), indent=0)
    else:
        rt = CLIRuntime(args.model, args.concurrency, R.InvalidOutput)
        with open(path, "w", encoding="utf-8") as sink:
            await R.run_book(ins, rt, chapters, sink, skipped)
    summary = {"model": args.model, "book": args.book, "chapters": len(chapters),
               "lean": __import__("dataclasses").asdict(lean) if lean else None,
               "max_thinking": args.max_thinking if lean else None, "env": args.env if lean else None,
               "tokens": rt.split,
               "seconds": round(time.time() - t, 1), "calls": rt.calls, "invalid": rt.invalid,
               "prompt_tokens": rt.prompt_tokens, "completion_tokens": rt.completion_tokens,
               "list_cost_usd": round(rt.cost, 4), "cloudflare_blocked": R.CLOUDFLARE_BLOCKED}
    json.dump(summary, open(os.path.join(args.out, f"{name}.summary.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--book", default="pride-and-prejudice")
    ap.add_argument("--model", default="haiku")
    ap.add_argument("--cli", choices=("claude", "agy"), default="claude",
                    help="agy: Gemini via Google's CLI (use --model gemini-4-hydrogen-<effort>, --no-session)")
    ap.add_argument("--ds", default=DS)
    ap.add_argument("--chapters", default=os.path.join(DS, "chapters.jsonl"))
    ap.add_argument("--out", default=os.path.join(HERE, "..", "..", "downloads", "ai_eval", "haiku-cli"))
    ap.add_argument("--concurrency", type=int, default=3)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--last", type=int, default=10 ** 9)
    ap.add_argument("--tag", default="", help="output name suffix, e.g. lean or lean-no-pack")
    ap.add_argument("--lean", action="store_true")
    ap.add_argument("--max-thinking", type=int, default=None,
                    help="MAX_THINKING_TOKENS for the CLI (0 = off); unset = CLI default")
    ap.add_argument("--env", action="append", default=[], help="KEY=VALUE for the claude CLI")
    ap.add_argument("--seed", help="earlier lean .jsonl of this book to continue from")
    for flag in ("session", "big", "prompt-json", "compact", "effort-low", "pack"):
        ap.add_argument(f"--no-{flag}", action="store_true")
    ap.add_argument("--prev-summary", action="store_true")
    ap.add_argument("--threads", action="store_true", help="storyline notes and tails (lean default: off)")
    ap.add_argument("--think", action="store_true", help="leave Haiku's thinking on (lean default: off)")
    asyncio.run(amain(ap.parse_args()))


if __name__ == "__main__":
    main()
