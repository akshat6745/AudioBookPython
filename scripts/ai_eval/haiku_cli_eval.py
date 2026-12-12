"""Run the production insights pass through the Claude CLI (Haiku) on local chapters.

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
        out = data.get("structured_output")
        if not isinstance(out, dict):
            self.invalid += 1
            raise self.invalid_exc(f"no structured output: {str(data.get('result'))[:80]!r}")
        return out


async def amain(args):
    os.environ.setdefault("EVAL_INPUT_ROOT", os.path.dirname(os.path.abspath(args.ds)))
    os.environ.setdefault("EVAL_OUT", args.out)
    sys.path.insert(0, os.path.join(HERE, "kaggle"))
    import run_eval as R  # noqa: E402  (also installs the Cloudflare guard)

    ins = R.load_insights()
    rows = [json.loads(line) for line in open(args.chapters, encoding="utf-8")]
    chapters = [r for r in rows if r["book"] == args.book]
    if not chapters:
        sys.exit(f"no chapters for {args.book}")
    os.makedirs(args.out, exist_ok=True)
    rt = CLIRuntime(args.model, args.concurrency, R.InvalidOutput)
    path = os.path.join(args.out, f"{args.book}.jsonl")
    t = time.time()
    skipped = {}
    with open(path, "w", encoding="utf-8") as sink:
        await R.run_book(ins, rt, chapters, sink, skipped)
    summary = {"model": args.model, "book": args.book, "chapters": len(chapters),
               "seconds": round(time.time() - t, 1), "calls": rt.calls, "invalid": rt.invalid,
               "prompt_tokens": rt.prompt_tokens, "completion_tokens": rt.completion_tokens,
               "list_cost_usd": round(rt.cost, 4), "cloudflare_blocked": R.CLOUDFLARE_BLOCKED}
    json.dump(summary, open(os.path.join(args.out, f"{args.book}.summary.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--book", default="pride-and-prejudice")
    ap.add_argument("--model", default="haiku")
    ap.add_argument("--ds", default=DS)
    ap.add_argument("--chapters", default=os.path.join(DS, "chapters.jsonl"))
    ap.add_argument("--out", default=os.path.join(HERE, "..", "..", "downloads", "ai_eval", "haiku-cli"))
    ap.add_argument("--concurrency", type=int, default=3)
    asyncio.run(amain(ap.parse_args()))


if __name__ == "__main__":
    main()
