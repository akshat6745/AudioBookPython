"""Estimate tokens, calls and list cost of the baseline and lean modes with
no model calls: both pipelines run end to end against fake runtimes that
answer with realistically sized replies, and every prompt they build is
measured.

    python3 scripts/ai_eval/lean_tokens.py downloads/ai_eval/lean/sh.jsonl [more.jsonl ...]
        [--calibrate the-adventures-of-sherlock-holmes] [--json out.json]

Tokens are chars / CHARS_PER_TOKEN (prose) and / JSON_CHARS_PER_TOKEN (JSON
replies and schemas). --calibrate names a book whose baseline was measured
for real (downloads/ai_eval/haiku-cli/<book>.summary.json): its estimate is
scaled to the measurement and the same factors are applied to every row.

Cost model per CLI call: the CLI's own prompt (CLI_OVERHEAD tokens) and our
system prompt are cache reads after the first call; a resumed session's
history is a cache read; the new message is a cache write; output is output.
With --json-schema the CLI makes a second turn that re-reads everything
(cache read) and writes ~SCHEMA_TURN_OUTPUT tokens.
"""
import argparse
import asyncio
import io
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
DS = os.path.join(ROOT, "downloads", "ai_eval", "qwen4ar", "input", "ds")
sys.path.insert(0, HERE)
import haiku_lean as L  # noqa: E402

CHARS_PER_TOKEN = 4.0
JSON_CHARS_PER_TOKEN = 3.0
CLI_OVERHEAD = 2500
SCHEMA_TURN_OUTPUT = 20
TONED = 0.3   # share of lines with a non-neutral tone

_CAP = re.compile(r"(?<=[a-z,;] )([A-Z][a-z]{2,})")


def tok(text: str, json_like=False) -> int:
    return round(len(text) / (JSON_CHARS_PER_TOKEN if json_like else CHARS_PER_TOKEN))


class Fake:
    """Reply contents of a realistic size, shared by both formats."""

    def __init__(self, text: str):
        self.words = re.findall(r"[a-z]{3,9}", text.lower())[:4000] or ["word"]
        caps = _CAP.findall(text)
        freq = {}
        for w in caps:
            freq[w] = freq.get(w, 0) + 1
        self.names = [w for w, n in sorted(freq.items(), key=lambda x: -x[1]) if n >= 3][:12]
        self.i = 0

    def say(self, n: int) -> str:
        out = []
        for _ in range(n):
            out.append(self.words[self.i % len(self.words)])
            self.i += 7
        return " ".join(out)

    def characters(self):
        return [{"name": n, "aliases": [n[:3] + "y"] if k % 3 == 0 else [], "role": self.say(4),
                 "voice_hint": self.say(6), "gender": "male", "age": "adult",
                 "facts": [self.say(10) for _ in range(2)]} for k, n in enumerate(self.names)]

    def story(self, n_sections: int, compact: bool, threads: bool, k: int = 1):
        chars = self.characters()
        e = {"k": k, "story": True, "summary": self.say(75)}
        if compact:
            e["sections"] = [self.say(38) for _ in range(n_sections)] if n_sections > 1 else []
            e["moods"] = ["sea", "night"]
            e["cast"] = [[c["name"], c["aliases"], c["role"], c["voice_hint"], c["gender"],
                          c["age"], c["facts"]] for c in chars]
        else:
            e["sections"] = ([{"n": j, "summary": self.say(38)} for j in range(1, n_sections + 1)]
                             if n_sections > 1 else [])
            e["mood_tags"] = ["sea", "night"]
            e["characters"] = chars
        if threads:
            e.update(thread="new", label=f"{(self.names or ['Someone'])[0]}/present",
                     note=self.say(70))
        return e

    def speakers(self, ps: list[int], compact: bool, n_cast: int, names: list[str]):
        rows = []
        for j, p in enumerate(ps):
            toned = (j * 37 % 100) < TONED * 100
            if compact:
                rows.append([p, names[j % len(names)] if names else "Someone"] + (["angry 2"] if toned else []))
            else:
                rows.append({"p": p, "name": names[j % len(names)] if names else "Someone",
                             "tone": "angry 2" if toned else "neutral"})
        return {"s": rows} if compact else {"speakers": rows}


class Meter:
    def __init__(self):
        self.calls = 0
        self.t = {"input": 0, "cache_read": 0, "cache_write": 0, "output": 0}
        self.by_tag = {}
        self.first = True

    def add(self, tag, system, user, history, out_text, schema=None):
        sys_t = tok(system) + (tok(json.dumps(schema), True) if schema else 0) + CLI_OVERHEAD
        new = tok(user)
        out = tok(out_text, True)
        read = (0 if self.first else sys_t) + history
        write = new + (sys_t if self.first else 0)
        self.first = False
        if schema is not None:   # the CLI's structured-output second turn
            read += sys_t + history + new + out
            out += SCHEMA_TURN_OUTPUT
        self.calls += 1
        for k, v in (("cache_read", read), ("cache_write", write), ("output", out)):
            self.t[k] += v
            b = self.by_tag.setdefault(tag, {"calls": 0, "cache_read": 0, "cache_write": 0,
                                             "output": 0, "prompt_ours": 0})
            b[k] += v
        b["calls"] += 1
        b["prompt_ours"] += new
        return out

    def cost(self, scale_in=1.0, scale_out=1.0):
        p = L.PRICE
        return ((self.t["cache_read"] * p["cache_read"] + self.t["cache_write"] * p["cache_write"])
                * scale_in + self.t["output"] * p["output"] * scale_out) / 1e6


class DryLean:
    """haiku_lean runtime: turn() answered by Fake, sessions tracked."""

    def __init__(self, fake: Fake, meter: Meter):
        self.fake, self.m = fake, meter
        self.hist = {}

    async def turn(self, system, user, session=None, resume=False, schema=None, effort=None, tag=""):
        compact = '"cast": [[' in system and schema is None
        threads = "- thread:" in system
        if "Give the story analysis" in user:
            blocks = re.split(r"=== Chapter \d+ ===", user)
            blocks = blocks[1:] if len(blocks) > 1 else [user]
            out = {"chapters": [self.fake.story(len(re.findall(r"\[Section \d+\]", b)), compact,
                                                threads, k) for k, b in enumerate(blocks, 1)]}
        elif "Combine these" in user:
            out = {"summary": self.fake.say(75)}
        else:
            m = re.search(r"Who speaks in paragraphs: ([\d, ]+)", user)
            ps = ([int(x) for x in m.group(1).split(",")] if m
                  else [int(x) for x in re.findall(r"(?m)^\[(\d+)\] ", user)])
            cast = re.search(r"(?:Numbered cast|Known cast): (.*)", user)
            names = [re.sub(r"^\d+ | \(also.*", "", x).strip()
                     for x in (cast.group(1).split("; ") if cast else [])]
            out = self.fake.speakers(ps, compact, len(names), names)
        text = json.dumps(out, ensure_ascii=False)
        history = self.hist.get(session, 0) if (session and resume) else 0
        o = self.m.add(tag.split("/")[0], system, user, history, text, schema)
        if session:
            self.hist[session] = history + tok(user) + o
        return out


class DryBaseline:
    """run_eval.run_book runtime: complete() answered by Fake."""

    def __init__(self, fake: Fake, meter: Meter):
        self.fake, self.m = fake, meter
        self.d1 = self.ai_db = None

    async def complete(self, system, user, schema, max_tokens):
        props = schema.get("properties", {})
        if "characters" in props:
            out = self.fake.story(len(re.findall(r"\[Section \d+\]", user)), False, False)
            out.pop("k")
            tag = "story"
        elif "speakers" in props:
            ps = [int(x) for x in re.findall(r"(?m)^\[(\d+)\] ", user)]
            out = self.fake.speakers(ps, False, 0, self.fake.names)
            tag = "speakers"
        else:
            out = {"summary": self.fake.say(75)}
            tag = "summary"
        self.m.add(tag, system, user, 0, json.dumps(out, ensure_ascii=False), schema)
        return out


def load(path):
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    books = {}
    for r in rows:
        books.setdefault(r["book"], []).append(r)
    return books


async def estimate(ins, R, chapters, mode):
    text = "\n\n".join(p for c in chapters for p in c["paragraphs"])
    fake, meter = Fake(text), Meter()
    chs = json.loads(json.dumps(chapters))
    if mode == "baseline":
        await R.run_book(ins, DryBaseline(fake, meter), chs, io.StringIO(), {})
    else:
        await L.LeanRun(ins, DryLean(fake, meter), chs, io.StringIO(), mode).run()
    return meter


SETTINGS = [("lean (all on)", {})] + [(f"lean, {k} off", {k: False}) for k in
                                      ("session", "big", "prompt_json", "compact", "effort_low",
                                       "pack", "threads")] + [("lean + prev_summary",
                                                               {"prev_summary": True})]


async def amain(args):
    os.environ.setdefault("EVAL_INPUT_ROOT", os.path.dirname(os.path.abspath(DS)))
    sys.path.insert(0, os.path.join(HERE, "kaggle"))
    import run_eval as R  # noqa: E402
    ins = R.load_insights()
    R.STUDIO, R.ARCS = True, False
    books = {}
    for p in args.files:
        books.update(load(p))
    scale_in = scale_out = 1.0
    calib = None
    if args.calibrate:
        meas = json.load(open(os.path.join(ROOT, "downloads", "ai_eval", "haiku-cli",
                                           f"{args.calibrate}.summary.json")))
        m = await estimate(ins, R, books[args.calibrate], "baseline")
        est_in = m.t["cache_read"] + m.t["cache_write"]
        scale_in = meas["prompt_tokens"] / est_in
        scale_out = meas["completion_tokens"] / m.t["output"]
        calib = {"book": args.calibrate, "measured_in": meas["prompt_tokens"],
                 "measured_out": meas["completion_tokens"], "measured_calls": meas["calls"],
                 "estimated_in": est_in, "estimated_out": m.t["output"],
                 "estimated_calls": m.calls, "scale_in": round(scale_in, 3),
                 "scale_out": round(scale_out, 3), "measured_cost": meas["list_cost_usd"],
                 "estimated_cost": round(m.cost(), 4)}
        print("calibration:", json.dumps(calib))
    report = {"calibration": calib, "books": {}}
    for book, chs in books.items():
        words = sum(len(p.split()) for c in chs for p in c["paragraphs"])
        print(f"\n{book}: {len(chs)} chapters, {words} words")
        print(f"  {'setting':24} {'calls':>5} {'in k':>7} {'out k':>6} {'$ list':>7} {'≈% 5h':>6}")
        rows = {}
        for name, over in [("baseline", None)] + SETTINGS:
            mode = "baseline" if over is None else L.Lean(**over)
            m = await estimate(ins, R, chs, mode)
            tin = (m.t["cache_read"] + m.t["cache_write"]) * scale_in
            tout = m.t["output"] * scale_out
            cost = m.cost(scale_in, scale_out)
            # 1% of the Pro 5-hour limit ≈ $0.116 of list cost (Sherlock 9–12 run).
            pct = cost / 0.116
            rows[name] = {"calls": m.calls, "in": round(tin), "out": round(tout),
                          "cost": round(cost, 4), "pct_5h": round(pct, 2), "by_tag": m.by_tag}
            print(f"  {name:24} {m.calls:5d} {tin / 1000:7.1f} {tout / 1000:6.1f} "
                  f"{cost:7.4f} {pct:6.2f}")
        report["books"][book] = {"chapters": len(chs), "words": words, "rows": rows}
    if args.json:
        json.dump(report, open(args.json, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--calibrate")
    ap.add_argument("--json")
    asyncio.run(amain(ap.parse_args()))


if __name__ == "__main__":
    main()
