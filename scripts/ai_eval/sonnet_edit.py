#!/usr/bin/env python3
"""Haiku reads the book twice, Sonnet edits: whole-book quality without Sonnet
reading (or writing) most of it.

  sonnet_edit.py A.jsonl B.jsonl chapters.jsonl OUT.jsonl [--model M] [--dry]
  sonnet_edit.py A.jsonl second  chapters.jsonl OUT.jsonl    # makes the second read itself

A is a Haiku lean run; B is another one of the same chapters, or "second": a
Haiku read for events and speakers only, made here, much cheaper than a full run. Per chapter
Sonnet sees the event lists, the paragraphs those events come from (clipped),
and the spoken lines where the two runs disagree or left a blank, with their
neighbours. It writes the summary, names those speakers, and says which names
in the cast are one person. Everything else is A's, unchanged.
"""
import argparse
import collections
import concurrent.futures
import json
import os
import re
import subprocess
import sys
import tempfile
import time

SYSTEM = """You finish the notes for an audiobook app. Two quick readers each went through some chapters of a novel. You get what they noted, the paragraphs that matter, and the spoken lines they could not agree on. Trust the paragraphs over the notes.

Reply with JSON only, on one line, no code fences:
{"same":[["<best name>","<other name>",...]],"c":[[<chapter>,"<summary>",[[<paragraph>,"<speaker>"],...],[[<section>,"<text>"],...]],...]}

same: names in the cast list that are certainly one person, best name first (the name the book itself uses most for them). Two people who share a name, such as a mother and daughter, are never joined. Leave out names that stand alone.
summary: 45-65 words, past tense, in story order, for a listener who wants to pick the story up again. Say who did what, by name. Deaths, reveals, decisions and how the chapter ends come before small scenes. State only what the paragraphs or both readers support. Nothing from later chapters. The storyteller is not a person in the story unless "I" takes part in it. Tell a guess, a hint or a dream as one.
speakers: one row for every paragraph marked ?, with who says the speech that paragraph opens with. Use a name from the cast list, or a short description if the person is not in it. If "I" speaks, name the narrator.
sections: only for the lines marked "section to redo", else []. Write that stretch again in 20-40 words of whole sentences. An unknown name is one the book has not given yet: call the person what this chapter calls them."""


READER = """You note what happens and who speaks in chapters of a novel. Paragraphs are numbered. For every paragraph number asked for, name the person who says the speech that paragraph opens with. Follow the turns of the talk: an untagged line usually answers the one before. Use a name from the cast list, or a short description if the person is not in it. If "I" speaks, name the narrator. Leave out a paragraph only when nobody could tell.

events: for each chapter the 6-10 things a listener must know afterwards, in order, each with the paragraph it happens in, at most 15 words, people by name: deaths, reveals, decisions, plans and tricks, where things are hidden, how the chapter ends.

Reply with JSON only, on one line, no code fences: {"e":[[<chapter>,<paragraph>,"<event>"],...],"s":[[<chapter>,<paragraph>,"<name>"],...]}"""


def words(t):
    return t.split()


def clip(p, n):
    w = words(p)
    if len(w) <= n:
        return p
    head = n * 2 // 3
    return " ".join(w[:head]) + " … " + " ".join(w[-(n - head):])


def pair_names(a, b, chapters):
    """B's name -> A's name for the same person: the one it lines up with on
    most of the lines both runs labelled."""
    m = collections.defaultdict(collections.Counter)
    for c in chapters:
        sa, sb = a[c].get("speakers") or {}, b[c].get("speakers") or {}
        for k, v in sb.items():
            if k in sa:
                m[v][sa[k]] += 1
    out = {}
    for v, cnt in m.items():
        top, n = cnt.most_common(1)[0]
        if n >= 0.6 * sum(cnt.values()) and (n >= 3 or v.lower() == top.lower()):
            out[v] = top
    return out


def quoted(paras):
    return [i for i, p in enumerate(paras) if p.lstrip().startswith(("“", '"', "‘"))]


def doubtful(a, b, paras, names):
    sa, sb = a.get("speakers") or {}, b.get("speakers") or {}
    out = {}
    for i in quoted(paras):
        x, y = sa.get(str(i)), sb.get(str(i))
        y = names.get(y, y)
        if not x or x != y:
            out[i] = [n for n in dict.fromkeys((x, y)) if n]
    return out


def packet(ch, a, b, paras, names):
    doubt = doubtful(a, b, paras, names)
    ev = {}
    for r in (a, b):
        for e in r.get("events") or []:
            if isinstance(e, list) and len(e) == 2 and isinstance(e[0], int) and 0 <= e[0] < len(paras):
                ev.setdefault(e[0], []).append(str(e[1]))
    show = {i: 70 for i in ev}
    body = [i for i, p in enumerate(paras) if len(words(p)) > 3]
    for i in body[:1] + body[-2:]:
        show[i] = 90
    for i in doubt:
        for j in (i - 2, i - 1, i + 1):
            if 0 <= j < len(paras):
                show.setdefault(j, 28)
        show[i] = max(show.get(i, 0), 45)
    sa = a.get("speakers") or {}
    lines, last = [], None
    for i in sorted(show):
        if last is not None and i != last + 1:
            lines.append("…")
        mark = f"{i}"
        if i in doubt:
            mark += "? " + " / ".join(doubt[i])
        elif sa.get(str(i)):
            mark += " " + sa[str(i)]
        lines.append(f"[{mark.strip()}] {clip(paras[i], show[i])}")
        last = i
    if not b.get("events"):
        note = "; ".join(f"{e[0]} {e[1]}" for e in a.get("events") or [] if len(e) == 2)
        return f"=== Chapter {ch} ===\nnotes: {note}\n\n" + "\n".join(lines), doubt
    notes = ["reader 1: " + "; ".join(f"{e[0]} {e[1]}" for e in a.get("events") or [] if len(e) == 2),
             "reader 2: " + "; ".join(f"{e[0]} {e[1]}" for e in b.get("events") or [] if len(e) == 2)]
    return f"=== Chapter {ch} ===\n" + "\n".join(notes) + "\n\n" + "\n".join(lines), doubt


CAP = re.compile(r"(?<![.!?:“\"] )(?<!^)\b[A-Z][a-z]{2,}")


def early_names(line, known):
    """Capitalised words in a summary that the book has not used yet: a model
    that knows the novel gives names away."""
    line = "x " + line
    return [w for w in dict.fromkeys(CAP.findall(line)) if w.lower() not in known]


def redo_sections(rec, known):
    out = {}
    for k, s in enumerate(rec.get("sections") or [], 1):
        t = s.get("summary") or ""
        why = [f"unknown name {w}" for w in early_names(t, known)]
        if t.rstrip().endswith("…"):
            why.append("cut off")
        if why:
            out[k] = (s, ", ".join(why))
    return out


def fill_cast(recs):
    """Someone who speaks in a chapter but is missing from its cast gets the row
    of an earlier chapter that introduced them."""
    seen = {}
    for c in sorted(recs):
        r = recs[c]
        here = {x["name"] for x in r.get("characters") or []}
        for n in dict.fromkeys((r.get("speakers") or {}).values()):
            if n not in here and n in seen:
                r["characters"].append({**seen[n], "aliases": [], "facts": []})
        seen.update({x["name"]: x for x in r.get("characters") or []})


def cast_list(recs, names):
    use, role = collections.Counter(), {}
    for r in recs:
        for v in (r.get("speakers") or {}).values():
            use[names.get(v, v)] += 1
        for c in r.get("characters") or []:
            n = names.get(c["name"], c["name"])
            al = [x for x in c.get("aliases") or [] if x != n][:4]
            role[n] = (c.get("role") or "")[:50] + (f" (also {', '.join(al)})" if al else "")
    rows = [n for n, _ in use.most_common()] + [n for n in role if n not in use]
    return "Cast: " + "; ".join(f"{n}: {role.get(n, '')}".rstrip(": ") for n in rows[:60])


def alias_map(rec):
    """Other names -> main name in one chapter's cast, where only one person has them."""
    own, seen = {c["name"].lower() for c in rec.get("characters") or []}, collections.defaultdict(set)
    for c in rec.get("characters") or []:
        for x in c.get("aliases") or []:
            seen[re.sub(r"^the ", "", x.lower())].add(c["name"])
    return {k: next(iter(v)) for k, v in seen.items() if len(v) == 1 and k not in own}


def join_people(rec, join):
    """Give one person one name, in the speaker lines and in the cast (rows merged)."""
    rec["speakers"] = {k: join.get(v, v) for k, v in (rec.get("speakers") or {}).items()}
    cast = {}
    for c in rec.get("characters") or []:
        name = join.get(c["name"], c["name"])
        old = cast.get(name)
        al = [c["name"], *(c.get("aliases") or [])]
        if old is None:
            cast[name] = {**c, "name": name, "aliases": [x for x in dict.fromkeys(al) if x != name]}
        else:
            old["aliases"] = [x for x in dict.fromkeys(old["aliases"] + al) if x != name]
            old["facts"] = list(dict.fromkeys((old.get("facts") or []) + (c.get("facts") or [])))
    if rec.get("characters") is not None:
        rec["characters"] = list(cast.values())


def second_read(model, a, text, todo, effort):
    """Events and speakers, from the full text: {chapter: {"speakers": ..., "events": ...}}."""
    packs, cur, n = [], [], 0
    for c in todo:
        k = sum(len(words(p)) for p in text[c])
        if cur and n + k > 9000:
            packs.append(cur)
            cur, n = [], 0
        cur.append(c)
        n += k
    if cur:
        packs.append(cur)
    out = {c: {"speakers": {}, "events": []} for c in todo}

    def run(pack):
        want = {c: quoted(text[c]) for c in pack}
        user = cast_list([a[c] for c in pack], {}) + "\n\n" + "\n\n".join(
            f"=== Chapter {c} ===\n" + "\n".join(f"[{i}] {p}" for i, p in enumerate(text[c])) for c in pack)
        user += "\n\nParagraphs asked for:\n" + "\n".join(
            f"chapter {c}: {', '.join(map(str, w))}" for c, w in want.items() if w)
        raw, st = ask(model, user, effort, READER)
        try:
            got = json.loads(raw[raw.index("{"):raw.rindex("}") + 1])
            rows = got.get("s") or []
        except ValueError:
            print("  second read: unusable reply, its chapters stay with the first read's lines "
                  "all in doubt", file=sys.stderr)
            got, rows = {}, []
        for e in got.get("e") or []:
            if isinstance(e, list) and len(e) == 3 and e[0] in want and isinstance(e[1], int):
                out[e[0]]["events"].append([e[1], str(e[2])])
        for r in rows:
            if isinstance(r, list) and len(r) == 3 and r[0] in want and r[1] in want[r[0]] and r[2]:
                out[r[0]]["speakers"][str(r[1])] = str(r[2])
        return [st]

    with concurrent.futures.ThreadPoolExecutor(4) as ex:
        stats = [s for ss in ex.map(run, packs) for s in ss]
    for c in todo:
        m = alias_map(a[c])
        out[c]["speakers"] = {k: m.get(re.sub(r"^the ", "", v.lower()), v) for k, v in out[c]["speakers"].items()}
    return out, stats


def ask(model, user, effort, system=SYSTEM):
    env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
    env.update(DISABLE_PROMPT_CACHING="1", MAX_THINKING_TOKENS="0", CLAUDE_CODE_DISABLE_THINKING="1")
    t = time.time()
    p = subprocess.run(["claude", "-p", "--model", model, "--system-prompt", system, "--tools", "",
                        "--strict-mcp-config", "--setting-sources", "", "--output-format", "json",
                        "--no-session-persistence", "--effort", effort],
                       input=user, capture_output=True, text=True, timeout=600, env=env,
                       cwd=tempfile.gettempdir())
    d = json.loads(p.stdout)
    if d.get("is_error"):
        raise RuntimeError(str(d.get("result"))[:200])
    u = d.get("usage") or {}
    stat = {"cost": d.get("total_cost_usd") or 0, "input": u.get("input_tokens"),
            "cache_write": u.get("cache_creation_input_tokens"), "output": u.get("output_tokens"),
            "thinking": (u.get("output_tokens_details") or {}).get("thinking_tokens"),
            "seconds": round(time.time() - t, 1)}
    return d["result"], stat


def parse(text):
    t = text[text.index("{"):text.rindex("}") + 1]
    o = json.loads(t)
    if not isinstance(o.get("c"), list):
        raise ValueError("no chapters")
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a"), ap.add_argument("b"), ap.add_argument("chapters"), ap.add_argument("out")
    ap.add_argument("--model", default="claude-sonnet-5-6")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--reader", default="claude-haiku-5-5")
    ap.add_argument("--words", type=int, default=9000, help="prompt words per call")
    ap.add_argument("--first", type=int, default=0), ap.add_argument("--last", type=int, default=10**6)
    ap.add_argument("--dry", action="store_true")
    o = ap.parse_args()

    def load(p):
        return {r["chapter"]: r for r in map(json.loads, open(p, encoding="utf-8"))
                if o.first <= r["chapter"] <= o.last}
    a = load(o.a)
    b = {} if o.b == "second" else load(o.b)
    book = next(iter(a.values()))["book"]
    text = {r["chapter"]: r["paragraphs"] for r in map(json.loads, open(o.chapters, encoding="utf-8"))
            if r["book"] == book}
    todo = [c for c in sorted(a) if a[c].get("story") and (c in b or o.b == "second")]
    read = []
    if o.b == "second":
        b, read = second_read(o.reader, a, text, todo, o.effort)
    names = pair_names(a, b, todo)
    known, upto, redo = set(), {}, {}
    for c in sorted(text):
        known |= {w.lower() for p in text[c] for w in re.findall(r"[^\W\d_]+", p)}
        upto[c] = set(known)
    packs, cur, n = [], [], 0
    for c in todo:
        t, doubt = packet(c, a[c], b[c], text[c], names)
        redo[c] = redo_sections(a[c], upto[c])
        for k, (sec, why) in redo[c].items():
            t += f"\nsection to redo {k} (up to paragraph {sec['end']}; {why}): {sec['summary']}"
        k = len(words(t))
        if cur and n + k > o.words:
            packs.append(cur)
            cur, n = [], 0
        cur.append((c, t, doubt))
        n += k
    if cur:
        packs.append(cur)
    prompts = [cast_list([x for c, _, _ in p for x in (a[c], b[c])], names) + "\n\n"
               + "\n\n".join(t for _, t, _ in p) for p in packs]
    asked = sum(len(d) for p in packs for _, _, d in p)
    total = sum(len(words(x)) for c in todo for x in text[c])
    lines = sum(len(quoted(text[c])) for c in todo)
    print(f"{len(todo)} chapters, {total} words -> {sum(len(words(p)) for p in prompts)} words in "
          f"{len(prompts)} calls; {asked} of {lines} spoken lines asked", flush=True)
    if o.dry:
        return

    total_read = sum(s["cost"] for s in read)

    def run(i):
        last = None
        stats = []
        for _ in range(2):
            raw, st = ask(o.model, prompts[i], o.effort)
            stats.append(st)
            try:
                return parse(raw), stats
            except ValueError as e:
                last = e
        print(f"  call {i} unusable twice: {last}", file=sys.stderr)
        return None, stats

    with concurrent.futures.ThreadPoolExecutor(3) as ex:
        res = list(ex.map(run, range(len(prompts))))
    done, kept = 0, []
    same = [g for r, _ in res for g in (r or {}).get("same", [])
            if isinstance(g, list) and len(g) > 1 and all(isinstance(x, str) for x in g)]
    join = {x: g[0] for g in same for x in g[1:]}      # one call's finding holds for the whole book
    join = {x: join.get(m, m) for x, m in join.items() if join.get(m, m) != x}
    for p, (r, _) in zip(packs, res):
        for c, _, doubt in p:
            rec = json.loads(json.dumps(a[c]))
            row = next((x for x in (r or {}).get("c", []) if x and x[0] == c), None)
            if not row or len(row) < 3 or not str(row[1]).strip():
                kept.append(c)
            else:
                main_name = alias_map(rec)
                rec["summary"] = re.sub(r"\s+", " ", row[1]).strip()
                for g in row[2]:
                    if isinstance(g, list) and len(g) >= 2 and g[0] in doubt and isinstance(g[1], str) and g[1].strip():
                        v = g[1].strip()
                        rec["speakers"][str(g[0])] = main_name.get(re.sub(r"^the ", "", v.lower()), v)
                        done += 1
                for g in (row[3] if len(row) > 3 and isinstance(row[3], list) else []):
                    if isinstance(g, list) and len(g) == 2 and g[0] in redo[c] and isinstance(g[1], str):
                        if len(g[1].split()) <= 60 and not early_names(g[1], upto[c]):
                            rec["sections"][g[0] - 1]["summary"] = g[1].strip()
                early = early_names(rec["summary"], upto[c])
                if early:
                    print(f"  chapter {c}: summary uses words not in the book yet: {early}", file=sys.stderr)
                rec["edited_by"] = o.model
            join_people(rec, join)
            rec["same_names"] = same
            a[c] = rec
    fill_cast(a)
    with open(o.out, "w", encoding="utf-8") as f:
        for c in sorted(a):
            f.write(json.dumps(a[c], ensure_ascii=False) + "\n")
    st = [s for _, ss in res for s in ss]
    print(json.dumps({"calls": len(st), "asked": asked, "answered": done, "chapters_kept_from_a": kept,
                      "second_read_usd": round(total_read, 4), "words": total, "list_cost_usd": round(sum(s["cost"] for s in st), 4),
                      "per_100k_words": round(sum(s["cost"] for s in st) / total * 1e5, 3), "calls_detail": st}))


if __name__ == "__main__":
    main()
