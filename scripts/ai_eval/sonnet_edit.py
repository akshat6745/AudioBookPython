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

HERE = os.path.dirname(os.path.abspath(__file__))

SYSTEM = """You finish the notes for an audiobook app. Two quick readers each went through some chapters of a novel. You get what they noted, the paragraphs that matter, and the spoken lines they could not agree on. Trust the paragraphs over the notes.

Reply with JSON only, on one line, no code fences:
{"same":[["<best name>","<other name>",...]],"c":[[<chapter>,"<summary>",[[<paragraph>,"<speaker>"],...],[[<section>,"<text>"],...]],...]}

same: names in the cast list, or among the earlier speakers, that are certainly one person, best name first: the full name the book itself uses for them, over a nickname, a title alone or a first-met description ("the red-haired woman" who turns out to be Miss Pross). Compare every earlier speaker with the cast. Also use it to put right a name that is no name: an insult somebody was called, or a mix-up such as "the man Jerry" for the man beside Jerry (then the best name may be a new short description). Two people who share a name, such as a mother and daughter, are never joined. Leave out names that need nothing.
summary: 45-65 words, past tense, in story order, for a listener who wants to pick the story up again. Say who did what, by name. Deaths, reveals, decisions and how the chapter ends come before small scenes. State only what the paragraphs or both readers support. Nothing from later chapters. The storyteller is not a person in the story unless "I" takes part in it. Tell a guess, a hint or a dream as one.
speakers: one row for every paragraph marked ?, with who says the speech that paragraph opens with. Use a name from the cast list, or a short description if the person is not in it. If "I" speaks, name the narrator. A letter belongs to whoever wrote it, also when somebody reads it out. A picture caption, a sign or a title is spoken by nobody: give "".
sections: one row for each section listed under a chapter, else []: what happens in just those paragraphs, 20-40 words, whole sentences, past tense.
A name marked "not yet" is one the book gives only later: never use it; call the person what this chapter calls them.

Write the JSON straight away. Do not draft or count words before it."""


READER = """You note what happens and who speaks in chapters of a novel. Paragraphs are numbered. For every paragraph number asked for, name the person who says the speech that paragraph opens with, or the first speech in it if it opens with narration. Follow the turns of the talk: an untagged line usually answers the one before. Use a name from the cast list, or a short description if the person is not in it. If "I" speaks, name the narrator. Leave out a paragraph only when nobody could tell.

events: for each chapter the 6-10 things a listener must know afterwards, in order, each with the paragraph it happens in, at most 15 words, people by name: deaths, reveals, decisions, plans and tricks, where things are hidden, how the chapter ends.

Reply with JSON only, on one line, no code fences: {"e":[[<chapter>,<paragraph>,"<event>"],...],"s":[[<chapter>,<paragraph>,"<name>"],...]}"""


PEOPLE = """People of this book, from a reference list, with other names they go by. Call them by the first name given here when naming a speaker or the cast. The list says nothing about who is in these chapters, and a name the text has not used yet stays out of anything a listener reads."""


def words(t):
    return t.split()


def clip(p, n):
    w = words(p)
    if len(w) <= n:
        return p
    head = n * 2 // 3
    return " ".join(w[:head]) + " … " + " ".join(w[-(n - head):])


HINDI = re.compile("[\u0900-\u097f]")
WORD = r"[\w\u0900-\u0963]+"     # \w alone leaves out Hindi vowel signs
LANGUAGE = """\n\nThe book is in {0}. Write every summary, section note, event, name and description in {0}, plain modern {0} that reads aloud well; spell names as the book does, without honorifics (राम, not श्रीराम or रामजी). JSON keys stay as shown."""
TITLES = {"the", "a", "an", "of", "mr", "mrs", "miss", "sir", "lady", "lord", "monsieur", "madame", "young", "old", "little"}


HE, SHE = {"mr", "monsieur", "sir", "lord", "citizen"}, {"mrs", "miss", "madame", "lady", "citizeness", "mademoiselle"}


def clash(a, b):
    """A man's title and a woman's: Monsieur Defarge is not Citizeness Defarge."""
    a, b = ({w for w in re.findall(WORD, n.lower())} for n in (a, b))
    return bool(a & HE and b & SHE or a & SHE and b & HE)


def pair_names(a, b, chapters):
    """B's name -> A's name for the same person: the one it lines up with on
    most of the lines both runs labelled. People B keeps apart in one chapter
    stay apart: "the gaoler" is not Defarge because A called everybody Defarge."""
    bare = lambda n: {w for w in re.findall(WORD, n.lower()) if w not in TITLES}
    m = collections.defaultdict(collections.Counter)
    beside = collections.defaultdict(lambda: collections.defaultdict(set))   # B's name -> A's name -> B's others
    for c in chapters:
        sa, sb = a[c].get("speakers") or {}, b[c].get("speakers") or {}
        for k, v in sb.items():
            if k in sa:
                m[v][sa[k]] += 1
        for k, v in sb.items():
            for k2, v2 in sb.items():
                if v2 != v and k in sa and sa.get(k2) == sa[k]:
                    beside[v][sa[k]].add(v2)
    out, listed = {}, {x["name"] for c in chapters for x in a[c].get("characters") or []}
    for v, cnt in m.items():
        top, n = cnt.most_common(1)[0]
        apart = any(not bare(v) & bare(o) for o in beside[v][top]) and not bare(v) & bare(top)
        if n >= 0.6 * sum(cnt.values()) and (n >= 3 or v.lower() == top.lower()) and not apart and not clash(v, top) \
                and (v == top or v not in listed):   # A knows both names as two people
            out[v] = top
    return out


def quoted(paras):
    return [i for i, p in enumerate(paras) if p.lstrip().startswith(("“", '"', "‘"))]


def inside(paras):
    """Paragraphs that open with narration and quote somebody further on."""
    asked = set(quoted(paras))
    single = any(HINDI.search(p) for p in paras)      # Hindi books here print ‘ ’ around speech
    return [i for i, p in enumerate(paras)      # a ’ alone: the opening mark is missing in print
            if ("“" in p or single and ("‘" in p or "’" in p)) and i not in asked]


NOBODY = {"", "nobody", "none", "caption", "narrator"}     # a storyteller is asked for by name
SAYS = re.compile(r"\b(said|says|cried|cries|replied|answered|asked|added|returned|continued|observed|"
                  r"exclaimed|repeated|went on|resumed|began)\b", re.I)


def twice_running(sp, paras):
    """Lines given to whoever spoke the line before, though that speech was
    closed and nothing says the same person goes on. Two readers can agree on
    this and both be wrong."""
    q = set(quoted(paras))
    return [i for i in sorted(q) if i - 1 in q and paras[i - 1].rfind("”") > paras[i - 1].rfind("“")
            and sp.get(str(i)) and sp.get(str(i)) == sp.get(str(i - 1))
            and not SAYS.search(re.sub(r"“[^”]*(”|$)", "", paras[i]))]


def carry_on(sp, paras):
    """{paragraph: speaker} for a paragraph printed without its opening ‘ in the
    middle of a Hindi speech: the one before opens ‘ and is not closed, and the
    next one opens again with the same speaker."""
    out = {}
    for i in range(1, len(paras) - 1):
        a, p, b = paras[i - 1], paras[i], paras[i + 1]
        who = sp.get(str(i - 1))
        if (HINDI.search(p) and who and who == sp.get(str(i + 1)) and not sp.get(str(i))
                and "‘" not in p and "’" not in p
                and a.lstrip().startswith("‘") and b.lstrip().startswith("‘") and "’" not in a):
            out[str(i)] = who
    return out


def one_teller(sp, paras):
    """{paragraph: speaker} where a Hindi speech goes on (the paragraph before opens
    more ‘ than it closes, so the speech itself is still open) but the label went to somebody the speaker quotes: the teller keeps the voice."""
    out = {}
    for i in range(1, len(paras)):
        a, p = paras[i - 1].strip(), paras[i].lstrip()
        who = out.get(str(i - 1)) or sp.get(str(i - 1))
        if (HINDI.search(p) and who and a.startswith("‘") and p.startswith("‘") and sp.get(str(i)) != who
                and a.count("‘") > a.count("’")):
            out[str(i)] = who
    return out


def doubtful(a, b, paras, names):
    sa, sb = a.get("speakers") or {}, b.get("speakers") or {}
    out = {}
    for i in quoted(paras):
        x, y = sa.get(str(i)), sb.get(str(i))
        y = names.get(y, y)
        if not x or x != y:
            out[i] = [n for n in dict.fromkeys((x, y)) if n]
    for i in twice_running(sa, paras):
        out.setdefault(i, [sa[str(i)]])
    for i in inside(paras):   # often a quoted word or a sign, so only a real disagreement counts
        x, y = sa.get(str(i)), sb.get(str(i))
        y = names.get(y, y)
        if y and x != y and (x or HINDI.search(paras[i])):   # Hindi speech often starts mid-paragraph
            out[i] = [n for n in (x, y) if n]
    return out


def packet(ch, a, b, paras, names, seen=()):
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
    named = first_mentions(a, paras, seen)
    for i in named:
        show[i] = max(show.get(i, 0), 40)
    sa = a.get("speakers") or {}
    lines, last, quotes = [], None, set(inside(paras))
    for i in sorted(show):
        if last is not None and i != last + 1:
            lines.append("…")
        mark = f"{i}"
        if i in doubt:
            mark += "? " + " / ".join(doubt[i])
        elif sa.get(str(i)):
            mark += " " + sa[str(i)]
        lines.append(f"[{mark.strip()}] "
                     + (around(paras[i], named[i], show[i]) if i in named
                        else around(paras[i], "“" if "“" in paras[i] else "‘", show[i]) if i in doubt and i in quotes
                        else clip(paras[i], show[i])))
        last = i
    if not b.get("events"):
        note = "; ".join(f"{e[0]} {e[1]}" for e in a.get("events") or [] if len(e) == 2)
        return f"=== Chapter {ch} ===\nnotes: {note}\n\n" + "\n".join(lines), doubt
    notes = ["reader 1: " + "; ".join(f"{e[0]} {e[1]}" for e in a.get("events") or [] if len(e) == 2),
             "reader 2: " + "; ".join(f"{e[0]} {e[1]}" for e in b.get("events") or [] if len(e) == 2)]
    return f"=== Chapter {ch} ===\n" + "\n".join(notes) + "\n\n" + "\n".join(lines), doubt


def people_note(lines, text):
    """(prompt text, main names) of a reference list; a name the book never uses is left out."""
    rows, names = [], set()
    for x in filter(None, map(str.strip, lines.splitlines())):
        m = re.match(r"([^:(]+?) *(?:\((.*?)\))?: *(.*)", x)
        also = [n for n in re.split(r", *", m[2] or "") if n and n in text]
        names.add(m[1])
        rows.append(m[1] + (f" ({', '.join(also)})" if also else "") + f": {m[3]}")
    return (PEOPLE + "\n" + "\n".join(rows) + "\n\n") if rows else "", names


def list_names(lines):
    """{other name: main name} of a reference list, where only one person has it."""
    has = collections.defaultdict(set)
    for x in filter(None, map(str.strip, lines.splitlines())):
        m = re.match(r"([^:(]+?) *(?:\((.*?)\))?: *(.*)", x)
        for n in re.split(r", *", m[2] or ""):
            has[n].add(m[1])
    mains = {n for ns in has.values() for n in ns}
    return {n: next(iter(ns)) for n, ns in has.items() if n and len(ns) == 1 and n not in mains}


def keep_settled(group, settled, text, cast=(), often=5):
    """Earlier chapters' name for somebody stays, unless the better one brings a
    name the book really uses: Lucie Manette, not Ernest Defarge (said once) or
    Jacques Five (a name shared with others in the cast)."""
    old = next((n for n in group if n in settled), None)
    if not old or old == group[0]:
        return group
    low, had = set(re.findall(r"\b[a-z]{3,}\b", text)), set(old.lower().split())
    had |= {w for n in cast if n not in group for w in n.lower().split()}
    new = [w for w in re.findall(r"\b[A-Z][a-z]{2,}\b", group[0]) if w.lower() not in had | low]
    if any(len(re.findall(rf"\b{w}\b", text)) >= often for w in new):
        return group
    return [old] + [n for n in group if n != old]


def later_names(text):
    """{chapter: names the book first uses after it}: words written with a capital
    inside a sentence and never without one."""
    first, low = {}, set()
    for c in sorted(text):
        for p in text[c]:
            low.update(re.findall(r"\b[a-z]{3,}\b", p))
            for w in re.findall(r"\b[A-Z][a-z]{2,}\b", p):
                first.setdefault(w, c)
    inside = {w for c in text for p in text[c] for w in re.findall(r"(?<=[a-z,] )[A-Z][a-z]{2,}\b", p)}
    names = {w: c for w, c in first.items() if w in inside and w.lower() not in low}
    names = {w: first.get(w[:-1], c) if w.endswith("s") else c for w, c in names.items()}   # the Defarges
    return {c: {w for w, k in names.items() if k > c} for c in text}


def too_early(line, later):
    return [w for w in dict.fromkeys(re.findall(r"\b[A-Z][a-z]{2,}\b", line)) if w in later]


def hold_back(line, later, people):
    """Replace "Lucie Manette" by a name of hers that this chapter does use."""
    for w in too_early(line, later):
        full = [n for ns in people for n in ns if w in n.split() and len(n.split()) > 1]
        known = [n for ns in people if any(w in n.split() for n in ns) for n in ns if not too_early(n, later)]
        if known:
            for n in sorted(full, key=len, reverse=True):
                line = line.replace(n, known[0])
            line = re.sub(rf"\b{w}\b", known[0], line)
    return line


def first_mentions(rec, paras, seen):
    """{paragraph: name} where each person new to the book is first named."""
    out = {}
    for x in rec.get("characters") or []:
        if x["name"] not in seen:
            i = next((i for i, p in enumerate(paras) if x["name"] in p), None)
            if i is not None:
                out.setdefault(i, x["name"])
    return out


def around(p, name, n):
    """n words of a paragraph with the name in the middle."""
    w, at = words(p), len(words(p[:p.find(name)]))
    a = max(0, min(at - n // 3, len(w) - n))
    return ("… " if a else "") + " ".join(w[a:a + n]) + (" …" if a + n < len(w) else "")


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


def earlier_people(before, text):
    """Who has spoken so far, for joining a first-met description to a name."""
    where = {}
    for c in sorted(before):
        for v in (before[c].get("speakers") or {}).values():
            if v not in where:
                key = re.sub(r"^(the|a|an) ", "", v)
                p = next((p for p in text[c] if key in p), "") if key[:1].islower() else ""
                where[v] = (c, f': "{around(p, key, 45)}"' if p else "")
    if not where:
        return ""
    return "\nSpoke in earlier chapters: " + "; ".join(f"{n} (chapter {c}{q})" for n, (c, q) in where.items())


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


def second_read(model, a, text, todo, effort, people="", language=""):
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
        want = {c: sorted(quoted(text[c]) + inside(text[c])) for c in pack}
        user = people + cast_list([a[c] for c in pack], {}) + "\n\n" + "\n\n".join(
            f"=== Chapter {c} ===\n" + "\n".join(f"[{i}] {p}" for i, p in enumerate(text[c])) for c in pack)
        user += "\n\nParagraphs asked for:\n" + "\n".join(
            f"chapter {c}: {', '.join(map(str, w))}" for c, w in want.items() if w)
        raw, st = ask(model, user, effort, READER + language)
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
    try:
        o = json.loads(t)
    except ValueError:
        from haiku_lean import mend_brackets
        o = json.loads(mend_brackets(t))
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
    ap.add_argument("--earlier", help="finished records of the chapters before --first: their people "
                    "join the cast list, and a name learnt now is put into them too")
    ap.add_argument("--people", help="reference list of the book's people (scripts/ai_eval/people/BOOK.txt)")
    ap.add_argument("--language", default="", help="write the notes in this language (default: English)")
    ap.add_argument("--dry", action="store_true")
    o = ap.parse_args()
    os.environ.setdefault("EVAL_INPUT_ROOT", os.path.join(HERE, "..", "..", "downloads", "ai_eval", "qwen4ar", "input"))
    sys.path[:0] = [HERE, os.path.join(HERE, "kaggle")]
    import run_eval
    I = run_eval.load_insights()

    def load(p):
        return {r["chapter"]: r for r in map(json.loads, open(p, encoding="utf-8"))
                if o.first <= r["chapter"] <= o.last}
    a = load(o.a)
    before = {}
    if o.earlier:
        before = {r["chapter"]: r for r in map(json.loads, open(o.earlier, encoding="utf-8"))
                  if r["chapter"] < min(a)}
    b = {} if o.b == "second" else load(o.b)
    book = next(iter(a.values()))["book"]
    text = {r["chapter"]: r["paragraphs"] for r in map(json.loads, open(o.chapters, encoding="utf-8"))
            if r["book"] == book}
    todo = [c for c in sorted(a) if a[c].get("story") and (c in b or o.b == "second")]
    people, listed, main_of = "", set(), {}
    language = LANGUAGE.format(o.language) if o.language else ""
    if o.people:
        with open(o.people, encoding="utf-8") as f:
            lines = f.read()
        people, listed = people_note(lines, " ".join(p for c in text for p in text[c]))
        if o.language:      # an epithet (रघुनन्दन) is as sure as the name; an English "the Count" is not
            main_of = list_names(lines)
            for c in todo:
                join_people(a[c], main_of)
    read = []
    if o.b == "second":
        b, read = second_read(o.reader, a, text, todo, o.effort, people, language)
        with open(o.out + ".second", "w", encoding="utf-8") as f:   # can be passed as B in a rerun
            f.writelines(json.dumps({"chapter": c, **b[c]}, ensure_ascii=False) + "\n" for c in sorted(b))
    for c in todo:
        join_people(b[c], main_of)
    names = pair_names(a, b, todo)
    later, seen = later_names(text), {x["name"] for r in before.values() for x in r.get("characters") or []}
    sect = {}
    packs, cur, n = [], [], 0
    for c in todo:
        t, doubt = packet(c, a[c], b[c], text[c], names, seen)
        seen |= {x["name"] for x in a[c].get("characters") or []}
        sect[c] = I.split_sections(text[c])
        if len(sect[c]) > 1:
            t += "\nsections: " + "; ".join(f"{k} = paragraphs {x}-{y}" for k, (x, y) in enumerate(sect[c], 1))
        early = sorted({w for x in a[c].get("characters") or [] for m in (x["name"], *(x.get("aliases") or []))
                        for w in too_early(m, later[c])}
                       | {w for x in a[c].get("sections") or [] for w in too_early(x["summary"], later[c])})
        if early:
            t += "\nnot yet: " + ", ".join(early)
        k = len(words(t))
        if cur and n + k > o.words:
            packs.append(cur)
            cur, n = [], 0
        cur.append((c, t, doubt))
        n += k
    if cur:
        packs.append(cur)
    prompts = [people + cast_list([x for c, _, _ in p for x in (a[c], b[c])], names)
               + earlier_people({**before, **{c: a[c] for c in todo if c < p[0][0]}}, text) + "\n\n"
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
            raw, st = ask(o.model, prompts[i], o.effort, SYSTEM + language)
            stats.append(st)
            try:
                return parse(raw), stats
            except ValueError as e:
                last = e
                with open(o.out + ".bad", "a", encoding="utf-8") as f:
                    f.write(f"{e}\n{raw}\n")
        print(f"  call {i} unusable twice: {last}", file=sys.stderr)
        return None, stats

    with concurrent.futures.ThreadPoolExecutor(3) as ex:
        res = list(ex.map(run, range(len(prompts))))
    done, kept = 0, []
    same = [[re.sub(r": .*", "", x) if isinstance(x, str) else x for x in g] for r, _ in res   # "Darnay: Lucie's husband"
            for g in (r or {}).get("same", [])
            if isinstance(g, list) and len(g) > 1 and all(isinstance(x, str) for x in g)]
    settled = {v for r in before.values() for v in (r.get("speakers") or {}).values()}
    so_far = " ".join(p for c in sorted(text) if c <= max(todo) for p in text[c])
    cast = {x["name"] for r in (*a.values(), *before.values()) for x in r.get("characters") or []}
    same = [[n] + [x for x in g if x != n] if (n := next((x for x in g if x in listed), None))
            else keep_settled(g, settled, so_far, cast) for g in same]
    same = [g for g in ([g[0]] + [x for x in g[1:] if not clash(g[0], x)] for g in same) if len(g) > 1]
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
                    if isinstance(g, list) and len(g) >= 2 and g[0] in doubt and isinstance(g[1], str):
                        v = g[1].strip()
                        if v.lower() in NOBODY:
                            rec["speakers"].pop(str(g[0]), None)
                            done += 1
                            continue
                        rec["speakers"][str(g[0])] = main_name.get(re.sub(r"^the ", "", v.lower()), v)
                        done += 1
                people = [[x["name"], *(x.get("aliases") or [])] for r in a.values()
                          for x in r.get("characters") or []]
                rec["summary"] = hold_back(rec["summary"], later[c], people)
                rows = {g[0]: hold_back(g[1].strip(), later[c], people)
                        for g in (row[3] if len(row) > 3 and isinstance(row[3], list) else [])
                        if isinstance(g, list) and len(g) == 2 and isinstance(g[1], str) and g[1].strip()}
                if len(sect[c]) == 1:
                    rec["sections"] = [{"end": sect[c][0][1], "summary": rec["summary"]}]
                elif set(rows) == set(range(1, len(sect[c]) + 1)):
                    rec["sections"] = [{"end": e, "summary": I._trim_section(rows[k])}
                                       for k, (_, e) in enumerate(sect[c], 1)]
                else:
                    print(f"  chapter {c}: {len(rows)} of {len(sect[c])} sections, the first read's are kept",
                          file=sys.stderr)
                left = [w for t in (rec["summary"], *(x["summary"] for x in rec["sections"]))
                        for w in too_early(t, later[c])]
                if left:
                    print(f"  chapter {c}: names not in the book yet: {left}", file=sys.stderr)
                rec["edited_by"] = o.model
            join_people(rec, main_of)
            join_people(rec, join)
            rec["speakers"].update(carry_on(rec["speakers"], text[c]))
            rec["speakers"].update(one_teller(rec["speakers"], text[c]))
            rec["same_names"] = same
            a[c] = rec
    for r in before.values():
        join_people(r, join)
    a.update(before)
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
