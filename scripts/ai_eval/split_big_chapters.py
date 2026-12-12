"""Cut over-long 'chapters' (an epub without chapter markup parses into a few
27k-word blocks) into chapter-sized chunks at heading-like lines, for local
analysis only. Heading = a short all-caps line without sentence punctuation.
Chunks are merged to at least MIN_WORDS and split at the nearest paragraph
break past MAX_WORDS. The paragraph text is untouched; only the chapter
boundaries (and so the paragraph numbering) are new.

    python3 scripts/ai_eval/split_big_chapters.py IN.jsonl OUT.jsonl
"""
import json
import re
import sys

MIN_WORDS, MAX_WORDS = 2500, 9000


def is_heading(p: str, prev: str) -> bool:
    t = p.strip()
    if not (3 <= len(t) <= 40) or len(t.split()) > 5 or not t.isupper() or re.search(r"[.!?:;,]$", t):
        return False
    return not (prev.strip().isupper() and len(prev.strip()) <= 60)   # second line of a caption block


def main(src, dst):
    rows = [json.loads(line) for line in open(src, encoding="utf-8")]
    book, title = rows[0]["book"], rows[0]["title"]
    paras, italic = [], set()
    for r in rows:
        off = len(paras)
        paras += r["paragraphs"]
        italic |= {off + i for i in r.get("italic", [])}
    words = [len(p.split()) for p in paras]
    starts = [0] + [i for i in range(1, len(paras)) if is_heading(paras[i], paras[i - 1])]
    chunks, cur = [], [0, 0]       # [start, size]
    bounds = starts + [len(paras)]
    segs = list(zip(bounds, bounds[1:]))
    out, size, begin = [], 0, 0
    for a, b in segs:
        w = sum(words[a:b])
        if size >= MIN_WORDS:
            out.append((begin, a))
            begin, size = a, 0
        size += w
    out.append((begin, len(paras)))
    final = []
    for a, b in out:             # split what is still too long, at paragraph breaks
        total = sum(words[a:b])
        n = max(1, round(total / MAX_WORDS + 0.49))
        step, start, acc = total / n, a, 0
        for i in range(a, b):
            acc += words[i]
            if acc >= step and len(final) < 10 ** 6 and i + 1 < b and n > 1 and acc >= step:
                final.append((start, i + 1)); start, acc = i + 1, 0
        final.append((start, b))
    with open(dst, "w", encoding="utf-8") as f:
        for k, (a, b) in enumerate(final, 1):
            head = next((paras[i].strip() for i in range(a, min(b, a + 3)) if is_heading(paras[i], "")), "")
            f.write(json.dumps({"book": book, "title": title, "chapter": k,
                                "chapter_title": head.title() if head else f"Part {k}",
                                "paragraphs": paras[a:b],
                                "italic": [i - a for i in sorted(italic) if a <= i < b]},
                               ensure_ascii=False) + "\n")
    ws = [sum(words[a:b]) for a, b in final]
    print(f"{book}: {len(rows)} blocks -> {len(final)} chapters, {sum(ws)} words, "
          f"min {min(ws)} max {max(ws)}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
