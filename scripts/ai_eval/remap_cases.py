"""Move Ask test cases to their paragraph's new position after a re-upload
(scripts/reupload_novels.py): the old text comes from its backup, the new
from storage; the case keeps pointing at the same paragraph of the story.

    PYTHONPATH=. python scripts/ai_eval/remap_cases.py [--apply]
"""
import asyncio
import difflib
import json
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(".env")
ROOT = Path(__file__).resolve().parents[2]
CASES = ROOT / "scripts" / "ai_eval" / "ask_cases.json"
BACKUPS = ROOT / "downloads" / "reupload_backup"


def oldest_backup(slug: str) -> dict | None:
    """The text before any re-upload: the earliest backup of the book."""
    dirs = sorted(p.parent for p in (BACKUPS / slug).glob("*/text.json"))
    if not dirs:
        return None
    first = [d for d in dirs if d.name == "first-run"] or dirs
    return {int(k): v for k, v in json.loads((first[0] / "text.json").read_text()).items()}


async def main(apply: bool) -> None:
    from app.core.d1_client import get_d1_client
    from app.services.cloudflare_service import get_chapter_paragraphs
    d1 = get_d1_client()
    data = json.loads(CASES.read_text())
    new_text: dict[str, list[tuple[int, list[str]]]] = {}
    moved = 0
    for c in data["cases"]:
        old = oldest_backup(c["novel"])
        if old is None:
            continue
        if c["novel"] not in new_text:
            rows = await d1.query("SELECT chapter_number, r2_content_path FROM chapters WHERE novel_id = ? "
                                  "ORDER BY chapter_number", [c["novel"]])
            new_text[c["novel"]] = [(r["chapter_number"], list(get_chapter_paragraphs(r["r2_content_path"])))
                                    for r in rows]
        paras = old.get(c["chapter"], [])
        if not paras:
            print(f"{c['id']:22} old chapter {c['chapter']} not in backup")
            continue
        text = paras[min(c["paragraph"], len(paras) - 1)]
        hits = [(n, i) for n, ps in new_text[c["novel"]] for i, p in enumerate(ps) if p == text]
        if not hits:   # an edition edit: the closest paragraph, if nearly the same
            best = max(((difflib.SequenceMatcher(None, text, p).ratio(), n, i)
                        for n, ps in new_text[c["novel"]] if abs(n - c["chapter"]) <= 10
                        for i, p in enumerate(ps)), default=(0, 0, 0))
            if best[0] >= 0.9:
                hits = [(best[1], best[2])]
        if not hits:
            print(f"{c['id']:22} paragraph not found: {text[:60]}")
            continue
        n, i = min(hits, key=lambda h: abs(h[0] - c["chapter"]))
        if (n, i) != (c["chapter"], c["paragraph"]):
            print(f"{c['id']:22} ch{c['chapter']}:{c['paragraph']} -> ch{n}:{i}")
            c["chapter"], c["paragraph"] = n, i
            moved += 1
    await d1.close()
    if apply:
        CASES.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    print(f"{moved} cases moved" + ("" if apply else " (dry run)"))


if __name__ == "__main__":
    asyncio.run(main("--apply" in sys.argv))
