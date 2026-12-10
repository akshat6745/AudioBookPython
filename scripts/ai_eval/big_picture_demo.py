"""Big-picture questions before and after the arcs/timeline route, on the
local snapshot: the same question at the same position, answered once through
the old search path (big_picture=False) and once through the new one.

    LOCAL_DATA_DIR=local/snapshot AI_DB_PATH=local/ai.sqlite PYTHONPATH=. \\
        python scripts/ai_eval/big_picture_demo.py [--model cli:haiku]

Writes downloads/ai_eval/big_picture_demo.md with both answers and both
packet sizes (words sent to the chat model). Exits 1 if any request went to
cloudflare.com.
"""
import argparse
import asyncio
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ask_eval import ClaudeCLIChat, Recorder  # noqa: E402
from build_story_arcs import CF_REQUESTS, _CountCloudflare  # noqa: E402

CASES = [
    ("dreadgod-cradle-book-11", 22, 5, "Give me Lindon's entire character development so far."),
    ("dreadgod-cradle-book-11", 22, 5, "How has Yerin changed over the story so far?"),
    ("the-final-empire", 14, 5, "Summarise the story so far."),
    ("the-final-empire", 14, 5, "How has Vin changed so far?"),
]
OUT = os.path.join(os.path.dirname(__file__), "..", "..", "downloads", "ai_eval", "big_picture_demo.md")


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="cli:haiku")
    ap.add_argument("--embed", default="qwen3-embedding:0.6b")
    a = ap.parse_args()
    if not os.environ.get("LOCAL_DATA_DIR") or not os.environ.get("AI_DB_PATH"):
        sys.exit("set LOCAL_DATA_DIR (snapshot) and AI_DB_PATH")
    handler = _CountCloudflare()
    for name in ("httpx", "botocore", "urllib3"):
        logging.getLogger(name).setLevel(logging.DEBUG)
        logging.getLogger(name).addHandler(handler)

    from app.core.d1_client import get_ai_db, get_d1_client
    from app.services.ai import ask
    from app.services.ai.provider import OpenAICompatEmbed
    from app.services.cloudflare_service import get_chapter_paragraphs

    chat = Recorder(ClaudeCLIChat(a.model[4:]) if a.model.startswith("cli:") else None)
    embed = OpenAICompatEmbed("http://127.0.0.1:11434/v1", a.embed) if a.embed else None
    ai_db, d1 = get_ai_db(), get_d1_client()
    lines = ["# Big-picture questions: before vs after", "",
             f"Chat model: {a.model}. Local snapshot; same position and question for both.", ""]
    for book, ch, para, q in CASES:
        lines += [f"## {book}, chapter {ch}: {q}", ""]
        for label, big in (("Before (search path)", False), ("After (arcs + timeline)", True)):
            r = await ask.ask(ai_db=ai_db, d1=d1, chat=chat, novel_id=book, user_id="demo",
                              pos=ask.Position(ch, para), question=q, history=[],
                              read_paragraphs=get_chapter_paragraphs, daily_limit=10**9,
                              use_cache=False, embed=embed, big_picture=big)
            words = len(chat.last_prompt.split())
            lines += [f"**{label}** (packet {words} words)", "", r.answer, ""]
            print(f"{book} ch{ch} {'after ' if big else 'before'} {words:5} words | {r.answer[:110]}",
                  flush=True)
            if big:
                lines += ["<details><summary>Packet sent</summary>", "", "```",
                          chat.last_prompt, "```", "</details>", ""]
    open(OUT, "w").write("\n".join(lines))
    print(f"\nwrote {os.path.abspath(OUT)}\ncloudflare.com requests: {len(CF_REQUESTS)}")
    if CF_REQUESTS:
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
