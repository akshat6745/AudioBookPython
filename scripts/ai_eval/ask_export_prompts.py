"""Build the exact Ask prompts for every test case (search, notes, facts,
everything up to the model call) without calling a model, so several chat
models can answer identical prompts on Kaggle (run_eval.py EVAL_MODE=chat).

    AI_DB_PATH=local/ai.sqlite PYTHONPATH=. python scripts/ai_eval/ask_export_prompts.py OUT_DIR

Writes OUT_DIR/chat_prompts.jsonl ({id, system, messages, max_tokens}) and
OUT_DIR/glossary.jsonl (cases answered from stored facts, no model).
Then compare with scripts/ai_eval/ask_compare.py.
"""
import asyncio
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from ask_eval import CASES  # noqa: E402


class Capture:
    name, model = "self_hosted", "capture"   # no per-call cost: passes the AI budget check

    def __init__(self):
        self.last = None

    async def chat(self, system, messages, max_tokens):
        from app.services.ai.provider import Usage
        self.last = {"system": system, "messages": messages, "max_tokens": max_tokens}
        return "(captured)", Usage("capture", 0)


async def main(out_dir: str) -> None:
    from app.core.d1_client import get_ai_db, get_d1_client
    from app.services.ai import ask
    from app.services.ai.provider import OpenAICompatEmbed
    from app.services.cloudflare_service import get_chapter_paragraphs

    embed_model = os.environ.get("AI_EMBED_MODEL", "qwen3-embedding:0.6b")
    url = os.environ.get("AI_CHAT_URL", "http://127.0.0.1:11434/v1")
    embed = OpenAICompatEmbed(url, embed_model)
    ai_db, d1 = get_ai_db(), get_d1_client()
    os.makedirs(out_dir, exist_ok=True)
    n_model = n_gloss = 0
    with open(os.path.join(out_dir, "chat_prompts.jsonl"), "w", encoding="utf-8") as fp, \
            open(os.path.join(out_dir, "glossary.jsonl"), "w", encoding="utf-8") as fg:
        for c in json.load(open(CASES))["cases"]:
            cap = Capture()
            r = await ask.ask(ai_db=ai_db, d1=d1, chat=cap, novel_id=c["novel"], user_id="eval",
                              pos=ask.Position(c["chapter"], c["paragraph"]),
                              question=c["question"], history=c.get("history", []),
                              read_paragraphs=get_chapter_paragraphs, daily_limit=10**9,
                              use_cache=False, embed=embed)
            if r.source == "model":
                fp.write(json.dumps({"id": c["id"], **cap.last}, ensure_ascii=False) + "\n")
                n_model += 1
            else:
                fg.write(json.dumps({"id": c["id"], "answer": r.answer}, ensure_ascii=False) + "\n")
                n_gloss += 1
            print(f"{c['id']:20} {r.source}", flush=True)
    print(f"{n_model} prompts, {n_gloss} glossary answers -> {out_dir}")


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1]))
