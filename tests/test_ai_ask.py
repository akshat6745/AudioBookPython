"""Ask the book: answers use only the story before the asker's position."""

import json
import sys
from pathlib import Path

import pytest
from fastapi import HTTPException

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ai_fakes import SqliteD1, run  # noqa: E402

from app.api import ai as ai_api  # noqa: E402
from app.api.deps import AuthenticatedUser  # noqa: E402
from app.core.settings import settings  # noqa: E402
from app.services.ai import ask as ask_service  # noqa: E402
from app.services.ai.provider import Usage  # noqa: E402

TEXT = {
    1: ["Mara came to the city of Vell in the rain.", "Old Tomas kept the gate."],
    2: ["Mara learned the bell rings twice at dusk.", "She hid the letter in her boot."],
    3: ["Mara opened the letter.", "It named her sister as the thief.",
        "SECRET: Tomas is the king in disguise.", "SECRET: the city burns."],
    4: ["SECRET: Mara is crowned queen.", "SECRET: the bell was a signal."],
}


class FakeChat:
    name = "self_hosted"
    model = "fake-qwen"

    def __init__(self, fail=False):
        self.calls = []
        self.fail = fail

    async def chat(self, system, messages, max_tokens):
        self.calls.append({"system": system, "messages": messages})
        if self.fail:
            raise RuntimeError("connection refused")
        return "Mara hid the letter in her boot.", Usage("self_hosted", 120)


@pytest.fixture
def env(monkeypatch):
    d1 = SqliteD1()
    d1.db.execute("INSERT INTO users (id, username, password, plan) VALUES ('u1', 'reader', 'x', 'pro')")
    d1.db.execute("INSERT INTO novels (id, title, is_public) VALUES ('book', 'Book', 1)")
    for n in TEXT:
        d1.db.execute("INSERT INTO chapters (id, novel_id, chapter_number, title, r2_content_path) "
                      "VALUES (?, 'book', ?, ?, ?)", [f"c{n}", n, f"Chapter {n}", f"k{n}"])
    cast = {1: [{"name": "Mara", "aliases": [], "role": "a courier",
                 "facts": ["came to Vell in the rain"]},
                {"name": "Tomas", "aliases": ["Old Tomas", "old Tomas"], "role": "the gate guard",
                 "facts": ["kept the gate of Vell"]}],
            2: [{"name": "Mara", "aliases": [], "role": "courier",
                 "facts": ["hid the letter in her boot"]},
                {"name": "Ivo", "aliases": [], "role": "a baker"}],
            3: [{"name": "Tomas", "aliases": [], "role": "SECRET king in disguise"}]}
    for n in (1, 2, 3, 4):
        d1.db.execute(
            "INSERT INTO chapter_insights (novel_id, chapter_number, summary, sections, characters, "
            "speakers, mood_tags, model, prompt_version) VALUES ('book', ?, ?, ?, ?, '{}', '[]', 'm', 3)",
            [n, f"Summary {n}." + (" SECRET." if n >= 3 else ""),
             json.dumps([{"end": 1, "summary": f"Ch{n} start."},
                         {"end": 3, "summary": f"SECRET ch{n} end."}]),
             json.dumps(cast.get(n, []))])
    d1.db.commit()
    chat = FakeChat()
    monkeypatch.setattr(ai_api, "get_d1_client", lambda: d1)
    monkeypatch.setattr(ai_api, "get_ai_db", lambda: d1)
    monkeypatch.setattr(ai_api, "get_chat_provider", lambda: chat)
    monkeypatch.setattr(ai_api, "_read_paragraphs", lambda key: tuple(TEXT[int(key[1:])]))
    monkeypatch.setattr(settings, "AI_FEATURES", "recap,ask", raising=False)
    monkeypatch.setattr(settings, "AI_ASK_DAILY_LIMIT", 10, raising=False)
    monkeypatch.setattr(settings, "AI_ASKS_PER_MINUTE_PER_USER", 0)  # tests/test_ai_rate.py
    return d1, chat


def _at(d1, chapter, paragraph):
    d1.db.execute("INSERT OR REPLACE INTO user_progress (user_id, novel_id, chapter_number, "
                  "paragraph_index) VALUES ('u1', 'book', ?, ?)", [chapter, paragraph])
    d1.db.commit()


def _ask(question, history=(), spoilers=False):
    req = ai_api.AskRequest(novel="book", question=question, spoilers=spoilers,
                            history=[ai_api.AskTurn(**t) for t in history])
    return run(ai_api.ai_ask(req, caller=AuthenticatedUser(id="u1", username="reader")))


def _sent(chat):
    return json.dumps(chat.calls[-1]["messages"])


def test_model_sees_only_the_story_before_the_position(env):
    d1, chat = env
    _at(d1, 3, 1)  # heard "Mara opened the letter." and "It named her sister..."
    out = _ask("Where did Mara hide the letter about the bell and the city?")
    assert out["source"] == "model" and out["answer"].startswith("Mara hid")
    sent = _sent(chat)
    assert "She hid the letter in her boot." in sent       # retrieved from chapter 2
    assert "It named her sister as the thief." in sent    # just heard
    assert "Summary 2." in sent and "Ch3 start." not in sent  # section ends at 1, not < 1
    assert "SECRET" not in sent                            # later paragraphs/chapters/sections
    assert d1.rows("SELECT asks FROM ai_quota")[0]["asks"] == 1
    assert d1.rows("SELECT units FROM ai_usage WHERE provider = 'self_hosted'")[0]["units"] == 120


def test_spoilers_on_give_the_model_the_whole_book(env):
    d1, chat = env
    _at(d1, 2, 0)
    out = _ask("Is Mara crowned queen at the end?", spoilers=True)
    assert out["spoilers"] is True and out["position"] == {"chapter": 2, "paragraph": 0}
    sent, system = _sent(chat), chat.calls[-1]["system"]
    assert "Mara is crowned queen" in sent and "Summary 4." in sent  # past the position
    assert "Spoilers are on" in sent and "Mara came to the city" in sent  # just heard: ch 1-2
    assert "turned spoilers on" in system and "never hint" not in system
    # The same question without spoilers is a different cache entry and stays safe.
    _ask("Is Mara crowned queen at the end?")
    assert "SECRET" not in _sent(chat) and "never hint" in chat.calls[-1]["system"]
    assert len(chat.calls) == 2


def test_spoiler_prompts_drop_only_the_spoiler_rules():
    for safe, spoil in ((ask_service.SYSTEM, ask_service.SPOILER_SYSTEM),
                        (ask_service.BIG_SYSTEM, ask_service.BIG_SPOILER_SYSTEM)):
        assert "never hint" in safe and "never hint" not in spoil
        assert "can't be answered with No" not in spoil
        assert "Use ONLY the notes and excerpts given" in spoil
        assert spoil.endswith("no lists, no headings.") and "Passages are separate extracts" in spoil


def test_index_covers_only_chapters_up_to_the_position(env):
    d1, chat = env
    _at(d1, 2, 0)
    _ask("What about the bell?")
    assert {r["chapter_number"] for r in d1.rows("SELECT chapter_number FROM chunk_done WHERE kind = 'fts'")} == {1, 2}
    assert "SECRET" not in _sent(chat)


def test_glossary_answers_without_the_model(env):
    d1, chat = env
    _at(d1, 3, 3)
    out = _ask("Who is Tomas?")
    assert out["source"] == "glossary"
    assert out["answer"] == ("Tomas: the gate guard. kept the gate of Vell. Also called Old Tomas. "
                             "First appears in Chapter 1.")
    assert chat.calls == [] and d1.rows("SELECT count(*) AS n FROM ai_usage")[0]["n"] == 0


def test_same_question_same_place_is_cached(env):
    d1, chat = env
    _at(d1, 2, 1)
    _ask("Why did she hide the letter?")
    out = _ask("why did she hide the letter")
    assert out["source"] == "cache" and len(chat.calls) == 1
    _at(d1, 2, 0)  # an earlier position must not reuse an answer made later
    assert _ask("Why did she hide the letter?")["source"] == "model"


def test_follow_ups_send_history_and_skip_the_cache(env):
    d1, chat = env
    _at(d1, 2, 1)
    _ask("And why there?", history=[{"question": "Where is the letter?", "answer": "In her boot."}])
    roles = [m["role"] for m in chat.calls[-1]["messages"]]
    assert roles == ["user", "assistant", "user"]
    assert d1.rows("SELECT count(*) AS n FROM ai_answers")[0]["n"] == 0


def test_daily_quota(env, monkeypatch):
    d1, chat = env
    monkeypatch.setattr(settings, "AI_ASK_DAILY_LIMIT", 1, raising=False)
    _at(d1, 2, 1)
    _ask("Where is the letter?")
    with pytest.raises(HTTPException) as e:
        _ask("What rings at dusk?")
    assert e.value.status_code == 429
    assert _ask("Who is Mara?")["source"] == "glossary"  # free answers still work


def test_model_down_is_503_but_glossary_still_answers(env, monkeypatch):
    d1, _ = env
    monkeypatch.setattr(ai_api, "get_chat_provider", lambda: FakeChat(fail=True))
    _at(d1, 2, 1)
    with pytest.raises(HTTPException) as e:
        _ask("Where is the letter?")
    assert e.value.status_code == 503
    assert d1.rows("SELECT TOTAL(asks) AS n FROM ai_quota")[0]["n"] == 0  # not charged
    monkeypatch.setattr(ai_api, "get_chat_provider", lambda: None)
    assert _ask("Who is Mara?")["source"] == "glossary"


def test_needs_progress_and_the_feature_flag(env, monkeypatch):
    with pytest.raises(HTTPException) as e:
        _ask("Who is Mara?")
    assert e.value.status_code == 409
    monkeypatch.setattr(settings, "AI_FEATURES", "recap", raising=False)
    with pytest.raises(HTTPException) as e:
        _ask("Who is Mara?")
    assert e.value.status_code == 404


def test_keywords_and_glossary_pattern():
    assert ask_service.keywords("Who is the Lord Ruler and why does he matter?") == [
        "lord", "ruler", "matter"]
    assert ask_service.fts_query("what?") is None
    assert ask_service._GLOSSARY.match("What's a Mistborn?").group(1) == "Mistborn"
    assert ask_service._GLOSSARY.match("who was the Survivor").group(1) == "Survivor"


def _chat_with(reply: dict):
    import httpx
    from app.services.ai.provider import OpenAICompatChat
    transport = httpx.MockTransport(lambda req: httpx.Response(200, json=reply))
    return OpenAICompatChat("http://model/v1", "qwen3:4b-instruct",
                            http=httpx.AsyncClient(transport=transport))


def test_chat_provider_trims_a_cut_off_answer_and_rejects_empty_ones():
    from app.services.ai.provider import InvalidOutput
    cut = {"choices": [{"finish_reason": "length", "message": {
        "content": "<think></think>Vin trusted him. He saved her from Camon and"}}],
           "usage": {"prompt_tokens": 10, "completion_tokens": 5}}
    text, usage = run(_chat_with(cut).chat("s", [{"role": "user", "content": "q"}], 50))
    assert text == "Vin trusted him." and usage.units == 15
    empty = {"choices": [{"finish_reason": "length", "message": {"content": ""}}]}
    with pytest.raises(InvalidOutput, match="reasoning model"):
        run(_chat_with(empty).chat("s", [{"role": "user", "content": "q"}], 50))


def test_free_accounts_get_a_few_questions_a_day_then_pro(env, monkeypatch):
    d1, chat = env
    _at(d1, 3, 1)
    d1.db.execute("UPDATE users SET plan = 'free' WHERE id = 'u1'")
    d1.db.commit()
    me = AuthenticatedUser(id="u1", username="reader")
    monkeypatch.setattr(settings, "AI_FREE_ASK_DAILY_LIMIT", 2)
    assert run(ai_api.ai_status(caller=me))["free_asks_left"] == 2
    assert _ask("Where did Mara hide the letter?")["source"] == "model"
    assert _ask("Who rang the bell in the city?")["source"] == "model"
    assert run(ai_api.ai_status(caller=me))["free_asks_left"] == 0
    calls = len(chat.calls)
    with pytest.raises(HTTPException) as e:
        _ask("Who is Kell?")
    assert e.value.status_code == 402 and "today's 2 free" in e.value.detail and len(chat.calls) == calls
    # A new day gives them back.
    d1.db.execute("UPDATE ai_quota SET day = '2000-01-01' WHERE user_id = 'u1'")
    d1.db.commit()
    assert run(ai_api.ai_status(caller=me))["free_asks_left"] == 2
    assert _ask("Who is Kell?")["source"] == "model"
    monkeypatch.setattr(settings, "AI_FREE_ASK_DAILY_LIMIT", 0)
    with pytest.raises(HTTPException) as e:
        _ask("Who is Kell?")
    assert e.value.status_code == 402
    assert run(ai_api.ai_status(caller=me))["ask_daily_limit"] == 0
    d1.db.execute("UPDATE users SET plan = 'pro' WHERE id = 'u1'")
    d1.db.commit()
    assert _ask("Who sent the letter to Mara?")["source"] == "model"
    assert run(ai_api.ai_status(caller=me)) == {"features": ["ask", "recap"], "plan": "pro",
                                                "ask_daily_limit": 10, "free_asks_left": None}


def test_the_owner_has_no_daily_cap(env, monkeypatch):
    d1, chat = env
    _at(d1, 3, 1)
    d1.db.execute("UPDATE users SET plan = 'free' WHERE id = 'u1'")
    d1.db.commit()
    monkeypatch.setattr(settings, "AI_FREE_ASK_DAILY_LIMIT", 1)
    monkeypatch.setattr(settings, "AI_UNLIMITED_USERS", "someone, reader")
    for q in ["Where did Mara hide the letter?", "Who rang the bell in the city?", "Who is Kell?"]:
        assert _ask(q)["source"] == "model"
    me = AuthenticatedUser(id="u1", username="reader")
    assert run(ai_api.ai_status(caller=me)) == {"features": ["ask", "recap"], "plan": "pro",
                                                "ask_daily_limit": None, "free_asks_left": None}
    monkeypatch.setattr(settings, "AI_UNLIMITED_USERS", "")
    monkeypatch.setattr(settings, "ADMIN_USERS", "reader")   # admins have no cap either
    assert run(ai_api.ai_status(caller=me))["ask_daily_limit"] is None
    monkeypatch.setattr(settings, "ADMIN_USERS", "Reader")   # capitals count
    with pytest.raises(HTTPException) as e:
        _ask("Who sent the letter to Mara?")
    assert e.value.status_code == 402


def test_hosted_chat_api_gets_its_key_and_embeddings_can_live_elsewhere(monkeypatch):
    """Gemini's OpenAI-compatible API: the key and reasoning_effort reach the
    chat call; a separate embed server never sees the chat key."""
    import httpx
    from app.services.ai import provider
    gem = "https://generativelanguage.googleapis.com/v1beta/openai"
    monkeypatch.setattr(settings, "AI_CHAT_PROVIDER", "local", raising=False)
    monkeypatch.setattr(settings, "AI_CHAT_URL", gem, raising=False)
    monkeypatch.setattr(settings, "AI_CHAT_MODEL", "gemini-flash-lite", raising=False)
    monkeypatch.setattr(settings, "AI_CHAT_API_KEY", "k-test", raising=False)
    monkeypatch.setattr(settings, "AI_CHAT_REASONING_EFFORT", "none", raising=False)
    monkeypatch.setattr(settings, "AI_EMBED_MODEL", "qwen3-embedding:0.6b", raising=False)
    monkeypatch.setattr(settings, "AI_EMBED_URL", "http://127.0.0.1:11434/v1", raising=False)
    seen = []

    def handler(req):
        seen.append(req)
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop",
                                          "message": {"content": "Holmes."}}]})
    chat = provider.get_chat_provider()
    chat._http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    text, _ = run(chat.chat("s", [{"role": "user", "content": "q"}], 50))
    body = json.loads(seen[0].content)
    assert text == "Holmes." and str(seen[0].url) == gem + "/chat/completions"
    assert seen[0].headers["authorization"] == "Bearer k-test"
    assert body["reasoning_effort"] == "none" and body["model"] == "gemini-flash-lite"
    embed = provider.get_embed_provider()
    assert embed.base_url == "http://127.0.0.1:11434/v1" and embed._headers == {}
    monkeypatch.setattr(settings, "AI_EMBED_URL", None, raising=False)
    assert provider.get_embed_provider()._headers == {"Authorization": "Bearer k-test"}


def test_passages_have_context_and_say_who_speaks(env, monkeypatch):
    """The Reen mix-up: "My brother caught her..." is Kelsier's line about his
    own brother; out of context a small model pinned it on Vin's brother."""
    d1, chat = env
    text = {**TEXT, 2: ["Kelsier smiled at the crew.",
                        "“Vin is new. My brother caught her Soothing his emotions.”",
                        "Vin looked away.", "Later that night the bell rang.",
                        "“I was raised by my half brother, Reen,” Vin said."]}
    monkeypatch.setattr(ai_api, "_read_paragraphs", lambda key: tuple(text[int(key[1:])]))
    d1.db.execute("UPDATE chapter_insights SET speakers = ? WHERE chapter_number = 2",
                  [json.dumps({"1": "Kelsier", "4": "Vin"})])
    d1.db.execute("UPDATE chapters SET title = '1' WHERE chapter_number = 2")  # the book's numbering
    d1.db.commit()
    _at(d1, 3, 0)
    out = _ask("Who is the brother of Vin?")
    sent = chat.calls[-1]["messages"][-1]["content"]
    assert "(Kelsier says) “Vin is new. My brother caught her" in sent
    assert "Kelsier smiled at the crew." in sent and "Vin looked away." in sent  # neighbours
    assert "(Vin says) “I was raised by my half brother, Reen,”" in sent
    assert "[Chapter 1]" in sent and "The listener is in Chapter 3." in sent
    assert out["chapterLabels"][out["chapters"].index(2)] == "Chapter 1"
    assert "never combine facts from different passages" in chat.calls[-1]["system"]


def test_passages_stop_at_the_position(env):
    d1, chat = env
    _at(d1, 3, 1)  # paragraph 2 of chapter 3 is a SECRET line right after a hit
    _ask("What did the letter name?")
    assert "It named her sister as the thief." in _sent(chat)
    assert "SECRET" not in _sent(chat)


def test_glossary_needs_stored_facts(env):
    d1, chat = env
    _at(d1, 3, 3)
    assert _ask("Who is Ivo?")["source"] == "model"  # role only: too thin to answer alone
    out = _ask("Who is Mara?")
    assert out["source"] == "glossary" and "hid the letter in her boot" in out["answer"]


def test_chunks_group_short_paragraphs_and_split_long_runs():
    words = lambda n: " ".join(["w"] * n)  # noqa: E731
    paras = [words(10)] * 20 + ["", words(400), words(60)]
    chunks = ask_service.chunk_ranges(paras)
    assert chunks[0] == (0, 14)  # 15 short paragraphs reach ~150 words
    assert (21, 21) in chunks    # a very long paragraph stands alone
    covered = [i for a, b in chunks for i in range(a, b + 1) if paras[i]]
    assert covered == [i for i, p in enumerate(paras) if p]  # every paragraph, once


def test_follow_up_is_searched_with_the_previous_turn(env, monkeypatch):
    d1, chat = env
    seen = {}

    async def spy(ai_db, novel_id, question, pos, embed=None, cast=None, notes=None, **kw):
        seen["q"] = question
        return []

    monkeypatch.setattr(ask_service, "retrieve", spy)
    _at(d1, 2, 1)
    _ask("What did he hide?", history=[{"question": "Who keeps the gate?", "answer": "Old Tomas."}])
    assert "Who keeps the gate?" in seen["q"] and "Old Tomas." in seen["q"]


def test_named_characters_get_relevant_facts_first():
    c = {"name": "Kelsier", "facts": ["Kelsier's brother is Marsh"] + [f"did thing {i}" for i in range(20)]}
    shown = ask_service._facts_for(c, "Who is Kelsier's brother?", asked_about=True)
    assert shown[0] == "Kelsier's brother is Marsh" and len(shown) == ask_service.NAMED_FACTS
    assert ask_service._facts_for(c, "x", asked_about=False) == c["facts"][-ask_service.FACTS_PER_CHARACTER:]


class _FakeEmbed:
    """Bag-of-words vectors: enough to rank notes by shared words."""
    model = "fake-embed"
    VOCAB = ["parents", "death", "letter", "boot", "gate", "bell", "sister", "thief", "secret", "king"]

    async def embed(self, texts):
        out = []
        for t in texts:
            v = [float(w in t.lower()) for w in self.VOCAB]
            n = sum(x * x for x in v) ** 0.5 or 1.0
            out.append([x / n for x in v])
        return out


def test_notes_come_from_sections_before_the_position(env):
    d1, _ = env
    d1.db.execute("UPDATE chapter_insights SET sections = ? WHERE chapter_number = 2",
                  [json.dumps([{"end": 0, "summary": "Mara learns about the bell."},
                               {"end": 1, "summary": "Mara hides the letter in her boot."}])])
    d1.db.commit()
    notes = run(ask_service.relevant_notes(d1, _FakeEmbed(), "book", "Where is the letter?",
                                           ask_service.Position(3, 1)))
    assert notes[0]["text"] == "Mara hides the letter in her boot." and notes[0]["start_index"] == 1
    # Chapter 3's SECRET section ends at 3 (after paragraph 1); chapter 4 is ahead.
    assert not [n for n in notes if n["chapter_number"] >= 3 and "SECRET" in n["text"]]
    assert all(n["chapter_number"] <= 3 for n in notes)
    # Inside chapter 3 only sections that ended before the paragraph count.
    later = run(ask_service.relevant_notes(d1, _FakeEmbed(), "book", "secret king",
                                           ask_service.Position(3, 2), limit=50))
    assert [n["text"] for n in later if n["chapter_number"] == 3] == ["Ch3 start."]


def test_possessive_names_match_the_character():
    assert ask_service.keywords("Who is Kelsier's brother?") == ["kelsier", "brother"]
    cast = [{"name": "Kelsier", "aliases": []}, {"name": "Vin", "aliases": []}]
    assert [c["name"] for c in ask_service.named_in("Who is Kelsier’s brother?", cast)] == ["Kelsier"]


def test_italic_paragraphs_are_labelled(env, monkeypatch):
    """The Terris journal excerpts: wholly italic paragraphs reach the model
    marked (italic), in passages and in what was just heard."""
    d1, chat = env
    d1.db.execute("UPDATE chapters SET italic_paragraphs = '[1]' WHERE chapter_number IN (2, 3)")
    d1.db.commit()
    _at(d1, 3, 1)
    _ask("What does the letter say Mara hid in her boot?")   # about a document: kept
    sent = _sent(chat)
    block = ask_service.ITALIC_BLOCK
    assert json.dumps(f"{block}\n  She hid the letter in her boot.\n[End of italics]")[1:-1] in sent
    assert json.dumps(f"{block}\n  It named her sister as the thief.")[1:-1] in sent   # just heard
    assert "Mara opened the letter." in sent
    assert "[In italics in the book: ...] blocks" in chat.calls[-1]["system"]


def test_epigraphs_are_left_out_unless_the_question_is_about_documents(env):
    """Chapter-opening/closing italic runs (Terris journal excerpts) are kept
    away from plot questions; a question about the journal still gets them."""
    d1, chat = env
    d1.db.execute("UPDATE chapters SET italic_paragraphs = '[1]' WHERE chapter_number = 2")
    d1.db.commit()
    _at(d1, 3, 1)
    _ask("What did Mara hide in her boot?")
    assert "She hid the letter in her boot." not in _sent(chat)
    _ask("What does the journal excerpt say about the boot?")
    assert "She hid the letter in her boot." in _sent(chat)


def test_epigraph_runs():
    from app.services.ai.ask import epigraph_indexes
    assert epigraph_indexes({1, 2, 9}, 10) == {1, 2, 9}       # title line, epigraph, closing excerpt
    assert epigraph_indexes({5}, 10) == set()                  # a thought mid-chapter stays
    assert epigraph_indexes(set(range(8)), 10) == set()        # a chapter that is one letter


def test_ask_stops_when_the_ai_budget_is_used_up(env, monkeypatch):
    """Hosted chat: one limit for everyone, checked before the model call."""
    d1, chat = env
    chat.name = "workers_ai"
    monkeypatch.setattr(settings, "AI_DAILY_NEURON_CAP", 100, raising=False)
    monkeypatch.setattr(settings, "AI_MONTHLY_BUDGET_USD", 0, raising=False)
    from app.services.ai import budget
    from app.services.ai.provider import Usage as U
    run(budget.record(d1, U("workers_ai", 100)))
    _at(d1, 2, 1)
    calls = len(chat.calls)
    with pytest.raises(HTTPException) as e:
        _ask("What did Mara hide?")
    assert e.value.status_code == 503 and len(chat.calls) == calls


def test_claude_chat_provider_sends_thinking_off_and_prices_the_call():
    """AnthropicChat: thinking off + low effort, text joined, usage priced at
    Claude Haiku 5.5 rates, a cut-off reply trimmed to the last sentence."""
    from types import SimpleNamespace as NS
    from app.services.ai.provider import AnthropicChat

    sent = {}

    class Messages:
        async def create(self, **kw):
            sent.update(kw)
            return NS(stop_reason="max_tokens", content=[NS(type="text", text="Reen left her. He went")],
                      usage=NS(input_tokens=4000, output_tokens=200))

    text, usage = run(AnthropicChat(client=NS(messages=Messages())).chat(
        "sys", [{"role": "user", "content": "q"}], 300))
    assert sent["model"] == "claude-haiku-5-5" and sent["thinking"] == {"type": "disabled"}
    assert sent["output_config"] == {"effort": "low"} and sent["system"] == "sys"
    assert text == "Reen left her."
    assert usage.provider == "anthropic" and abs(usage.usd - 0.0005) < 1e-9


def test_chat_provider_is_local_unless_claude_is_chosen(monkeypatch):
    """AI_CHAT_PROVIDER picks who answers: the local model by default, Claude
    only when set to anthropic (with its configured model)."""
    from app.core.settings import settings
    from app.services.ai.provider import AnthropicChat, OpenAICompatChat, get_chat_provider

    monkeypatch.setattr(settings, "AI_CHAT_URL", "http://127.0.0.1:11434/v1")
    monkeypatch.setattr(settings, "AI_CHAT_PROVIDER", "local")
    assert isinstance(get_chat_provider(), OpenAICompatChat)
    monkeypatch.setattr(settings, "AI_CHAT_PROVIDER", "anthropic")
    monkeypatch.setattr(settings, "AI_CHAT_CLAUDE_MODEL", "claude-sonnet-5-5")
    chat = get_chat_provider()
    assert isinstance(chat, AnthropicChat) and chat.model == "claude-sonnet-5-5"
    monkeypatch.setattr(settings, "AI_CHAT_PROVIDER", "local")
    monkeypatch.setattr(settings, "AI_CHAT_URL", None)
    assert get_chat_provider() is None


def test_claude_cli_chat_uses_the_subscription_not_the_api(monkeypatch):
    """ClaudeCLIChat runs `claude -p` with no tools and thinking off, never passes
    the API key, folds history into one prompt, and its use is free to the budget."""
    import asyncio, json as _json
    from app.core.settings import settings
    from app.services.ai import budget
    from app.services.ai.provider import ClaudeCLIChat, get_chat_provider

    seen = {}

    class Proc:
        async def communicate(self, data):
            seen["stdin"] = data.decode()
            return _json.dumps({"is_error": False, "result": " Szeth took the sphere. ",
                                "modelUsage": {"h": {"inputTokens": 900, "outputTokens": 40}}}).encode(), b""

    async def fake_exec(*cmd, env=None, **kw):
        seen["cmd"], seen["env"] = cmd, env
        return Proc()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    msgs = [{"role": "user", "content": "Who is Szeth?"}, {"role": "assistant", "content": "An assassin."},
            {"role": "user", "content": "PACKET"}]
    text, usage = run(ClaudeCLIChat().chat("SYS", msgs, 300))
    assert text == "Szeth took the sphere." and usage.provider == "claude_cli" and usage.usd == 0
    cmd = list(seen["cmd"])
    assert cmd[:4] == ["claude", "-p", "--model", "haiku"]
    assert cmd[cmd.index("--system-prompt") + 1] == "SYS" and cmd[cmd.index("--tools") + 1] == ""
    assert "ANTHROPIC_API_KEY" not in seen["env"] and seen["env"]["CLAUDE_CODE_DISABLE_THINKING"] == "1"
    assert "Reader: Who is Szeth?" in seen["stdin"] and "You: An assassin." in seen["stdin"]
    assert seen["stdin"].endswith("PACKET")

    class D1:
        async def query(self, *a):
            return []
    monkeypatch.setattr(settings, "AI_MONTHLY_BUDGET_USD", 0)
    assert run(budget.can_spend(D1(), "claude_cli"))
    monkeypatch.setattr(settings, "AI_CHAT_PROVIDER", "claude_cli")
    assert isinstance(get_chat_provider(), ClaudeCLIChat)


def test_a_matched_passage_comes_with_the_one_before_it(env, monkeypatch):
    """The scene's set-up (the passage before a match) reaches the model too:
    the match alone starts mid-scene."""
    d1, chat = env
    fill = " ".join(["The hall was quiet and the lamps burned low."] * 17)   # ~150 words
    text = {**TEXT, 2: [f"The dying king pressed a black orb into her hand. Keep this safe. {fill}",
                        f"Tell my brother to find the hidden words, he whispered to Mara. {fill}",
                        f"{fill} Later the rain stopped over Vell."]}
    monkeypatch.setattr(ai_api, "_read_paragraphs", lambda key: tuple(text[int(key[1:])]))
    _at(d1, 3, 0)
    _ask("Who whispered about the hidden words?")
    sent = _sent(chat)
    assert "Tell my brother to find the hidden words" in sent
    assert "pressed a black orb into her hand" in sent


def test_a_rare_word_finds_its_passage_despite_common_words(env, monkeypatch):
    """"earring" is in one passage; the common words of the question match
    many others. The rare word's passage must reach the model."""
    d1, chat = env
    text = {**TEXT, 2: ["Mara learned the bell rings twice at dusk.", "She walked to the gate.",
                        "Mara kept the earring her mother gave her.", "The gate was shut.",
                        "Mara and Tomas talked by the gate.", "Mara came back at dusk.",
                        "Tomas said Mara came from the city.", "Mara kept walking."]}
    monkeypatch.setattr(ai_api, "_read_paragraphs", lambda key: tuple(text[int(key[1:])]))
    _at(d1, 3, 0)
    _ask("Where did Mara's earring come from?")
    assert "the earring her mother gave her" in _sent(chat)


def test_analysis_status_counts_chapters_and_live_jobs(env, monkeypatch):
    d1, _ = env
    d1.db.executemany(
        "INSERT INTO ai_jobs (novel_id, chapter_number, status, leased_until) VALUES (?, ?, ?, "
        "datetime('now', ?))",
        [("other", 1, "queued", "+0 seconds"), ("other", 2, "leased", "+1 hour"),
         ("other", 3, "leased", "-1 hour"), ("other", 4, "done", "+0 seconds")])
    d1.db.execute("INSERT INTO novels (id, title, is_public) VALUES ('other', 'Other', 1)")
    d1.db.commit()
    reader = AuthenticatedUser(id="u1", username="reader")
    got = run(ai_api.ai_analysis(caller=reader))["novels"]
    # Expired leases (a dead queue) and finished jobs don't count as running.
    assert got == {"book": {"analysed": 4, "active": 0}, "other": {"analysed": 0, "active": 2}}
    monkeypatch.setattr(settings, "AI_FEATURES", "", raising=False)
    assert run(ai_api.ai_analysis(caller=reader)) == {"novels": {}}


def test_indexing_a_long_chapter_stays_under_d1s_parameter_limit(env):
    """D1 allows 100 bound parameters per query (the local client enforces it
    too): 125 made every first question on a real book fail in production."""
    d1, _ = env
    long_chapter = [f"Paragraph {i}. " + "The rain fell on Vell. " * 40 for i in range(120)]
    run(ask_service.ensure_index(d1, d1, "book", 1, lambda key: long_chapter))
    n = d1.rows("SELECT COUNT(*) AS n FROM chunk_fts WHERE novel_id = 'book' AND chapter_number = 1")[0]["n"]
    assert n > 2 * ask_service.FTS_ROWS_PER_INSERT
    with pytest.raises(ValueError, match="D1 allows 100"):
        run(d1.query("SELECT 1 WHERE 1 IN (" + ",".join("?" * 101) + ")", list(range(101))))


def test_bare_roman_numerals_read_as_chapters():
    label = ask_service.chapter_label
    assert label(5, "III.") == "Chapter III" and label(2, "I") == "Chapter I"
    assert label(7, "III. A CASE OF IDENTITY") == "III. A CASE OF IDENTITY"


def test_what_just_happened_is_about_the_current_scene(env, monkeypatch):
    d1, chat = env
    monkeypatch.setattr(ask_service, "JUST_STARTED_WORDS", 8)
    _at(d1, 2, 1)  # 18 words heard: past the start
    _ask("What just happened?")
    sent = _sent(chat)
    assert ask_service.SCENE_RULE in sent and "How the previous chapter" not in sent


def test_at_the_start_it_gets_how_the_last_chapter_ended(env):
    d1, chat = env
    _at(d1, 3, 0)
    out = _ask("What's going on?", spoilers=True)  # the listener's own previous chapter, even so
    sent = _sent(chat)
    ending = sent.split("How the previous chapter (Chapter 2) ended")[1].split("just heard")[0]
    assert "She hid the letter in her boot." in ending and "SECRET" not in ending
    assert ask_service.START_RULE in sent and 2 in out["chapters"]
    _ask("Where is the letter?")
    assert "How the previous chapter" not in _sent(chat)


def test_contents_pages_are_not_searched_or_named_as_sources(env):
    d1, chat = env
    d1.db.execute("UPDATE chapter_insights SET is_story = 0 WHERE chapter_number = 1")
    d1.db.commit()
    _at(d1, 2, 0)
    out = _ask("Who kept the gate in the rain?")
    assert 1 not in out["chapters"] and "Old Tomas kept the gate" not in _sent(chat)
    _ask("What just happened?")  # no story chapter before this one
    assert "How the previous chapter" not in _sent(chat)
    out = _ask("What letters mention the gate in the rain?")  # asks for documents: searched
    assert 1 in out["chapters"]
