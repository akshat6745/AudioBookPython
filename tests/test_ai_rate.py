"""Too many questions a minute: a short wait, then a clear message, and the
app's own count that keeps it under the model's limit."""
import asyncio
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest
from fastapi import HTTPException

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_ai_ask import _ask, _at, env  # noqa: E402,F401  (fixture)
from ai_fakes import run  # noqa: E402
from app.api import ai as ai_api  # noqa: E402
from app.core.settings import settings  # noqa: E402
from app.services.ai import ask as ask_service  # noqa: E402
from app.services.ai.provider import OpenAICompatChat, ProviderError, RateLimited  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OK = {"choices": [{"finish_reason": "stop", "message": {"content": "In her boot."}}],
      "usage": {"prompt_tokens": 10, "completion_tokens": 5}}


def refusal(quota: str, delay: str = ""):
    details = [{"@type": "type.googleapis.com/google.rpc.QuotaFailure", "violations": [{"quotaId": quota}]}]
    if delay:
        details.append({"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": delay})
    return httpx.Response(429, json=[{"error": {"code": 429, "status": "RESOURCE_EXHAUSTED",
                                                "message": "Quota exceeded.", "details": details}}])


MINUTE = "GenerateRequestsPerMinutePerProjectPerModel-FreeTier"
DAY = "GenerateRequestsPerDayPerProjectPerModel-FreeTier"


@pytest.fixture
def gemini(env, monkeypatch):  # noqa: F811
    """The real provider, answering from a list of prepared responses."""
    d1, _ = env
    replies, sent, slept = [], [], []

    def handle(request):
        sent.append(request)
        return replies.pop(0) if replies else httpx.Response(200, json=OK)

    async def sleep(seconds):
        slept.append(seconds)
    monkeypatch.setattr(ai_api, "get_chat_provider", lambda: OpenAICompatChat(
        "http://model/v1", "gemini", http=httpx.AsyncClient(transport=httpx.MockTransport(handle))))
    monkeypatch.setattr(ask_service.asyncio, "sleep", sleep)
    monkeypatch.setattr(settings, "AI_ASKS_PER_MINUTE_PER_USER", 0)
    monkeypatch.setattr(settings, "AI_CHAT_REQUESTS_PER_MINUTE", 0)
    _at(d1, 2, 1)
    d1.replies, d1.sent, d1.slept = replies, sent, slept
    return d1


def refused(question="Where is the letter?"):
    with pytest.raises(HTTPException) as e:
        _ask(question)
    return e.value


def asks(d1):
    return d1.rows("SELECT TOTAL(asks) AS n FROM ai_quota")[0]["n"]


def test_short_wait_then_the_answer(gemini):
    gemini.replies.append(refusal(MINUTE, "3.5s"))
    assert _ask("Where is the letter?")["answer"] == "In her boot."
    assert gemini.slept == [3.7] and len(gemini.sent) == 2 and asks(gemini) == 1


@pytest.mark.parametrize("replies,calls", [
    ([refusal(MINUTE, "42s")], 1),                       # too long to keep someone waiting
    ([refusal(MINUTE, "2s"), refusal(MINUTE, "2s")], 2),  # one retry, not more
    ([httpx.Response(429, text="Resource has been exhausted (e.g. check quota).")], 1),
    ([httpx.Response(503, text="The model is overloaded.")], 1),
])
def test_busy_message_and_no_charge(gemini, replies, calls):
    gemini.replies.extend(replies)
    e = refused()
    assert e.status_code == 503 and "asking right now" in e.detail and "in a minute" in e.detail
    assert len(gemini.sent) == calls and asks(gemini) == 0


def test_daily_limit_says_tomorrow_and_does_not_wait(gemini):
    gemini.replies.append(refusal(DAY, "5s"))
    e = refused()
    assert e.status_code == 503 and "tomorrow" in e.detail and "minute" not in e.detail
    assert gemini.slept == [] and len(gemini.sent) == 1 and asks(gemini) == 0


def test_other_errors_keep_their_message(gemini):
    gemini.replies.append(httpx.Response(500, text="oops"))
    assert "isn't running" in refused().detail


def test_retry_after_header_and_plain_text():
    async def refuse(resp):
        chat = OpenAICompatChat("http://m/v1", "x", http=httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _r: resp)))
        await chat.chat("s", [{"role": "user", "content": "q"}], 5)
    for resp, wait in ((httpx.Response(429, headers={"Retry-After": "7"}), 7.0),
                       (httpx.Response(429, text="Please retry in 12.5s."), 12.5),
                       (httpx.Response(429, headers={"Retry-After": "Wed, 21 Oct 2026 07:28:00 GMT"}), None)):
        with pytest.raises(RateLimited) as e:
            run(refuse(resp))
        assert e.value.retry_after == wait and not e.value.daily and isinstance(e.value, ProviderError)


def test_our_own_limit_stops_before_the_model(gemini, monkeypatch):
    monkeypatch.setattr(settings, "AI_CHAT_REQUESTS_PER_MINUTE", 2)
    _ask("Where is the letter?")
    _ask("What rings at dusk?")
    e = refused("Who walked in the rain to Vell?")
    assert "asking right now" in e.detail and len(gemini.sent) == 2 and asks(gemini) == 2
    # Saved answers still come through.
    assert _ask("Where is the letter?")["source"] == "cache"
    # The oldest question is about to leave the minute: a short wait is enough.
    gemini.db.execute("UPDATE ai_calls SET at = ? WHERE at = (SELECT MIN(at) FROM ai_calls)", [time.time() - 57])

    async def sleep(seconds):
        gemini.slept.append(seconds)
        gemini.db.execute("UPDATE ai_calls SET at = at - ?", [seconds])
    monkeypatch.setattr(ask_service.asyncio, "sleep", sleep)
    assert _ask("Who walked in the rain to Vell?")["source"] == "model"
    assert 2 < gemini.slept[-1] < 4


def test_one_user_cannot_use_every_place(gemini, monkeypatch):
    monkeypatch.setattr(settings, "AI_ASKS_PER_MINUTE_PER_USER", 2)
    monkeypatch.setattr(settings, "AI_UNLIMITED_USERS", "reader")
    _ask("Where is the letter?")
    _ask("What rings at dusk?")
    e = refused("Who walked in the rain to Vell?")
    assert e.status_code == 429 and "minute" in e.detail and len(gemini.sent) == 2
    gemini.db.execute("UPDATE ai_calls SET at = at - 61")
    assert _ask("Who walked in the rain to Vell?")["source"] == "model"
    assert gemini.rows("SELECT COUNT(*) AS n FROM ai_calls")[0]["n"] == 1  # old rows are cleared


def test_missing_table_does_not_stop_answers(gemini, monkeypatch):
    """Rolled back to a database made before ai_calls existed."""
    monkeypatch.setattr(settings, "AI_CHAT_REQUESTS_PER_MINUTE", 2)
    gemini.db.execute("DROP TABLE ai_calls")
    assert _ask("Where is the letter?")["source"] == "model"


def test_two_workers_share_the_limit(tmp_path):
    path = tmp_path / "ai.sqlite"
    code = f"""
import asyncio, sys, time
sys.path.insert(0, {str(ROOT)!r})
from app.core.local_d1 import LocalD1Client
from app.core.settings import settings
from app.services.ai.ask import reserve_call
settings.AI_CHAT_REQUESTS_PER_MINUTE = 14
time.sleep(max(0, float(sys.argv[1]) - time.time()))
async def main():
    db = LocalD1Client({str(path)!r})
    got = await asyncio.gather(*(reserve_call(db, "u%d" % i, 3) for i in range(20)))
    print(sum(g is None for g in got), min((g for g in got if g is not None), default=0) > 50)
asyncio.run(main())
"""
    start = str(time.time() + 1.5)
    ps = [subprocess.Popen([sys.executable, "-c", code, start], stdout=subprocess.PIPE, text=True) for _ in range(2)]
    out = [p.communicate(timeout=50)[0].split() for p in ps]
    assert sum(int(n) for n, _ in out) == 14 and all(w == "True" for _, w in out)
    assert sqlite3.connect(path).execute("SELECT COUNT(*) FROM ai_calls").fetchone() == (14,)


def test_questions_sent_together_cannot_share_the_last_one(gemini):
    async def race():
        day = "2026-01-01"
        got = [await ask_service.take_ask(gemini, "u9", day, 5) for _ in range(4)]
        got += await asyncio.gather(*(ask_service.take_ask(gemini, "u9", day, 5) for _ in range(5)))
        await ask_service.give_back_ask(gemini, "u9", day)
        return got, await ask_service.take_ask(gemini, "u9", day, 5), \
            await ask_service.take_ask(gemini, "u8", day, 0)
    got, after_refund, none_allowed = run(race())
    assert sum(got) == 5 and after_refund and not none_allowed
