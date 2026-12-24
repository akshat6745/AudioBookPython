"""The AI job loop and its spending guard when things go wrong. (Fakes only.)"""

import httpx
import pytest

from ai_fakes import SqliteD1, run
from app.api import user as user_api
from app.api.deps import AuthenticatedUser
from app.core.settings import settings
from app.models.schemas import UserProgressRequest
from app.services.ai import budget, insights, jobs
from app.services.ai.provider import (
    WORKERS_AI, AnthropicChat, ProviderError, RateLimited, Usage, WorkersAIProvider, workers_ai_neurons)


@pytest.fixture(autouse=True)
def _settings(monkeypatch):
    monkeypatch.setattr(settings, "AI_FEATURES", "recap", raising=False)
    monkeypatch.setattr(settings, "AI_RUN_JOBS", True, raising=False)
    monkeypatch.setattr(settings, "AI_DAILY_NEURON_CAP", 9000, raising=False)
    monkeypatch.setattr(settings, "AI_MONTHLY_BUDGET_USD", 0, raising=False)
    yield
    jobs.set_handler(None)


def _books(chapters=3):
    db = SqliteD1()
    db.db.execute("INSERT INTO users (id, username, password) VALUES ('u1', 'ann', 'x')")
    db.db.execute("INSERT INTO novels (id, title, is_public) VALUES ('book', 'Book', 1)")
    for n in range(1, chapters + 1):
        db.db.execute("INSERT INTO chapters (id, novel_id, chapter_number, r2_content_path) "
                      "VALUES (?, 'book', ?, 'k')", [f"c{n}", n])
    db.db.commit()
    return db


def _jobs(db):
    return {r["chapter_number"]: (r["status"], r["attempts"]) for r in db.rows("SELECT * FROM ai_jobs")}


def test_reading_queues_chapters_when_the_ai_tables_have_their_own_file(monkeypatch):
    """Production: AI_DB_PATH. The chapter list is in the other database."""
    books, ai_db = _books(), SqliteD1()
    monkeypatch.setattr(user_api, "get_d1_client", lambda: books)
    monkeypatch.setattr(user_api, "get_ai_db", lambda: ai_db)
    run(user_api.save_user_progress(UserProgressRequest(novelName="book", lastChapterRead=2),
                                    caller=AuthenticatedUser(id="u1", username="ann")))
    assert _jobs(ai_db) == {2: ("queued", 0), 3: ("queued", 0)}   # the book ends at 3
    assert _jobs(books) == {}


class Provider:
    name, model = WORKERS_AI, "m"

    def __init__(self, error=None):
        self.error, self.calls = error, 0

    async def complete(self, *a):
        self.calls += 1
        if self.error:
            raise self.error
        return {}, Usage(WORKERS_AI, 1.0)


def test_answers_that_are_not_json_count_as_spending():
    """They cost the same. Not counted, a model that keeps failing would run
    past the free allowance."""
    reply = {"success": True, "result": {"response": "Sure! Here it is:",
                                         "usage": {"prompt_tokens": 100_000, "completion_tokens": 10_000}}}
    provider = WorkersAIProvider(http=httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=reply))))
    db = _books()
    rt = jobs.AIRuntime(db, provider)
    with pytest.raises(jobs.PermanentJobError):   # one call and one retry
        run(insights._call_validated(rt, "s", "u", {}, 10, lambda out: out))
    used = db.rows("SELECT units FROM ai_usage")
    assert used and used[0]["units"] == pytest.approx(2 * workers_ai_neurons(100_000, 10_000))


def test_a_cap_above_the_free_allowance_does_not_spend_money(monkeypatch):
    monkeypatch.setattr(settings, "AI_DAILY_NEURON_CAP", 50_000, raising=False)
    db = _books()
    run(budget.record(db, Usage(WORKERS_AI, budget.FREE_NEURONS_PER_DAY)))
    assert run(budget.can_spend(db, WORKERS_AI)) is False   # budget 0: never pay


def test_a_short_outage_does_not_use_up_every_attempt():
    """Failed jobs are never queued again, so three tries within a second
    would leave the book without analysis for good."""
    db, slept = _books(), []
    run(jobs.enqueue_lookahead(db, "book", 1))
    provider = Provider(ProviderError("Workers AI HTTP 502"))

    async def handler(rt, job):
        await rt.complete("s", "u", {}, 10)

    async def sleep(seconds):
        slept.append(seconds)
        if len(slept) == 2:
            provider.error = None   # it is back after two waits

    jobs.set_handler(handler)
    run(jobs.ai_loop(jobs.AIRuntime(db, provider), sleep=sleep, max_iterations=6))
    assert slept[:2] == [jobs.ERROR_SECONDS] * 2
    assert {s for s, _ in _jobs(db).values()} == {"done"}


@pytest.mark.parametrize("late", [jobs.mark_error, jobs.mark_failed, jobs.release])
def test_a_worker_that_lost_its_lease_does_not_undo_the_other_ones_work(late):
    db = _books(1)
    run(jobs.enqueue_lookahead(db, "book", 1))
    slow = run(jobs.claim(db))
    db.db.execute("UPDATE ai_jobs SET leased_until = datetime('now', '-1 second')")
    db.db.commit()
    other = run(jobs.claim(db))
    assert other.attempts == 2

    run(late(db, slow) if late is jobs.release else late(db, slow, "timed out"))
    assert _jobs(db) == {1: ("leased", 2)}     # still the other one's
    run(jobs.mark_done(db, other))
    run(late(db, slow) if late is jobs.release else late(db, slow, "timed out"))
    assert _jobs(db) == {1: ("done", 2)}


@pytest.mark.parametrize("status", [429, 529])
def test_a_busy_claude_is_busy_not_missing(status):
    """"Try again in a minute", not "the model isn't running"."""
    anthropic, httpx2 = pytest.importorskip("anthropic"), pytest.importorskip("httpx2")
    client = anthropic.AsyncAnthropic(api_key="k", max_retries=0, http_client=httpx2.AsyncClient(
        transport=httpx2.MockTransport(lambda request: httpx2.Response(
            status, headers={"retry-after": "7"}, json={"error": {"type": "x", "message": "slow down"}}))))
    with pytest.raises(RateLimited) as refused:
        run(AnthropicChat(client=client).chat("s", [{"role": "user", "content": "q"}], 10))
    assert refused.value.retry_after == 7 and not refused.value.daily
