"""AI foundation (plan step 1): look-ahead enqueue, job leases, budget guard,
the job loop, and the Workers AI provider.

D1 is an in-memory SQLite database running the real schema and migration
(`sql/d1_schema.sql` + `sql/add_ai.sql`), so the lease and upsert SQL is tested
exactly as written. No test makes a real model or network call.

Run: python -m pytest tests/test_ai_foundation.py
"""

import asyncio
import json
import sys
import types

import httpx
import pytest

try:  # pragma: no cover — same stub as test_auth_endpoints
    import app.services.cloudflare_service  # noqa: F401
except Exception:  # pragma: no cover
    stub = types.ModuleType("app.services.cloudflare_service")
    stub.get_chapter_paragraphs = lambda *a, **k: []
    stub.upload_chapter_text_to_r2 = lambda *a, **k: ""
    stub._r2_client = lambda: None
    stub._r2_bucket = lambda: ""
    sys.modules["app.services.cloudflare_service"] = stub

from app.api import user as user_api  # noqa: E402
from app.api.deps import AuthenticatedUser  # noqa: E402
from app.core.settings import settings  # noqa: E402
from app.models.schemas import UserProgressRequest  # noqa: E402
from app.services.ai import budget, jobs  # noqa: E402
from app.services.ai.provider import (  # noqa: E402
    ANTHROPIC,
    WORKERS_AI,
    AnthropicProvider,
    ProviderDisabled,
    ProviderError,
    Usage,
    WorkersAIProvider,
    workers_ai_neurons,
)

from ai_fakes import SqliteD1, run as _run  # noqa: E402


class FakeProvider:
    name = WORKERS_AI
    model = "fake-model"

    def __init__(self, neurons=1000.0, fail=False):
        self.neurons = neurons
        self.fail = fail
        self.calls = 0

    async def complete(self, system, user, schema, max_tokens):
        self.calls += 1
        if self.fail:
            raise ProviderError("boom")
        return {"ok": True}, Usage(self.name, self.neurons)


async def _call_model_handler(rt, job):
    await rt.complete("system", f"chapter {job.chapter_number}", {}, 100)


def _seed_book(d1, novel="book", chapters=10, user="u1"):
    d1.db.execute("INSERT INTO users (id, username, password) VALUES (?, ?, 'x')", [user, user])
    d1.db.execute("INSERT INTO novels (id, title) VALUES (?, ?)", [novel, novel])
    for n in range(1, chapters + 1):
        d1.db.execute(
            "INSERT INTO chapters (id, novel_id, chapter_number, r2_content_path) "
            "VALUES (?, ?, ?, ?)",
            [f"{novel}_{n}", novel, n, f"novels/{novel}/chapter_{n}.txt.gz"],
        )
    d1.db.commit()


def _job_chapters(d1, status=None):
    sql = "SELECT chapter_number FROM ai_jobs"
    if status:
        sql += f" WHERE status = '{status}'"
    return sorted(r["chapter_number"] for r in d1.rows(sql + " ORDER BY chapter_number"))


@pytest.fixture
def d1(monkeypatch):
    fake = SqliteD1()
    monkeypatch.setattr(user_api, "get_d1_client", lambda: fake)
    monkeypatch.setattr(user_api, "get_ai_db", lambda: fake)

    async def resolve(_d1, name, **kwargs):
        return name

    monkeypatch.setattr(user_api, "resolve_novel_id", resolve)
    return fake


@pytest.fixture(autouse=True)
def _ai_settings(monkeypatch):
    monkeypatch.setattr(settings, "AI_FEATURES", "recap,ask", raising=False)
    monkeypatch.setattr(settings, "AI_DAILY_NEURON_CAP", 9000, raising=False)
    monkeypatch.setattr(settings, "AI_MONTHLY_BUDGET_USD", 0, raising=False)
    jobs.set_handler(_call_model_handler)
    yield
    jobs.set_handler(None)


def _save_progress(chapter, novel="book", user="u1"):
    return _run(
        user_api.save_user_progress(
            UserProgressRequest(novelName=novel, lastChapterRead=chapter),
            caller=AuthenticatedUser(id=user, username=user),
        )
    )


# ── Look-ahead enqueue ────────────────────────────────────────────────────────

def test_progress_write_queues_this_chapter_and_the_next_three(d1):
    _seed_book(d1)
    _save_progress(4)
    assert _job_chapters(d1, "queued") == [4, 5, 6, 7]


def test_repeat_writes_do_not_duplicate_jobs(d1):
    _seed_book(d1)
    _save_progress(4)
    _save_progress(4)
    _save_progress(5)
    assert _job_chapters(d1) == [4, 5, 6, 7, 8]


def test_lookahead_stops_at_the_end_of_the_book(d1):
    _seed_book(d1, chapters=10)
    _save_progress(9)
    assert _job_chapters(d1) == [9, 10]


def test_no_jobs_when_ai_is_off(d1, monkeypatch):
    monkeypatch.setattr(settings, "AI_FEATURES", "", raising=False)
    _seed_book(d1)
    _save_progress(4)
    assert _job_chapters(d1) == []


def test_no_jobs_queued_when_the_job_loop_is_off(d1, monkeypatch):
    """Production imports analysis offline (AI_RUN_JOBS=false): progress
    saves must not fill a queue nothing takes."""
    monkeypatch.setattr(settings, "AI_RUN_JOBS", False)
    _seed_book(d1)
    assert _save_progress(4)["status"] == "success"
    assert _job_chapters(d1) == []


def test_enqueue_failure_never_fails_the_progress_save(d1, monkeypatch):
    _seed_book(d1)

    async def boom(*a, **k):
        raise RuntimeError("D1 down")

    monkeypatch.setattr(jobs, "enqueue_lookahead", boom)
    assert _save_progress(4)["status"] == "success"


def test_done_jobs_are_not_requeued(d1):
    _seed_book(d1)
    _save_progress(1)
    d1.db.execute("UPDATE ai_jobs SET status = 'done'")
    d1.db.commit()
    _save_progress(1)
    assert _job_chapters(d1, "queued") == []


# ── Leases ────────────────────────────────────────────────────────────────────

def test_concurrent_claims_never_return_the_same_job(d1):
    _seed_book(d1)
    _run(jobs.enqueue_lookahead(d1, "book", 1))  # 4 jobs

    async def claim_many():
        return await asyncio.gather(*(jobs.claim(d1) for _ in range(6)))

    claimed = _run(claim_many())
    got = [(j.novel_id, j.chapter_number) for j in claimed if j]
    assert len(got) == 4 and len(set(got)) == 4
    assert claimed.count(None) == 2
    assert _job_chapters(d1, "leased") == [1, 2, 3, 4]


def test_expired_lease_is_claimed_again(d1):
    _seed_book(d1)
    _run(jobs.enqueue_lookahead(d1, "book", 1))
    first = _run(jobs.claim(d1))
    d1.db.execute(
        "UPDATE ai_jobs SET leased_until = datetime('now', '-1 minute') "
        "WHERE chapter_number = ?", [first.chapter_number]
    )
    d1.db.execute("UPDATE ai_jobs SET status = 'done' WHERE chapter_number != ?",
                  [first.chapter_number])
    d1.db.commit()
    again = _run(jobs.claim(d1))
    assert again.chapter_number == first.chapter_number
    assert again.attempts == 2


def test_oldest_request_runs_first(d1):
    _seed_book(d1, chapters=20)
    d1.db.execute("INSERT INTO ai_jobs (novel_id, chapter_number, priority) VALUES ('book', 15, 200)")
    d1.db.execute("INSERT INTO ai_jobs (novel_id, chapter_number, priority) VALUES ('book', 2, 100)")
    d1.db.commit()
    assert _run(jobs.claim(d1)).chapter_number == 2


# ── Loop + budget ─────────────────────────────────────────────────────────────

def test_loop_processes_jobs_and_records_usage(d1):
    _seed_book(d1)
    _save_progress(1)
    provider = FakeProvider(neurons=500)
    rt = jobs.AIRuntime(d1, provider)
    outcomes = [_run(jobs.run_once(rt)) for _ in range(5)]
    assert outcomes == ["done"] * 4 + ["idle"]
    assert _job_chapters(d1, "done") == [1, 2, 3, 4]
    usage = d1.rows("SELECT provider, units, usd FROM ai_usage")
    assert usage == [{"provider": WORKERS_AI, "units": 2000.0, "usd": 0.0}]


def test_loop_stops_at_the_daily_neuron_cap(d1, monkeypatch):
    monkeypatch.setattr(settings, "AI_DAILY_NEURON_CAP", 2500, raising=False)
    _seed_book(d1)
    _save_progress(1)
    provider = FakeProvider(neurons=1000)
    rt = jobs.AIRuntime(d1, provider)
    outcomes = [_run(jobs.run_once(rt)) for _ in range(5)]
    assert outcomes == ["done", "done", "done", "budget", "budget"]
    assert provider.calls == 3
    assert _job_chapters(d1, "queued") == [4]


def test_budget_hit_mid_job_returns_the_job_without_using_an_attempt(d1, monkeypatch):
    _seed_book(d1)
    _run(jobs.enqueue_lookahead(d1, "book", 1))
    rt = jobs.AIRuntime(d1, FakeProvider())

    async def exhausted(*a, **k):
        raise jobs.BudgetExhausted(WORKERS_AI)

    jobs.set_handler(exhausted)
    assert _run(jobs.run_once(rt)) == "budget"
    row = d1.rows("SELECT status, attempts FROM ai_jobs WHERE chapter_number = 1")[0]
    assert row == {"status": "queued", "attempts": 0}


def test_failing_job_is_retried_then_marked_failed(d1):
    _seed_book(d1, chapters=1)
    _run(jobs.enqueue_lookahead(d1, "book", 1))
    rt = jobs.AIRuntime(d1, FakeProvider(fail=True))
    outcomes = [_run(jobs.run_once(rt)) for _ in range(4)]
    assert outcomes == ["retry", "retry", "failed", "idle"]
    row = d1.rows("SELECT status, attempts, error FROM ai_jobs")[0]
    assert row["status"] == "failed" and row["attempts"] == 3
    assert "boom" in row["error"]


def test_nothing_runs_without_a_handler(d1):
    _seed_book(d1)
    _run(jobs.enqueue_lookahead(d1, "book", 1))
    jobs.set_handler(None)
    provider = FakeProvider()
    assert _run(jobs.run_once(jobs.AIRuntime(d1, provider))) == "idle"
    assert provider.calls == 0 and _job_chapters(d1, "queued") == [1, 2, 3, 4]


def test_ai_loop_sleeps_until_tomorrow_when_budget_is_spent(d1, monkeypatch):
    monkeypatch.setattr(settings, "AI_DAILY_NEURON_CAP", 0, raising=False)
    slept = []

    async def fake_sleep(s):
        slept.append(s)

    rt = jobs.AIRuntime(d1, FakeProvider())
    _run(jobs.ai_loop(rt, sleep=fake_sleep, max_iterations=2))
    assert len(slept) == 2 and all(s >= 60 for s in slept)


def test_paid_provider_is_refused_at_zero_budget(d1):
    assert _run(budget.can_spend(d1, ANTHROPIC)) is False


def test_paid_provider_respects_the_monthly_budget(d1, monkeypatch):
    monkeypatch.setattr(settings, "AI_MONTHLY_BUDGET_USD", 1.0, raising=False)
    assert _run(budget.can_spend(d1, ANTHROPIC)) is True
    _run(budget.record(d1, Usage(ANTHROPIC, 10_000, 0.6)))
    _run(budget.record(d1, Usage(ANTHROPIC, 10_000, 0.6)))
    assert _run(budget.can_spend(d1, ANTHROPIC)) is False


def test_anthropic_provider_is_disabled_until_step_6():
    with pytest.raises(ProviderDisabled):
        _run(AnthropicProvider().complete("s", "u", {}, 10))


# ── Workers AI provider (canned HTTP, no network) ─────────────────────────────

def _provider_with(handler):
    return WorkersAIProvider(http=httpx.AsyncClient(transport=httpx.MockTransport(handler)))


def test_workers_ai_parses_json_and_counts_neurons(monkeypatch):
    monkeypatch.setattr(settings, "CF_ACCOUNT_ID", "acct", raising=False)
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={
            "success": True,
            "result": {
                "response": '{"summary": "hi"}',
                "usage": {"prompt_tokens": 1000, "completion_tokens": 100},
            },
        })

    out, usage = _run(_provider_with(handler).complete("sys", "text", {"type": "object"}, 50))
    assert out == {"summary": "hi"}
    assert seen["url"].endswith("/accounts/acct/ai/run/@cf/meta/llama-3.1-8b-instruct")
    assert seen["body"]["response_format"]["type"] == "json_schema"
    assert seen["body"]["max_tokens"] == 50
    assert usage.provider == WORKERS_AI and usage.usd == 0
    assert usage.units == pytest.approx(workers_ai_neurons(1000, 100))


def test_workers_ai_accepts_an_already_parsed_object():
    def handler(request):
        return httpx.Response(200, json={"success": True, "result": {"response": {"a": 1}}})

    out, _ = _run(_provider_with(handler).complete("s", "u", {}, 10))
    assert out == {"a": 1}


@pytest.mark.parametrize("response", [
    httpx.Response(500, json={}),
    httpx.Response(200, json={"success": False, "errors": ["nope"]}),
    httpx.Response(200, json={"success": True, "result": {"response": "not json"}}),
])
def test_workers_ai_errors_raise_provider_error(response):
    with pytest.raises(ProviderError):
        _run(_provider_with(lambda r: response).complete("s", "u", {}, 10))


# ── One monthly dollar limit for the whole app ────────────────────────────────

def test_workers_ai_is_free_under_the_daily_cap_and_stops_at_it_without_a_budget(d1):
    from app.services.ai.provider import WORKERS_AI
    assert _run(budget.can_spend(d1, WORKERS_AI)) is True
    _run(budget.record(d1, Usage(WORKERS_AI, settings.AI_DAILY_NEURON_CAP)))
    assert _run(budget.can_spend(d1, WORKERS_AI)) is False      # budget 0: never pay


def test_monthly_dollar_cap_covers_all_users_and_days(d1, monkeypatch):
    """$5 a month: beyond the free 10,000 neurons a day, every neuron costs
    $0.011/1000 and all of it counts against the one limit."""
    from datetime import datetime, timezone
    from app.services.ai.provider import WORKERS_AI
    monkeypatch.setattr(settings, "AI_MONTHLY_BUDGET_USD", 5.0, raising=False)
    day1 = datetime(2026, 12, 1, tzinfo=timezone.utc)
    day2 = datetime(2026, 12, 2, tzinfo=timezone.utc)
    # Day 1: 10,000 free + 300,000 paid neurons = $3.30.
    _run(budget.record(d1, Usage(WORKERS_AI, 310_000), now=day1))
    assert abs(_run(budget.month_spend_usd(d1, now=day2)) - 3.30) < 1e-6
    _run(budget.record(d1, Usage(WORKERS_AI, 9_000), now=day2))   # day 2's free part
    assert _run(budget.can_spend(d1, WORKERS_AI, now=day2)) is True
    # Day 2: another 152,000 paid neurons = $1.67 -> $4.97 + margin > $5.
    _run(budget.record(d1, Usage(WORKERS_AI, 153_000), now=day2))
    assert _run(budget.can_spend(d1, WORKERS_AI, now=day2)) is False
    # A new month starts from zero.
    assert _run(budget.can_spend(d1, WORKERS_AI, now=datetime(2027, 1, 1, tzinfo=timezone.utc))) is True


def test_own_machine_has_no_budget(d1):
    from app.services.ai.provider import SELF_HOSTED
    assert _run(budget.can_spend(d1, SELF_HOSTED)) is True
