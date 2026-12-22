"""The AI tables in a SQLite file on the server: export, merge, and a file that
is shared by two workers, missing, broken or full."""
import asyncio
import json
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("SUPABASE_URL", "http://test")
os.environ.setdefault("SUPABASE_KEY", "test")
os.environ.setdefault("JWT_SECRET", "test-secret")

from ai_fakes import SqliteD1, run  # noqa: E402
from app.core import d1_client  # noqa: E402
from app.core.local_d1 import LocalD1Client  # noqa: E402
from app.core.settings import settings  # noqa: E402
from app.services.ai import ask as ask_service  # noqa: E402
from app.services.ai import db_transfer as transfer  # noqa: E402
from app.services.ai.insights import forget_novel  # noqa: E402
from app.services.ai.provider import Usage  # noqa: E402
from app.services.local_r2 import LocalR2  # noqa: E402
from scripts.ai_db import export_ai_db, merge_ai_db  # noqa: E402

TEXT = {n: (f"Chapter {n}", f"Mara walked on day {n}.", "She rested.") for n in (1, 2, 3)}
AT = "2026-12-01 10:00:00"


class Http:
    """Requests to the real app in-process (server errors come back as 500)."""

    def __init__(self, app):
        self.app = app

    def request(self, method, path, **kw):
        async def go():
            transport = httpx.ASGITransport(app=self.app, raise_app_exceptions=False)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
                return await c.request(method, path, **kw)
        return run(go())

    def get(self, path, **kw):
        return self.request("GET", path, **kw)

    def post(self, path, **kw):
        return self.request("POST", path, **kw)


class World:
    """Production (books and text), the export in storage, and the live file."""

    def __init__(self, tmp: Path):
        self.tmp, self.text = tmp, {f"book/{n}": t for n, t in TEXT.items()}
        self.d1, self.r2 = SqliteD1(), LocalR2(tmp / "r2")
        self.live = str(tmp / "ai.sqlite")
        for book in ("book", "other"):
            self.d1.db.execute("INSERT INTO novels (id, title, is_public) VALUES (?, ?, 1)", [book, book])
        for n in TEXT:
            self.d1.db.execute("INSERT INTO chapters (id, novel_id, chapter_number, title, r2_content_path, "
                               "updated_at) VALUES (?, 'book', ?, ?, ?, '2026-11-01 00:00:00')",
                               [f"c{n}", n, f"Chapter {n}", f"book/{n}"])
        self.d1.db.commit()

    def read(self, key):
        return self.text[key]

    def export(self, rows=((1, "One."), (2, "Two."), (3, "Three.")), book="book") -> str:
        path = self.tmp / "export.sqlite"
        path.unlink(missing_ok=True)
        db = sqlite3.connect(path)
        for table, cols in transfer.COLUMNS.items():
            extra = ("text_sha256",) if table == "chapter_insights" else ()
            db.execute(f"CREATE TABLE {table} ({', '.join(cols + extra)})")
        for n, summary in rows:
            db.execute("INSERT INTO chapter_insights VALUES (?, ?, ?, '[]', '[]', '{\"1\": \"Mara\"}', '{}', "
                       "'[]', 1, 'm', 3, ?, ?)", [book, n, summary, AT, transfer.text_digest(TEXT.get(n, ()))])
        db.execute("INSERT INTO story_nodes VALUES (?, 1, 1, 3, 'All three.', 'm', 3, ?)", [book, AT])
        db.execute("INSERT INTO character_timeline VALUES (?, 2, 1, 2, 'Mara', 'Grew.', 'm', 3, ?)", [book, AT])
        db.commit()
        db.close()
        key = transfer.object_key("v1", transfer.file_sha256(path))
        self.r2.put_object(Bucket="b", Key=key, Body=path.read_bytes())
        return key

    def merge(self, key, books=None, apply=True, **kw):
        args = {"r2": self.r2, "bucket": "b", "d1": self.d1, "read_paragraphs": self.read,
                "live_path": self.live, **kw}
        return run(merge_ai_db.run(key, books, apply, **args))

    def rows(self, sql, params=()):
        db = sqlite3.connect(self.live)
        try:
            return db.execute(sql, params).fetchall()
        finally:
            db.close()

    def dump(self):
        return {t: sorted(self.rows(f"SELECT * FROM {t}"), key=str) for t in
                (*transfer.COLUMNS, "ai_quota", "ai_usage", "ai_answers", "note_vec")}


@pytest.fixture
def world(tmp_path):
    return World(tmp_path)


def _seed_live(world):
    live = LocalD1Client(world.live)
    for sql in ("INSERT INTO ai_quota VALUES ('u1', '2026-12-22', 4)",
                "INSERT INTO ai_usage VALUES ('2026-12-22', 'self_hosted', 100, 0.5)",
                "INSERT INTO ai_answers (key, answer) VALUES ('book:1', '{}'), ('other:1', '{}'), ('book2:1', '{}')",
                "INSERT INTO note_vec VALUES ('book', 1, 0, 1, 'e', 't', x'00'), ('other', 1, 0, 1, 'e', 't', x'00')"):
        run(live.execute(sql))
    run(live.close())


# ── Merge ────────────────────────────────────────────────────────────────────

def test_merge_twice_gives_the_same_database(world, capsys):
    key = world.export()
    assert world.merge(key) == 0
    first = world.dump()
    assert [len(first[t]) for t in transfer.COLUMNS] == [3, 1, 1]
    assert world.merge(key) == 0
    assert world.dump() == first
    assert "book: MERGED, 3 chapters" in capsys.readouterr().out


def test_quotas_survive_and_only_this_books_stale_answers_go(world):
    _seed_live(world)
    before = world.dump()
    assert world.merge(world.export()) == 0
    after = world.dump()
    assert after["ai_quota"] == before["ai_quota"] and after["ai_usage"] == before["ai_usage"]
    assert sorted(r[0] for r in after["ai_answers"]) == ["book2:1", "other:1"]
    assert [r[0] for r in after["note_vec"]] == ["other"]


def test_dry_run_writes_nothing(world, capsys):
    assert world.merge(world.export(), apply=False) == 0
    assert not os.path.exists(world.live)
    assert "dry run" in capsys.readouterr().out


def test_merge_replaces_older_analysis(world):
    world.merge(world.export())
    world.merge(world.export(rows=((1, "Better."),)))
    assert world.rows("SELECT chapter_number, summary FROM chapter_insights ORDER BY 1") == [
        (1, "Better."), (2, "Two."), (3, "Three.")]


@pytest.mark.parametrize("damage", ["corrupt", "not_sqlite", "missing", "down", "bad_key"])
def test_bad_download_changes_nothing(world, damage, capsys):
    _seed_live(world)
    before, key = world.dump(), world.export()
    path = world.r2._path("b", key)
    r2 = world.r2
    if damage == "corrupt":
        data = bytearray(path.read_bytes())
        data[len(data) // 2] ^= 0xFF
        path.write_bytes(data)
    elif damage == "not_sqlite":  # right checksum, wrong content
        junk = world.tmp / "junk"
        junk.write_bytes(b"not a database" * 500)
        key = transfer.object_key("v1", transfer.file_sha256(junk))
        r2.put_object(Bucket="b", Key=key, Body=junk.read_bytes())
    elif damage == "missing":
        path.unlink()
    elif damage == "bad_key":
        key = "private/ai-analysis/latest.sqlite"
    else:
        class Down:
            def get_object(self, **_):
                raise ConnectionError("R2 is down")
        r2 = Down()
    assert world.merge(key, r2=r2) == 1
    assert world.dump() == before
    assert "ABORTED, live database unchanged" in capsys.readouterr().out


def test_storage_error_while_checking_text_aborts_before_any_write(world):
    def read(_key):
        raise ConnectionError("R2 is down")
    assert world.merge(world.export(), read_paragraphs=read) == 1
    assert not os.path.exists(world.live)


def test_changed_text_is_skipped_and_reported(world, capsys):
    key = world.export()
    world.text["book/2"] = ("A new first line", *TEXT[2])
    assert world.merge(key) == 0
    assert [r[0] for r in world.rows("SELECT chapter_number FROM chapter_insights ORDER BY 1")] == [1, 3]
    # Both summaries cover chapter 2.
    assert not world.rows("SELECT 1 FROM story_nodes") and not world.rows("SELECT 1 FROM character_timeline")
    assert "skipped, text differs: 2" in capsys.readouterr().out


def test_book_or_chapter_missing_on_either_side(world, capsys):
    key = world.export(book="gone")
    assert world.merge(key, ["gone"]) == 1 and not os.path.exists(world.live)
    assert world.merge(key, ["book"]) == 1
    out = capsys.readouterr().out
    assert "gone: SKIPPED, not in production" in out and "book: SKIPPED, not in this file" in out
    # Partly analysed, and one chapter production doesn't have.
    assert world.merge(world.export(rows=((1, "One."), (9, "Nine.")))) == 0
    out = capsys.readouterr().out
    assert "book: 1 of 3 chapters" in out and "skipped, chapter not in production: 9" in out


def test_failed_book_rolls_back(world):
    _seed_live(world)
    live = sqlite3.connect(world.live)
    live.execute("CREATE TRIGGER stop BEFORE INSERT ON story_nodes BEGIN SELECT RAISE(ABORT, 'full'); END")
    live.commit()
    live.close()
    before = world.dump()
    assert world.merge(world.export()) == 1
    assert world.dump() == before


def test_killed_merge_rolls_back(world):
    """kill -9 in the middle of a book's transaction."""
    _seed_live(world)
    before = world.dump()
    code = f"""
import sqlite3, sys, time
sys.path.insert(0, {str(ROOT)!r})
from app.services.ai import db_transfer as t
class Rows(list):
    def __iter__(self):
        yield from list.__iter__(self)
        print("writing", flush=True); time.sleep(60)
row = ("book", 1, "s", "[]", "[]", "{{}}", "{{}}", "[]", 1, "m", 3, "x")
p = t.BookPlan("book", rows={{"chapter_insights": Rows([row]), "story_nodes": [], "character_timeline": []}})
t.merge_book(sqlite3.connect({world.live!r}, isolation_level=None), p)
"""
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    try:
        assert p.stdout.readline().strip() == "writing"
    finally:
        p.kill()
        p.wait()
    assert world.dump() == before
    assert world.merge(world.export()) == 0


def test_book_deleted_during_the_merge_leaves_no_rows(world, monkeypatch):
    real = transfer.merge_book

    def merge_then_delete(live, plan):
        real(live, plan)
        world.d1.db.execute("DELETE FROM novels WHERE id = 'book'")
    monkeypatch.setattr(transfer, "merge_book", merge_then_delete)
    world.merge(world.export())
    assert not world.rows("SELECT 1 FROM chapter_insights")


def test_deleting_a_book_removes_its_rows_from_the_file(world):
    _seed_live(world)
    world.merge(world.export())
    live = LocalD1Client(world.live)
    assert run(forget_novel(live, "book")) == []
    run(live.close())
    for table in transfer.COLUMNS:
        assert not world.rows(f"SELECT 1 FROM {table}")
    assert world.dump()["ai_quota"]


# ── Export ───────────────────────────────────────────────────────────────────

def test_export_keeps_only_verified_chapters_and_the_three_tables(world, tmp_path):
    local = LocalD1Client(tmp_path / "mac.sqlite")
    for n in TEXT:
        run(local.execute("INSERT INTO chapter_insights (novel_id, chapter_number, summary, characters, speakers, "
                          "mood_tags, model, prompt_version, created_at) VALUES ('book', ?, 's', '[]', '{}', '[]', "
                          "'m (run1)', 3, ?)", [n, AT]))
    run(local.execute("INSERT INTO ai_quota VALUES ('someone', '2026-12-22', 3)"))
    folder = tmp_path / "runs" / "run1"
    folder.mkdir(parents=True)
    analysed = {1: TEXT[1][1:], 2: TEXT[2], 3: ("Other words.",)}  # 1: title line not analysed
    (folder / "chapters.jsonl").write_text("\n".join(json.dumps({"paragraphs": list(p)}) for p in analysed.values()))
    out = tmp_path / "out.sqlite"
    report = run(export_ai_db.build(local.db, world.d1, world.read, export_ai_db.Runs([str(tmp_path / "runs")]), out))
    assert dict(report["book"]) == {"exported": 2, "text_differs": 1}
    db = transfer.open_export(out)
    assert {r[0] for r in db.execute("SELECT name FROM sqlite_master")} == set(transfer.COLUMNS)
    db.close()
    key = transfer.object_key("v1", transfer.file_sha256(out))
    world.r2.put_object(Bucket="b", Key=key, Body=out.read_bytes())
    assert world.merge(key) == 0
    assert [r[0] for r in world.rows("SELECT chapter_number FROM chapter_insights ORDER BY 1")] == [1, 2]
    run(local.close())


def test_two_runs_in_folders_of_the_same_name_are_both_known(tmp_path):
    for parent, words in (("first", "From the first run."), ("second", "From the second run.")):
        folder = tmp_path / parent / "book"
        folder.mkdir(parents=True)
        (folder / "chapters.jsonl").write_text(json.dumps({"paragraphs": [words]}))
    runs = export_ai_db.Runs([str(tmp_path)])
    assert runs.analysed("m (book)", ["From the first run."]) is True
    assert runs.analysed("m (book)", ["From the second run."]) is True
    assert runs.analysed("m (book)", ["From neither."]) is False


# ── Shared, busy, broken files ───────────────────────────────────────────────

def test_two_processes_open_and_write_at_once(tmp_path):
    """Two gunicorn workers starting on a new file, then writing together."""
    path = tmp_path / "ai.sqlite"
    code = f"""
import asyncio, sys, time
sys.path.insert(0, {str(ROOT)!r})
from app.core.local_d1 import LocalD1Client
time.sleep(max(0, float(sys.argv[1]) - time.time()))
async def main():
    c = LocalD1Client({str(path)!r})
    for _ in range(150):
        await c.execute("INSERT INTO ai_quota VALUES ('u', 'd', 1) ON CONFLICT(user_id, day) DO UPDATE SET asks = asks + 1")
asyncio.run(main())
"""
    start = str(time.time() + 1.5)
    ps = [subprocess.Popen([sys.executable, "-c", code, start], stderr=subprocess.PIPE, text=True) for _ in range(4)]
    for p in ps:
        assert p.wait(50) == 0, p.stderr.read()
    assert sqlite3.connect(path).execute("SELECT asks FROM ai_quota").fetchone() == (600,)


def test_waiting_for_a_merge_does_not_hold_up_other_requests(world):
    async def go():
        client = LocalD1Client(world.live)
        other = sqlite3.connect(world.live, isolation_level=None)
        other.execute("BEGIN IMMEDIATE")
        write = asyncio.create_task(client.execute("INSERT INTO ai_quota VALUES ('u', 'd', 1)"))
        started = time.monotonic()
        await asyncio.sleep(0.3)  # any other request on this worker
        assert time.monotonic() - started < 1 and not write.done()
        other.execute("COMMIT")
        await write
        other.close()
        await client.close()
    asyncio.run(go())
    assert world.rows("SELECT asks FROM ai_quota") == [(1,)]


def test_failed_write_releases_the_lock(world):
    client = LocalD1Client(world.live)
    run(client.execute("CREATE TRIGGER stop BEFORE DELETE ON ai_quota BEGIN SELECT RAISE(FAIL, 'disk full'); END"))
    run(client.execute("INSERT INTO ai_quota VALUES ('u', 'd', 1)"))
    with pytest.raises(sqlite3.Error):
        run(client.execute("DELETE FROM ai_quota"))
    assert not client.db.in_transaction
    run(client.close())


def test_answer_made_from_replaced_analysis_is_not_cached(world):
    """The merge lands while the model is writing its answer."""
    key = world.export()
    world.merge(key)
    ai = LocalD1Client(world.live)

    class Chat:
        name, model = "self_hosted", "fake"
        merge_during_answer = True

        async def chat(self, *_a, **_k):
            if self.merge_during_answer:
                newer = [("book", 1, "Rewritten summary.", "[]", "[]", "{}", "{}", "[]", 1, "m", 3, AT)]
                other = sqlite3.connect(world.live, isolation_level=None)
                transfer.merge_book(other, transfer.BookPlan("book", rows={
                    "chapter_insights": newer, "story_nodes": [], "character_timeline": []}))
                other.close()
            return "Mara rested.", Usage("self_hosted", 1)

    def ask():
        return run(ask_service.ask(ai_db=ai, d1=world.d1, chat=chat, novel_id="book", user_id="u",
                                   pos=ask_service.Position(3, 1), question="Where did the traveller rest?",
                                   history=[], read_paragraphs=world.read, daily_limit=9))
    chat = Chat()
    assert ask().source == "model"
    assert not world.rows("SELECT 1 FROM ai_answers")
    chat.merge_during_answer = False
    assert ask().source == "model" and ask().source == "cache"
    run(ai.close())


@pytest.fixture
def api(world, monkeypatch):
    """The real app, books from `world`, AI tables from settings.AI_DB_PATH."""
    from app.api import ai as ai_api, novels, user as user_api
    from app.api.deps import AuthenticatedUser, get_current_user
    from app.main import app, lifespan
    world.d1.db.execute("INSERT INTO users (id, username, password) VALUES ('u1', 'reader', 'x')")
    world.d1.db.execute("UPDATE novels SET user_id = 'u1', is_public = 0 WHERE id = 'book'")
    world.d1.db.execute("INSERT INTO user_progress (user_id, novel_id, chapter_number, paragraph_index) "
                        "VALUES ('u1', 'book', 3, 1)")
    world.d1.db.commit()
    for module in (ai_api, novels, user_api):
        monkeypatch.setattr(module, "get_d1_client", lambda: world.d1)
    # Never the real bucket: .env in the repo root has production's keys.
    from app.services import cloudflare_service
    monkeypatch.setattr(cloudflare_service, "_r2_client", lambda: world.r2)
    if hasattr(novels, "_r2_client"):
        monkeypatch.setattr(novels, "_r2_client", lambda: world.r2)
    monkeypatch.setattr(d1_client, "_ai_db", None)
    monkeypatch.setattr(settings, "AI_FEATURES", "recap,ask")
    monkeypatch.setattr(settings, "AI_RUN_JOBS", False)
    monkeypatch.setattr(settings, "AI_DB_PATH", world.live)
    app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(id="u1", username="reader")

    async def start():
        async with lifespan(app):
            pass
    run(start())
    yield Http(app)
    app.dependency_overrides.pop(get_current_user)


def test_missing_file_is_created_and_recap_is_empty(world, api):
    assert api.get("/health").status_code == 200
    assert os.path.exists(world.live)
    assert api.get("/ai/status").status_code == 200
    assert api.get("/ai/recap?novel=book").status_code == 204
    assert api.get("/ai/cast?novel=book").status_code == 204


def test_recap_after_a_merge_without_a_restart(world, api):
    assert api.get("/ai/recap?novel=book").status_code == 204
    assert world.merge(world.export()) == 0
    out = api.get("/ai/recap?novel=book")
    assert out.status_code == 200 and [c["summary"] for c in out.json()["chapters"]] == ["One.", "Two."]


@pytest.mark.parametrize("problem", ["garbage", "unreadable", "no_folder_access"])
def test_unusable_file_breaks_only_the_ai_routes(world, api, problem, monkeypatch):
    bad = world.tmp / "bad" / "ai.sqlite"
    bad.parent.mkdir()
    bad.write_bytes(b"not a database" * 500)
    if problem == "unreadable":
        bad.chmod(0)
    elif problem == "no_folder_access":
        bad.parent.chmod(0)
    monkeypatch.setattr(d1_client, "_ai_db", None)
    monkeypatch.setattr(settings, "AI_DB_PATH", str(bad))
    from app.main import _open_ai_db
    try:
        _open_ai_db()  # what startup runs: logged, not raised
        assert api.get("/ai/recap?novel=book").status_code == 500
        assert api.get("/health").status_code == 200
        assert api.get("/novels").status_code == 200
        assert api.get("/user/progress").status_code == 200
        saved = api.post("/user/progress", json={"novelName": "book", "lastChapterRead": 2, "paragraphIndex": 1})
        assert saved.status_code == 200, saved.text
        assert world.d1.rows("SELECT chapter_number AS n FROM user_progress")[0]["n"] == 2
    finally:
        bad.parent.chmod(0o700)


def test_deleting_a_book_finishes_when_the_file_is_unusable(world, api, monkeypatch):
    bad = world.tmp / "bad.sqlite"
    bad.write_bytes(b"not a database" * 500)
    monkeypatch.setattr(d1_client, "_ai_db", None)
    monkeypatch.setattr(settings, "AI_DB_PATH", str(bad))
    out = api.request("DELETE", "/novel/book")
    assert out.status_code == 200, out.text
    assert not world.d1.rows("SELECT 1 FROM novels WHERE id = 'book'")


# ── CORS ─────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("environment,allowed", [("production", False), ("local", True)])
def test_ai_db_path_does_not_open_production_to_localhost(tmp_path, environment, allowed):
    code = f"""
import sys; sys.path.insert(0, {str(ROOT)!r})
sys.path.insert(0, {str(ROOT / "tests")!r})
from test_ai_db_file import Http
from app.main import app
c = Http(app)
for origin in ("http://localhost:4321", "http://127.0.0.1:8080", "http://localhost", "https://audiobook-web.netlify.app"):
    r = c.get("/health", headers={{"Origin": origin}})
    print("CORS", "yes" if r.headers.get("access-control-allow-origin") == origin else "no")
"""
    env = {**os.environ, "ENVIRONMENT": environment, "AI_DB_PATH": str(tmp_path / "ai.sqlite"),
           "LOCAL_DATA_DIR": ""}
    out = subprocess.run([sys.executable, "-c", code], env=env, cwd=tmp_path, capture_output=True, text=True, timeout=50)
    got = [line.split()[1] for line in out.stdout.splitlines() if line.startswith("CORS")]
    assert got == ["yes" if allowed else "no"] * 3 + ["yes"], out.stderr[-800:]
