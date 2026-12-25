"""Scripts that write data: what a wrong target, a second run or a crash does.
(Temporary databases, no network.)"""

import asyncio
import gzip
import importlib
import json
import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.core.local_d1 import LocalD1Client
from app.core.passwords import verify_password

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


@pytest.fixture
def d1():
    db = LocalD1Client(":memory:")
    db.db.executescript(
        """
        INSERT INTO users (id, username, password) VALUES ('u1', 'ann', 'x');
        INSERT INTO novels (id, title, total_chapters, is_public) VALUES ('dune', 'Dune', 2, 1), ('new', 'New', 0, 0);
        INSERT INTO chapters (id, novel_id, chapter_number, title, r2_content_path) VALUES
            ('dune_ch_1', 'dune', 1, 'One', 'novels/dune/chapter_1.txt.gz'), ('new_ch_1', 'new', 1, 'One', 'k');
        """)
    return db


class Supabase:
    """The few calls the migrations make."""

    def __init__(self, tables):
        self.tables = tables

    def table(self, name):
        rows, window = self.tables[name], [0, None]

        class Query:
            def __getattr__(self, _):
                return lambda *a, **k: self

            def range(self, a, b):
                window[:] = [a, b + 1]
                return self

            def execute(self):
                return SimpleNamespace(data=rows[window[0]:window[1]])

        return Query()


# ── The two migrations away from Supabase, run a second time ─────────────────

def _user_migration(monkeypatch, d1, users):
    module = importlib.import_module("migrate_users_to_d1")
    monkeypatch.setattr(module, "create_client", lambda *a: Supabase({"users_data": users}))
    monkeypatch.setattr(module, "get_d1_client", lambda: d1)
    return module


def test_migrating_users_again_keeps_where_people_are_now(d1, monkeypatch):
    d1.db.execute("INSERT INTO user_progress (user_id, novel_id, chapter_number) VALUES ('u1', 'dune', 40)")
    d1.db.commit()
    module = _user_migration(monkeypatch, d1, [
        {"username": "ann", "password": "old secret", "progress": [{"novelName": "Dune", "lastChapterRead": 3}]},
        {"username": "bob", "password": "bobs secret", "progress": [{"novelName": "dune", "lastChapterRead": 5}]}])
    asyncio.run(module.migrate(apply=False))
    assert len(d1.rows("SELECT * FROM users")) == 1          # a dry run writes nothing
    asyncio.run(module.migrate(apply=True))
    places = {r["username"]: r["chapter_number"] for r in d1.rows(
        "SELECT username, chapter_number FROM user_progress JOIN users ON users.id = user_id")}
    assert places == {"ann": 40, "bob": 5}
    users = {r["username"]: r["password"] for r in d1.rows("SELECT * FROM users")}
    assert users["ann"] == "x"
    assert users["bob"] != "bobs secret" and verify_password("bobs secret", users["bob"])


def _book_migration(monkeypatch, d1, files):
    """The script with a Supabase holding two old chapters of Dune."""
    monkeypatch.setenv("SUPABASE_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("SUPABASE_KEY", "x")
    module = importlib.import_module("migrate_to_cloudflare")
    r2 = SimpleNamespace(put_object=lambda Bucket, Key, Body, **_: files.update({Key: Body}))
    monkeypatch.setattr(module, "get_r2", lambda: r2)

    def statement(sql, params=None):
        with d1._lock:
            cur = d1.db.execute(sql, params or [])
            rows = [dict(r) for r in cur.fetchall()]
            d1.db.commit()
        return {"results": rows, "meta": {"rows_written": max(cur.rowcount, 0)}}

    monkeypatch.setattr(module, "d1_statement", statement)
    monkeypatch.setattr(module, "create_client", lambda *a: Supabase({
        "novels": [{"id": 7, "slug": "dune", "title": "Dune"}],
        "chapters": [{"id": n, "novel_id": 7, "chapter_number": n, "chapter_title": str(n),
                      "content": [f"Old text {n}."], "word_count": 3} for n in (1, 2)]}))
    return module


def test_migrating_books_again_keeps_the_text_stored_since(d1, monkeypatch):
    files = {"novels/dune/chapter_1.txt.gz": b"the newer text"}
    module = _book_migration(monkeypatch, d1, files)
    module.main([])
    assert len(files) == 1 and len(d1.rows("SELECT * FROM chapters")) == 2   # a dry run writes nothing
    module.main(["--apply"])
    assert files.pop("novels/dune/chapter_1.txt.gz") == b"the newer text"
    assert gzip.decompress(files.pop("novels/dune/chapter_2.txt.gz")) == b"Old text 2." and not files
    # Only its own books are recounted: 'new' is still being uploaded.
    assert {r["id"]: r["total_chapters"] for r in d1.rows("SELECT * FROM novels")} == {"dune": 2, "new": 0}


@pytest.mark.parametrize("since", [
    "UPDATE novels SET total_chapters = 1 WHERE id = 'dune'",                    # stored again, without "Contents"
    "UPDATE novels SET total_chapters = 0, user_id = 'u1' WHERE id = 'dune'",    # a reader's own, still being added
])
def test_migrating_books_again_adds_nothing_to_a_book_stored_since(d1, monkeypatch, since):
    d1.db.execute(since)
    d1.db.commit()
    before = d1.rows("SELECT id, total_chapters FROM novels")
    files = {}
    _book_migration(monkeypatch, d1, files).main(["--apply"])
    assert not files and len(d1.rows("SELECT * FROM chapters")) == 2
    assert d1.rows("SELECT id, total_chapters FROM novels") == before


# ── Replacing a book's text ──────────────────────────────────────────────────

def _passages(d1):
    return {r["text"]: (r["chapter_number"], r["paragraph_index"])
            for r in d1.rows("SELECT * FROM saved_passages")}


def test_saved_passages_next_to_each_other_all_move(d1):
    """One paragraph was added in front: 0 moves to 1, where 1 still is."""
    from reupload_novels import move_positions
    old = {1: ["First.", "Second.", "Third."]}
    for i, text in enumerate(old[1]):
        d1.db.execute("INSERT INTO saved_passages (user_id, novel_id, chapter_number, paragraph_index, text) "
                      "VALUES ('u1', 'dune', 1, ?, ?)", [i, text])
    d1.db.commit()
    rows = [{"chapter_number": 1}]
    new = [{"chapterNumber": 1, "content": ["Added.", *old[1]]}]
    asyncio.run(move_positions(d1, "dune", rows, old, new, apply=True))
    assert _passages(d1) == {"First.": (1, 1), "Second.": (1, 2), "Third.": (1, 3)}
    back = [{"chapterNumber": 1, "content": old[1]}]
    asyncio.run(move_positions(d1, "dune", rows, {1: ["Added.", *old[1]]}, back, apply=True))
    assert _passages(d1) == {"First.": (1, 0), "Second.": (1, 1), "Third.": (1, 2)}


def test_saved_passages_that_end_up_in_one_place_are_all_kept(d1):
    from reupload_novels import move_positions
    old = {1: ["Gone.", "Also gone.", "Stays."]}
    for i, text in enumerate(old[1]):
        d1.db.execute("INSERT INTO saved_passages (user_id, novel_id, chapter_number, paragraph_index, text) "
                      "VALUES ('u1', 'dune', 1, ?, ?)", [i, text])
    d1.db.commit()
    new = [{"chapterNumber": 1, "content": ["Stays.", "New.", "New too."]}]
    asyncio.run(move_positions(d1, "dune", [{"chapter_number": 1}], old, new, apply=True))
    got = _passages(d1)
    assert set(got) == set(old[1]) and len(set(got.values())) == 3 and got["Stays."] == (1, 0)


def test_passages_that_swap_places_step_aside():
    from reupload_novels import in_free_order
    at = {"a": (1, 0), "b": (2, 0), "c": (2, 5)}
    for row_id, to in in_free_order([("a", (1, 0), (2, 0), True), ("b", (2, 0), (1, 0), True),
                                     ("c", (2, 5), (2, 5), True)]):
        assert to not in at.values()
        at[row_id] = to
    assert at == {"a": (2, 0), "b": (1, 0), "c": (2, 5)}


# ── The analysis files ───────────────────────────────────────────────────────

def test_the_export_never_replaces_the_database_it_reads(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "ai.sqlite"
    db = LocalD1Client(source)
    asyncio.run(db.close())
    monkeypatch.setattr("app.core.d1_client.get_d1_client", lambda: None)
    before = source.read_bytes()
    module = importlib.import_module("scripts.ai_db.export_ai_db")
    monkeypatch.setattr(sys, "argv", ["export", "--db", "ai.sqlite", "--out", "./ai.sqlite"])
    with pytest.raises(SystemExit):
        asyncio.run(module.main())
    assert source.read_bytes() == before


@pytest.mark.parametrize("stored,kept", [(["A long chapter."], "new"), (["Another text."], "old")])
def test_arc_summaries_come_only_with_the_chapters_they_tell(d1, tmp_path, monkeypatch, stored, kept):
    """A run whose chapters don't match the stored book would tell the
    listener about other chapters, later ones included."""
    module = importlib.import_module("scripts.ai_eval.import_arcs_run")
    ai_db = LocalD1Client(":memory:")
    node = ("INSERT INTO story_nodes (novel_id, level, first_chapter, last_chapter, summary, model, "
            "prompt_version) VALUES ('dune', 1, 1, 10, ?, 'm', 1)")
    ai_db.db.execute(node, ["old"])
    ai_db.db.commit()
    (tmp_path / "chapters.jsonl").write_text(json.dumps(
        {"book": "dune", "chapter": 1, "title": "Dune", "paragraphs": ["A long chapter."]}) + "\n")
    (tmp_path / "model.jsonl").write_text(json.dumps(
        {"book": "dune", "chapter": 1, "ok": True, "summary": "s"}) + "\n")
    arcs = sqlite3.connect(tmp_path / "arcs.sqlite")
    from app.core.local_d1 import apply_schema
    apply_schema(arcs)
    arcs.execute(node, ["new"])
    arcs.commit()
    arcs.close()
    monkeypatch.setenv("LOCAL_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("AI_DB_PATH", "x")
    monkeypatch.setattr("app.core.d1_client.get_d1_client", lambda: d1)
    monkeypatch.setattr("app.core.d1_client.get_ai_db", lambda: ai_db)
    monkeypatch.setattr("app.services.cloudflare_service.get_chapter_paragraphs", lambda key: tuple(stored))
    d1.db.execute("DELETE FROM novels WHERE id = 'new'")
    if kept == "old":
        with pytest.raises(SystemExit):
            asyncio.run(module.main(str(tmp_path), "label"))
    else:
        asyncio.run(module.main(str(tmp_path), "label"))
    assert [r["summary"] for r in ai_db.rows("SELECT summary FROM story_nodes")] == [kept]
