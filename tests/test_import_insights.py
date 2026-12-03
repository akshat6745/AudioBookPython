import pytest
"""Importing eval results: only chapters whose text matches what was analysed."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts" / "ai_eval"))

import import_insights  # noqa: E402
from tests.ai_fakes import SqliteD1, run  # noqa: E402

PARAS = {1: ["Title page."], 2: ['"Hello," said Mara.', "She left."], 3: ["Later."]}


def _run_dir(tmp_path):
    d = tmp_path / "run"
    d.mkdir()
    with open(d / "chapters.jsonl", "w") as f:
        for n, p in PARAS.items():
            f.write(json.dumps({"book": "b", "title": "The Book", "chapter": n,
                                "chapter_title": f"C{n}", "paragraphs": p}) + "\n")
    with open(d / "qwen3.jsonl", "w") as f:
        f.write(json.dumps({"book": "b", "chapter": 1, "ok": True, "summary": "Front.",
                            "characters": [], "mood_tags": [], "story": False,
                            "speakers": {}}) + "\n")
        f.write(json.dumps({"book": "b", "chapter": 2, "ok": True, "summary": "Mara greets.",
                            "characters": [{"name": "Mara", "aliases": []}],
                            "mood_tags": ["quiet-room"], "story": True,
                            "speakers": {"0": "Mara"},
                            "sections": [{"end": 1, "summary": "Mara greets and leaves."}]}) + "\n")
        f.write(json.dumps({"book": "b", "chapter": 3, "ok": False, "error": "x"}) + "\n")
    return d


def _db(stored):
    d1 = SqliteD1()
    d1.db.execute("INSERT INTO users (id, username, password) VALUES ('u1', 'u', 'x')")
    d1.db.execute("INSERT INTO novels (id, title, user_id) VALUES ('the-book', 'The Book', 'u1')")
    for n in stored:
        d1.db.execute("INSERT INTO chapters (id, novel_id, chapter_number, title, r2_content_path) "
                      "VALUES (?, 'the-book', ?, ?, ?)", [f"c{n}", n, f"C{n}", f"k{n}"])
    d1.db.commit()
    return d1


def test_imports_matching_chapters_with_story_flag(tmp_path):
    d1 = _db(PARAS)
    counts = run(import_insights.import_run(d1, str(_run_dir(tmp_path)),
                                            lambda key: PARAS[int(key[1:])]))
    assert counts == {"imported": 2, "failed_in_eval": 1}
    rows = d1.rows("SELECT chapter_number, summary, speakers, is_story, prompt_version "
                   "FROM chapter_insights ORDER BY chapter_number")
    assert [(r["chapter_number"], r["is_story"]) for r in rows] == [(1, 0), (2, 1)]
    assert json.loads(rows[1]["speakers"]) == {"0": "Mara"} and rows[1]["prompt_version"] == 3
    assert d1.rows("SELECT status FROM ai_jobs WHERE chapter_number = 2")[0]["status"] == "done"


def test_skips_a_chapter_whose_stored_text_differs(tmp_path):
    d1 = _db(PARAS)
    stored = {1: PARAS[1], 2: ["A different parse.", "She left."], 3: PARAS[3]}
    counts = run(import_insights.import_run(d1, str(_run_dir(tmp_path)),
                                            lambda key: stored[int(key[1:])]))
    assert counts["imported"] == 1 and counts["text_differs"] == 1
    assert [r["chapter_number"] for r in d1.rows("SELECT chapter_number FROM chapter_insights")] == [1]


def test_rerun_is_idempotent_and_unknown_books_are_counted(tmp_path):
    d1 = _db(PARAS)
    run_dir = str(_run_dir(tmp_path))
    run(import_insights.import_run(d1, run_dir, lambda key: PARAS[int(key[1:])]))
    run(import_insights.import_run(d1, run_dir, lambda key: PARAS[int(key[1:])]))
    assert d1.rows("SELECT count(*) AS n FROM chapter_insights")[0]["n"] == 2
    d1.db.execute("DELETE FROM novels")
    d1.db.commit()
    counts = run(import_insights.import_run(d1, run_dir, lambda key: PARAS[int(key[1:])]))
    assert counts["no_local_book"] == 2


def test_stored_title_paragraph_shifts_speaker_indexes(tmp_path):
    d1 = _db(PARAS)
    stored = {1: ["C1", *PARAS[1]], 2: ["C2", *PARAS[2]], 3: ["Other", "text"]}
    counts = run(import_insights.import_run(d1, str(_run_dir(tmp_path)),
                                            lambda key: stored[int(key[1:])]))
    assert counts["imported"] == 2 and counts["title_paragraph_offset"] == 2
    row = d1.rows("SELECT speakers FROM chapter_insights WHERE chapter_number = 2")[0]
    assert json.loads(row["speakers"]) == {"1": "Mara"}  # '"Hello," said Mara.' is now line 1
    row = d1.rows("SELECT sections FROM chapter_insights WHERE chapter_number = 2")[0]
    assert json.loads(row["sections"]) == [{"end": 2, "summary": "Mara greets and leaves."}]


@pytest.fixture(autouse=True)
def _short_test_chapters_count_as_story(monkeypatch):
    from app.services.ai import insights
    monkeypatch.setattr(insights, "MIN_STORY_WORDS", 0)
