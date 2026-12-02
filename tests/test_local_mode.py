"""Local development mode: SQLite + files instead of Cloudflare D1 + R2."""

import pytest
from botocore.exceptions import ClientError

from app.core import d1_client
from app.core.local_d1 import LocalD1Client
from app.core.settings import settings
from app.services import cloudflare_service
from app.services.local_r2 import LocalR2
from tests.ai_fakes import run


def test_local_d1_creates_every_table_and_round_trips(tmp_path):
    db = LocalD1Client(tmp_path / "dev.sqlite")
    tables = {r["name"] for r in db.rows("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"users", "novels", "chapters", "user_progress",
            "chapter_insights", "ai_jobs", "ai_usage"} <= tables
    run(db.execute("INSERT INTO ai_usage (day, provider, units, usd) VALUES ('d', 'p', 1, 0)"))
    assert run(db.query("SELECT units FROM ai_usage")) == [{"units": 1.0}]
    # Reopening keeps data and doesn't fail on the existing schema.
    again = LocalD1Client(tmp_path / "dev.sqlite")
    assert again.rows("SELECT count(*) AS n FROM ai_usage")[0]["n"] == 1


def test_local_r2_put_get_delete(tmp_path):
    r2 = LocalR2(tmp_path / "r2")
    r2.put_object(Bucket="local", Key="novels/a/chapter_1.txt.gz", Body=b"abc")
    assert r2.get_object(Bucket="local", Key="novels/a/chapter_1.txt.gz")["Body"].read() == b"abc"
    r2.delete_objects(Bucket="local", Delete={"Objects": [{"Key": "novels/a/chapter_1.txt.gz"}]})
    with pytest.raises(ClientError) as e:
        r2.get_object(Bucket="local", Key="novels/a/chapter_1.txt.gz")
    assert e.value.response["Error"]["Code"] == "NoSuchKey"


def test_local_r2_refuses_keys_outside_its_folder(tmp_path):
    with pytest.raises(ValueError):
        LocalR2(tmp_path / "r2").put_object(Bucket="local", Key="../../escape", Body=b"x")


def test_chapter_text_round_trips_through_the_real_helpers(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "LOCAL_DATA_DIR", str(tmp_path), raising=False)
    cloudflare_service._r2_client.cache_clear()
    cloudflare_service.get_chapter_paragraphs.cache_clear()
    try:
        key = cloudflare_service.upload_chapter_text_to_r2("book", 1, "One.\n\nTwo.")
        assert cloudflare_service.get_chapter_paragraphs(key) == ("One.", "Two.")
        assert (tmp_path / "r2" / "local" / key).is_file()
    finally:
        cloudflare_service._r2_client.cache_clear()
        cloudflare_service.get_chapter_paragraphs.cache_clear()


def test_get_d1_client_is_local_only_when_configured(tmp_path, monkeypatch):
    monkeypatch.setattr(d1_client, "_d1", None)
    monkeypatch.setattr(settings, "LOCAL_DATA_DIR", str(tmp_path), raising=False)
    assert isinstance(d1_client.get_d1_client(), LocalD1Client)
    monkeypatch.setattr(d1_client, "_d1", None)
    monkeypatch.setattr(settings, "LOCAL_DATA_DIR", None, raising=False)
    assert isinstance(d1_client.get_d1_client(), d1_client.D1Client)
    monkeypatch.setattr(d1_client, "_d1", None)


def test_ai_loop_does_not_start_when_jobs_are_off(monkeypatch):
    import app.main as main
    monkeypatch.setattr(settings, "AI_FEATURES", "recap", raising=False)
    monkeypatch.setattr(settings, "AI_RUN_JOBS", False, raising=False)
    assert main._start_ai_loop() is None


def test_get_ai_db_is_separate_only_when_configured(tmp_path, monkeypatch):
    monkeypatch.setattr(d1_client, "_d1", None)
    monkeypatch.setattr(d1_client, "_ai_db", None)
    monkeypatch.setattr(settings, "LOCAL_DATA_DIR", None, raising=False)
    monkeypatch.setattr(settings, "AI_DB_PATH", None, raising=False)
    assert d1_client.get_ai_db() is d1_client.get_d1_client()
    monkeypatch.setattr(settings, "AI_DB_PATH", str(tmp_path / "ai.sqlite"), raising=False)
    ai = d1_client.get_ai_db()
    assert isinstance(ai, LocalD1Client) and isinstance(d1_client.get_d1_client(), d1_client.D1Client)
    monkeypatch.setattr(d1_client, "_d1", None)
    monkeypatch.setattr(d1_client, "_ai_db", None)
