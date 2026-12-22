-- =========================================================
-- Migration: AI features foundation (docs: AudiobookAppFlutter/docs/AI_FEATURES_PLAN.md)
-- Apply to production D1 only after the owner's OK, through the D1 HTTP API
-- (wrangler isn't logged in). Safe to re-run (IF NOT EXISTS).
-- =========================================================

-- One row per analysed chapter, shared by every listener.
CREATE TABLE IF NOT EXISTS chapter_insights (
    novel_id        TEXT NOT NULL,
    chapter_number  INTEGER NOT NULL,
    summary         TEXT NOT NULL,      -- <= 80 words, nothing past this chapter
    sections        TEXT NOT NULL DEFAULT '[]',  -- JSON [{end: last paragraph index, summary}] in order
    characters      TEXT NOT NULL,      -- JSON [{name, aliases[], role, voice_hint}]
    speakers        TEXT NOT NULL,      -- JSON {paragraph_index: name}
    delivery        TEXT NOT NULL DEFAULT '{}',  -- JSON {paragraph_index: {emotion, intensity 1-3, volume}}
    mood_tags       TEXT NOT NULL,      -- JSON, from the fixed list of 12
    is_story        INTEGER NOT NULL DEFAULT 1,  -- 0 = front/back matter: no recap, no speakers
    model           TEXT NOT NULL,
    prompt_version  INTEGER NOT NULL,
    created_at      TEXT DEFAULT (datetime('now')),
    PRIMARY KEY (novel_id, chapter_number)
);

-- Work queue. Jobs are claimed with one UPDATE ... RETURNING lease query so
-- two gunicorn workers never process the same chapter.
CREATE TABLE IF NOT EXISTS ai_jobs (
    novel_id        TEXT NOT NULL,
    chapter_number  INTEGER NOT NULL,
    priority        INTEGER DEFAULT 0,  -- unix time of the enqueue; lower runs first
    status          TEXT DEFAULT 'queued', -- queued | leased | done | failed
    attempts        INTEGER DEFAULT 0,
    leased_until    TEXT,
    error           TEXT,
    PRIMARY KEY (novel_id, chapter_number)
);
CREATE INDEX IF NOT EXISTS idx_ai_jobs_claim ON ai_jobs(status, priority);

-- Spend per UTC day and provider. units = neurons (Workers AI) or tokens.
CREATE TABLE IF NOT EXISTS ai_usage (
    day             TEXT NOT NULL,
    provider        TEXT NOT NULL,
    units           REAL NOT NULL DEFAULT 0,
    usd             REAL NOT NULL DEFAULT 0,
    PRIMARY KEY (day, provider)
);

-- "Ask the book" answer cache (step 3).
CREATE TABLE IF NOT EXISTS ai_answers (
    key             TEXT PRIMARY KEY,
    answer          TEXT NOT NULL,
    created_at      TEXT DEFAULT (datetime('now'))
);

-- "Ask the book" per-user daily quota (step 3).
CREATE TABLE IF NOT EXISTS ai_quota (
    user_id         TEXT NOT NULL,
    day             TEXT NOT NULL,
    asks            INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (user_id, day)
);

-- Requests to the chat model in the last minute, all workers together, so the
-- app stays under the model's per-minute limit. Older rows are deleted.
CREATE TABLE IF NOT EXISTS ai_calls (
    at              REAL NOT NULL,      -- unix time
    user_id         TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_ai_calls_at ON ai_calls(at);

-- Ask the book: the story is searched in passages of ~150 words (consecutive
-- paragraphs of one chapter, start..end inclusive), filled lazily up to the
-- asker's chapter. Keyword index and embeddings (float32, unit length).
CREATE VIRTUAL TABLE IF NOT EXISTS chunk_fts USING fts5(
    novel_id UNINDEXED, chapter_number UNINDEXED, start_index UNINDEXED,
    end_index UNINDEXED, text, tokenize='porter');

CREATE TABLE IF NOT EXISTS chunk_vec (
    novel_id        TEXT NOT NULL,
    chapter_number  INTEGER NOT NULL,
    start_index     INTEGER NOT NULL,
    end_index       INTEGER NOT NULL,
    vec             BLOB NOT NULL,
    PRIMARY KEY (novel_id, chapter_number, start_index)
);

-- kind: 'fts', or the embedding model's name.
CREATE TABLE IF NOT EXISTS chunk_done (
    novel_id        TEXT NOT NULL,
    chapter_number  INTEGER NOT NULL,
    kind            TEXT NOT NULL,
    PRIMARY KEY (novel_id, chapter_number, kind)
);

-- Ask the book: the analysis's section summaries as searchable notes (one row
-- per section, with the paragraph range it covers), embedded lazily.
CREATE TABLE IF NOT EXISTS note_vec (
    novel_id        TEXT NOT NULL,
    chapter_number  INTEGER NOT NULL,
    start_index     INTEGER NOT NULL,
    end_index       INTEGER NOT NULL,
    model           TEXT NOT NULL,
    text            TEXT NOT NULL,
    vec             BLOB NOT NULL,
    PRIMARY KEY (novel_id, chapter_number, start_index, model)
);
