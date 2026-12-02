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

-- Ask the book: full-text index of chapter paragraphs, filled lazily up to
-- the asker's chapter (never past it is needed: retrieval is filtered anyway).
CREATE VIRTUAL TABLE IF NOT EXISTS chapter_fts USING fts5(
    novel_id UNINDEXED, chapter_number UNINDEXED, paragraph_index UNINDEXED,
    text, tokenize='porter');

CREATE TABLE IF NOT EXISTS chapter_fts_done (
    novel_id        TEXT NOT NULL,
    chapter_number  INTEGER NOT NULL,
    PRIMARY KEY (novel_id, chapter_number)
);
