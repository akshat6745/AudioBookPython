-- =========================================================
-- Migration: saved passages (bookmarks)
-- Run BEFORE deploying the API code with /user/passages:
--   wrangler d1 execute audiobookpython-db --remote --file=sql/add_saved_passages.sql
-- Safe to re-run (IF NOT EXISTS).
-- =========================================================
CREATE TABLE IF NOT EXISTS saved_passages (
    id              TEXT PRIMARY KEY DEFAULT (lower(hex(randomblob(16)))),
    user_id         TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    novel_id        TEXT NOT NULL REFERENCES novels(id) ON DELETE CASCADE,
    chapter_number  INTEGER NOT NULL,
    paragraph_index INTEGER NOT NULL,
    text            TEXT NOT NULL,
    created_at      TEXT DEFAULT (datetime('now')),
    UNIQUE(user_id, novel_id, chapter_number, paragraph_index)
);
CREATE INDEX IF NOT EXISTS idx_passages_user_novel ON saved_passages(user_id, novel_id);
