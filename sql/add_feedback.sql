-- =========================================================
-- Migration: feedback sent from the website
-- Run BEFORE deploying the API code with /user/feedback (deleting an account
-- also clears its feedback, so that code needs the table too).
-- Read it with scripts/read_feedback.py. Safe to re-run (IF NOT EXISTS).
-- =========================================================
CREATE TABLE IF NOT EXISTS feedback (
    id          TEXT PRIMARY KEY DEFAULT (lower(hex(randomblob(16)))),
    user_id     TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    kind        TEXT NOT NULL,      -- bug | idea | other
    message     TEXT NOT NULL,
    page        TEXT,               -- path on the site it was sent from
    created_at  TEXT DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_feedback_created ON feedback(created_at);
