-- =========================================================
-- Cloudflare D1 Schema for AudioBookPython
-- Run via:  wrangler d1 execute audiobookpython-db --file=sql/d1_schema.sql
-- Or:       paste into Cloudflare D1 Console
-- =========================================================

-- ── NOVELS ────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS novels (
    id              TEXT PRIMARY KEY,           -- slug e.g. "shadow_slave"
    title           TEXT NOT NULL,
    author          TEXT,
    description     TEXT,
    cover_url       TEXT,                       -- R2 path or CDN URL
    language        TEXT DEFAULT 'en',
    total_chapters  INTEGER DEFAULT 0,
    user_id         TEXT REFERENCES users(id),  -- owning user (NULL = unowned)
    is_public       INTEGER DEFAULT 0,          -- 1 = accessible by all users
    created_at      TEXT DEFAULT (datetime('now')),
    updated_at      TEXT DEFAULT (datetime('now'))
);

-- ── CHAPTERS (metadata only — content in R2) ──────────────
CREATE TABLE IF NOT EXISTS chapters (
    id              TEXT PRIMARY KEY,           -- e.g. "shadow_slave_ch_1"
    novel_id        TEXT NOT NULL REFERENCES novels(id) ON DELETE CASCADE,
    chapter_number  INTEGER NOT NULL,
    title           TEXT,
    r2_content_path TEXT NOT NULL,              -- "novels/shadow_slave/chapter_1.txt.gz"
    r2_audio_path   TEXT,                       -- "audio/shadow_slave/chapter_1.mp3"
    word_count      INTEGER,
    file_size_bytes INTEGER,
    italic_paragraphs TEXT,                     -- JSON list of wholly italic paragraph indexes (sql/add_italic.sql)
    created_at      TEXT DEFAULT (datetime('now')),
    updated_at      TEXT DEFAULT (datetime('now')),
    UNIQUE(novel_id, chapter_number)
);

-- ── USERS ─────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS users (
    id            TEXT PRIMARY KEY DEFAULT (lower(hex(randomblob(16)))),
    username      TEXT UNIQUE NOT NULL,
    password      TEXT NOT NULL,                -- bcrypt hash, or '!nopassword' for Google-only accounts
    google_sub    TEXT,                         -- Google's stable per-user id; NULL for password accounts
    email         TEXT,
    auth_provider TEXT NOT NULL DEFAULT 'password',   -- 'password' | 'google'
    plan          TEXT NOT NULL DEFAULT 'free',       -- 'free' | 'pro' (sql/add_pro_plan.sql)
    created_at    TEXT DEFAULT (datetime('now')),
    updated_at    TEXT DEFAULT (datetime('now'))
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_users_google_sub ON users(google_sub);

-- ── USER PROGRESS ─────────────────────────────────────────
CREATE TABLE IF NOT EXISTS user_progress (
    id              TEXT PRIMARY KEY DEFAULT (lower(hex(randomblob(16)))),
    user_id         TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    novel_id        TEXT NOT NULL REFERENCES novels(id) ON DELETE CASCADE,
    chapter_number  INTEGER NOT NULL DEFAULT 1,
    audio_position  REAL DEFAULT 0.0,           -- seconds into audio
    paragraph_index INTEGER,                    -- 0-based into chapter content (title not counted); NULL = chapter start
    updated_at      TEXT DEFAULT (datetime('now')),
    UNIQUE(user_id, novel_id)
);


-- ── INDEXES ───────────────────────────────────────────────
CREATE INDEX IF NOT EXISTS idx_novels_user_id  ON novels(user_id);
CREATE INDEX IF NOT EXISTS idx_chapters_novel_id ON chapters(novel_id);
CREATE INDEX IF NOT EXISTS idx_chapters_order    ON chapters(novel_id, chapter_number);
CREATE INDEX IF NOT EXISTS idx_progress_user     ON user_progress(user_id);

-- Saved passages (bookmarks). paragraph_index follows user_progress:
-- 0-based into chapter content, title not counted.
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

CREATE TABLE IF NOT EXISTS feedback (
    id          TEXT PRIMARY KEY DEFAULT (lower(hex(randomblob(16)))),
    user_id     TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    kind        TEXT NOT NULL,      -- bug | idea | other
    message     TEXT NOT NULL,
    page        TEXT,               -- path on the site it was sent from
    created_at  TEXT DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_feedback_created ON feedback(created_at);
