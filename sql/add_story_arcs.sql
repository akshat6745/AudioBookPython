-- =========================================================
-- Migration: big-picture memory for long books (app/services/ai/arcs.py).
-- Apply to production D1 only after the owner's OK. Safe to re-run.
-- =========================================================

-- Summary pyramid. level 1 = block (10 chapters), 2 = arc (a part of the book
-- or 50 chapters), 3 = saga (500 chapters). Ask uses a row only when
-- last_chapter is before the listener's chapter. Empty summary = nothing to
-- summarise (front matter only), kept so the node isn't rebuilt.
CREATE TABLE IF NOT EXISTS story_nodes (
    novel_id        TEXT NOT NULL,
    level           INTEGER NOT NULL,
    first_chapter   INTEGER NOT NULL,
    last_chapter    INTEGER NOT NULL,
    summary         TEXT NOT NULL,
    model           TEXT NOT NULL,
    prompt_version  INTEGER NOT NULL,
    created_at      TEXT DEFAULT (datetime('now')),
    PRIMARY KEY (novel_id, level, first_chapter)
);

-- How each main character changed in one arc (level 2) or saga (level 3).
CREATE TABLE IF NOT EXISTS character_timeline (
    novel_id        TEXT NOT NULL,
    level           INTEGER NOT NULL,
    first_chapter   INTEGER NOT NULL,
    last_chapter    INTEGER NOT NULL,
    character       TEXT NOT NULL,
    text            TEXT NOT NULL,
    model           TEXT NOT NULL,
    prompt_version  INTEGER NOT NULL,
    created_at      TEXT DEFAULT (datetime('now')),
    PRIMARY KEY (novel_id, level, first_chapter, character)
);
