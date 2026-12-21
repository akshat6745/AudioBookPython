-- =========================================================
-- Migration: Pro plan flag on users
-- Run BEFORE deploying the API code that reads users.plan:
--   wrangler d1 execute audiobookpython-db --remote --file=sql/add_pro_plan.sql
--
-- 'free' (every existing row) or 'pro'. Set by hand until payments exist:
--   python scripts/set_plan.py <username> pro
-- =========================================================
ALTER TABLE users ADD COLUMN plan TEXT NOT NULL DEFAULT 'free';
