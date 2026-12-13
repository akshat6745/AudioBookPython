# Novel analysis: rollout plan, hosting and user access

Status 2026-12-13. Nothing here is deployed. Local results exist for several
books (see `scripts/ai_eval/results/2026-12-13-haiku-lean.md`). Builds on
`docs/AI_PRO_PLAN.md`; this doc covers what changes now that the Haiku "lean"
mode exists and where the data lives.

## 1. What is produced, and by what

One row per chapter in `chapter_insights`: summary, section summaries,
characters (name, aliases, facts), speaker per quoted paragraph, mood tags,
`is_story`. Plus chunk/embedding tables for search (`chunk_vec`, `chapter_vec`).

| Source | Where it runs | Cost | Use for |
|---|---|---|---|
| Claude CLI on the owner's Pro plan (`haiku_cli_eval.py --lean`) | owner's Mac | ~$1.9 per million words list price, drawn from the 5-hour limit | owner's own testing and the free public library (a few dozen books, once each) |
| Claude API, Haiku 5.5, thinking disabled, Batch API | server-side job | list price halves with Batch; no hidden thinking (70% of CLI output tokens) | everything users upload (Pro) |
| Qwen3-30B nightly Modal batch (existing plan) | Modal L40S | ~$0.0014/chapter | fallback if API cost matters more than quality |

The Pro subscription is for the owner's testing only; serving users must use
the API. Production `insights.py` and the Qwen path stay unchanged until the
API path passes the same hand-check.

## 2. Where the data is hosted

**Decision (already in AI_PRO_PLAN step 6): a SQLite file on the GCE VM, not
Cloudflare D1.**

- Path: `AI_DB_PATH=/home/aaggarwal/data/ai.sqlite`, outside the release folder
  so deploys don't touch it; mounted into the container as a volume.
- Why not D1: per-question vector scans exceed D1's row-read limits (the
  2026-12-06 outage). Book text and audio stay in R2; users, novels, chapters
  and reading progress stay in D1. Only AI tables are on the VM.
- Size: the local file is 18 MB for 267 analysed chapters plus their search
  index (~70 KB per chapter, rough), so ~3.5 GB per 1,000 novels of 50
  chapters. Check VM disk before loading. The VM is an e2-micro (969 MB RAM), so
  SQLite's page cache must stay small; never load the vectors into memory.
- Backups: nightly `sqlite3 .backup` to a private R2 bucket (versioned), plus a
  copy before every deploy. The file is rebuildable from the analysis outputs
  (`import_insights.py` is idempotent) so loss costs money, not data.
- Single writer: the import job runs on the VM (or uploads a finished file and
  swaps it atomically). The API only reads, plus the answer cache and usage
  counters.

## 3. How users reach it

Users never touch the database. Reads go through the existing authenticated API:

| Endpoint | Returns | Spoiler rule |
|---|---|---|
| `GET /ai/status` | which AI features are on | none |
| `GET /ai/recap?novel=` | last 3 chapter summaries + "so far in this chapter" | only text before the user's saved paragraph |
| `POST /ai/ask` | answer + chapters used | prompt built only from text up to the saved position |
| (new) `GET /novels/{id}/cast` | characters with facts known so far | facts up to the saved chapter |
| (new) speaker map, used by TTS | `{paragraph: speaker}` for a chapter | none; voices only |

Access control: same bearer-token auth and `resolve_novel_id` visibility rules
as chapters (private uploads resolve only for their owner). Library books are
analysed once and shared by all readers; per-reader limits and the monthly
spend cap apply to Ask only.

Speaker data is stored but **no endpoint serves it yet**; voice-per-character
needs the new speaker endpoint plus the TTS change (separate task, after
sign-off on quality).

## 4. Steps

1. **Finish local analysis** (owner's Mac, CLI): Gutenberg library, then the
   fantasy books. Per batch ~1M words; record `/usage` before/after with
   `scripts/ai_eval/usage_snapshot.py`. Est. total $5.7 list for the 3.0M words
   still to do (~50% of one 5-hour window, in 2-3 batches).
2. **Import locally**: `scripts/ai_eval/import_insights.py` only accepts a
   chapter whose text equals the stored chapter. Books not in the local app DB
   (Treasure Island, The Shining, Haunting Adeline, The Well of Ascension) need
   either a local upload into `local/dev.sqlite` first, or a read-only look at
   the cloud copy (needs owner OK). Alternatively re-export chapters from the
   cloud copy so paragraph numbers match by construction.
3. **Name-variant merge**: fix "Hallorann" vs "Dick Hallorann" splitting into
   two voices (alias-aware merge in the lean finish step; test first).
4. **Ship to the VM** (needs owner OK): create the data folder, copy the
   imported `ai.sqlite`, set `AI_DB_PATH`, redeploy per the deploy notes
   (keep the server `.env`; do not run `deploy.sh` as-is). Smoke test recap and
   ask on one library book with a throwaway account.
5. **API pipeline for uploads**: new-upload hook queues chapters; a worker calls
   Haiku through the Batch API with the lean prompts (thinking off, effort low,
   same validators), writes rows, marks `ai_jobs` done. Spend guard from
   `AI_MONTHLY_BUDGET_USD`. Needs a one-book cost check before enabling.
6. **Pro gating** and payments per `AI_PRO_PLAN.md` phase 3.

## 5. Risks

- Refusals on explicit books (Haunting Adeline type): a refused chapter fails
  alone and is retried or left unanalysed; the book still works. Decide whether
  explicit summaries are shown to readers.
- Duplicate uploads: same user + same title returns "already exists", so no
  second analysis; a different user's copy gets its own slug and is analysed
  again unless we dedupe by text hash (recommended before launch).
- Paragraph numbering differs between parsers (The Shining epub has no chapter
  markup); always import against the stored text, never against the eval text.
- Thinking cannot be fully disabled via the CLI; the API can, so API costs
  should come in below the CLI estimates.
