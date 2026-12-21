> The AI database is now a Docker volume: see [AI_DATABASE.md](AI_DATABASE.md), which replaces the paths and steps below.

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
- Single writer: imports run on the VM (or a finished file is uploaded and
  swapped atomically). The API reads, plus the answer cache and usage counters.

### Where each kind of data lives (target)

| Data | Home | Why |
|---|---|---|
| Book text, audio | R2 (existing) | already there |
| Users, novels, chapters, progress | D1 (existing) | small row reads |
| Per-chapter analysis (summary, sections, cast, speakers) | **R2 JSON**, `insights/<novel>/<chapter>.json`, written by the analysis job; **source of truth** | write once, read whole; no egress fees; rebuild everything else from it |
| Search index, answer cache, quotas, job queue | **SQLite on the VM** (`AI_DB_PATH`) | vector + keyword queries and atomic counters; R2 can do neither |

Until the R2 JSON export exists, `chapter_insights` in the VM SQLite file is
the store, loaded from local imports.

### Storage and recovery

- **Disk:** `/home/aaggarwal/data/ai.sqlite` on the VM's persistent disk,
  mounted into the container as a volume. Redeploys, container rebuilds and
  reboots leave it alone; nothing to re-upload. Set the boot disk's
  auto-delete off so deleting the VM keeps the disk.
- **Continuous backup:** [Litestream](https://litestream.io) runs beside the
  API and streams every SQLite change to a private R2 bucket
  (`audiobook-ai-backup`, S3 API) within seconds. Cost: cents a month.
- **Nightly snapshot:** `sqlite3 ai.sqlite ".backup ..."` to the same bucket,
  keep 14 days. Also take one before every deploy.
- **Restore on a new VM:** `litestream restore -o /home/aaggarwal/data/ai.sqlite
  s3://audiobook-ai-backup/ai.sqlite`, then start the API (the compose file
  runs restore first if the file is missing). Minutes, no model cost.
- **Total loss of the file and its backups:** rebuild from the R2 analysis
  JSON (or the local analysis outputs) with `import_insights.py`; the search
  index rebuilds lazily on first question (`ensure_index`). No model cost.
- **Not used:** Google Drive (no locking, rate limits, sync can corrupt a
  live SQLite file), the owner's Mac (not reachable from the server), D1 for
  vectors (read limits).
- **If a managed host is wanted later:** Turso (SQLite-compatible, keeps
  FTS5-style keyword search, hosts the file and its backups) is the first
  candidate; Cloudflare Vectorize second (embeddings already come from
  Workers AI, but its free tier holds only a few thousand 1024-dim chunks).
  Test either on one book locally before deciding.

## 3. How users reach it

Users never touch the database. Reads go through the existing authenticated API:

| Endpoint | Returns | Spoiler rule |
|---|---|---|
| `GET /ai/status` | which AI features are on | none |
| `GET /ai/recap?novel=` | last 3 chapter summaries + "so far in this chapter" | only text before the user's saved paragraph |
| `POST /ai/ask` | answer + chapters used | prompt built only from text up to the saved position |
| `GET /ai/cast?novel=` (built 2026-12-13) | characters met before the saved chapter, most present first, with role, aliases, facts, first chapter | only chapters before the saved one |
| (new) speaker map, used by TTS | `{paragraph: speaker}` for a chapter | none; voices only |

Access control: same bearer-token auth and `resolve_novel_id` visibility rules
as chapters (private uploads resolve only for their owner). Library books are
analysed once and shared by all readers; per-reader limits and the monthly
spend cap apply to Ask only.

Speaker data is stored but **no endpoint serves it yet**; voice-per-character
needs the new speaker endpoint plus the TTS change (separate task, after
sign-off on quality).

## 3a. Reader design (built 2026-12-13, local only)

One companion with two parts, the same on the website and in the app:
**Ask** (questions about the story so far) and **Characters** (who you've met,
tap for what the story has said about them). Both read only up to the saved
position, so neither can spoil. Recap ("Previously…") stays where it is.

**Website** (`audiobook-web`, branch `ai-features`):

| Screen width | Layout |
|---|---|
| ≥1280 px | Recap in the left margin; Ask / Characters tabs fill the right margin (up to 460 px on very wide screens). Text column 680 px, centred. |
| 1024–1279 px | Right column 360 px; the text shifts left to make room. Recap inline above the text. |
| <1024 px | "Ask the book" button opens a bottom sheet with the same tabs. Chapter header no longer overflows on phones. |

Panels appear only when the server has the feature on and data exists, so
books without analysis look as before (no empty column).

**App** (`AudiobookAppFlutter`, branch `ai-features`): an "Ask & characters"
bottom sheet in the Lamplight style (serif answers, amber accents, tabs),
opened from the reader's app bar and from Now Playing's quick actions next to
"Previously…". The conversation is kept per book while the app runs. Lumen
(the flagged redesign) does not show it yet.

**Start with what we have:** the books analysed locally (Way of Kings 1–38,
The Well of Ascension, Sherlock Holmes 9–16, Pride and Prejudice 2–7) are the
first ones to ship. Expand after looking at how readers use them.

## 3b. Going live: checklist (each step needs the owner's OK)

1. Push the three `ai-features` branches; merge into the deployed branches
   (backend `r2-player-api`, website `main` → Netlify, app release build).
2. VM: create `/home/aaggarwal/data`, mount it in `docker-compose.prod.yml`,
   set `AI_DB_PATH`, `AI_FEATURES=recap,ask`, `AI_CHAT_PROVIDER=anthropic` (Ask
   answers from Claude Haiku; default `local` uses the `AI_CHAT_URL` model),
   `ANTHROPIC_API_KEY`, `AI_MONTHLY_BUDGET_USD` (must be > 0 for Claude), `AI_ASK_DAILY_LIMIT` in the server `.env`.
3. Upload the imported AI database. It must match the **production** chapter
   text: re-run `import_insights.py` against the production books (read-only
   D1/R2 reads) so paragraph numbers are checked, not the local copies.
4. Litestream: create the R2 bucket and a token scoped to it; add the
   Litestream service to the compose file; test a restore on the Mac.
5. Deploy per the deploy notes (keep the server `.env`). Smoke test with a
   throwaway account: recap, cast, one question; check `ai_usage`.
6. Watch the first week's Ask spend and VM memory (e2-micro, 969 MB).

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
