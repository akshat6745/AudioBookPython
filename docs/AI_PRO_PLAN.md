# AI features: production plan and Pro tier

Status 2026-12-09: answering logic done and tested (Workers AI qwen3.8-27b:
34/34 by hand, 0 spoiler leaks; see `docs/ASK_FAILURE_CASES.md`). Nothing below
is built unless marked.

## How a question is answered (built)
1. Reader asks in the Ask panel -> `POST /ai/ask`.
2. Backend reads the reader's saved position; nothing after it is used.
3. Free shortcuts: glossary ("Who is X?") from stored facts; cached answers.
4. Per-reader daily limit and app-wide spend cap (`AI_MONTHLY_BUDGET_USD`).
5. Prompt (~4,000 tokens): last 3 chapter summaries, current chapter's
   sections so far, the ~1,000 words just heard, character list with facts,
   up to 6 passages found by keyword + meaning search (epigraphs left out).
6. One hosted model call; answer + chapters it drew on.

Only that prompt leaves our systems. Book text stays in R2; analysis and the
search index stay in our AI database.

## Phase 1: background pipeline
1. **Upload -> index job.** Chunk every chapter (~150 words), embed (Workers
   AI `@cf/qwen/qwen3-embedding-0.6b`, ~4,000 neurons for a 10,000-page book),
   store in the AI database on the server. Not D1: per-question vector scans
   would hit D1's read limits (the 2026-12-06 outage).
2. **Upload -> analysis queue; one nightly Modal batch.** All queued chapters
   from all books in one L40S start (model load ~2 min paid once), same
   `insights.py`, results imported automatically. Productionise
   `scripts/ai_eval/modal_eval.py`. Cost ~$0.0014/chapter (run 13).
3. **Arc summaries** in the same batch: every 10 chapter summaries -> an arc
   report; every 10 arcs -> a part report. Text-only. Prompt change: local
   real-model check first.
4. **Ask uses arc reports** for broad questions ("what happened in arc X"):
   arc reports -> chapter reports -> passages.

## Phase 2: production readiness
5. Hosted chat settings: API key + thinking off for the chosen provider
   (Gemini or Workers AI, by the 68-question test); spend cap must cover it.
6. AI database (SQLite) on the server via `AI_DB_PATH`, with backups.
7. Merge `ai-features`, deploy backend and website (owner's OK; production
   runs `r2-player-api`).

## Phase 3: Pro tier (decisions pending)
8. Pro flag on the user. Free: recap + 10 questions/day on the public library
   (each book analysed once, shared). Pro: own uploads analysed + more
   questions.
9. Payments: Stripe on the website first; Play/App Store billing (15% cut)
   if sold in the apps.

Proposed: Pro $3/month, up to 1,000 newly analysed chapters/month.
Worst case per Pro user ~$1.40 GPU + ~$0.60 chat + ~$0.40 fees: break-even;
typical readers (50-chapter novels) cost far less.

| Book | Chapters | Analysis (one time) | Index |
|---|---|---|---|
| Novel | ~50 | ~$0.07 | < $0.01 |
| Web novel, 10,000 pages | ~3,000 | ~$4.20 | a few cents |

Open: price and cap; web-only or in-app payments first.
