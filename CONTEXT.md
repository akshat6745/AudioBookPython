# Session handoff: Haiku (Claude CLI) for novel analysis — 2026-12-13

Branch `ai-features` in this worktree. All commits local, nothing pushed.

## Standing rules
- Commit locally only. No push, deploy or prod migration without the user's OK.
- Ask before any paid GPU/API spend, and before every Kaggle GPU push.
- Test only on local data (local/snapshot, local/ai.sqlite, downloads/ai_eval/*). Never bulk-read
  prod D1. 0 requests to cloudflare.com (run_eval.py has a guard; summaries report `cloudflare_blocked`).
- Quality must not drop. No expert pruning (shelved).
- No subagents unless asked. Secrets stay in .env; never print them.
- Claude CLI runs on the user's Pro subscription. That is fine for the owner's own testing. It is
  NOT for serving app readers. Production Haiku must use the API (Batch API is 50% off).
- Before each Haiku run, tell the user the estimated share of the 5-hour limit, so they can note
  `/usage` before and after.

## What exists
- `scripts/ai_eval/haiku_cli_eval.py` (commit 6e21a50): runs production `insights.py`
  (from downloads/ai_eval/qwen4ar/input/ds) through `claude -p --model haiku`, via
  `run_eval.run_book`. The flags it passes are `--tools "" --strict-mcp-config
  --no-session-persistence --setting-sources "" --output-format json --json-schema`.
  It reads `structured_output` and strips ANTHROPIC_API_KEY so the subscription is used.
  - Usage: `python3 scripts/ai_eval/haiku_cli_eval.py --book <slug> [--chapters file] [--concurrency 3]`
  - Output: `downloads/ai_eval/haiku-cli/<book>.jsonl` and `<book>.summary.json`.
- Chapter sets:
  - `downloads/ai_eval/qwen4ar/input/ds/chapters.jsonl`: 40 chapters, 4 each from 10 Gutenberg books.
  - `downloads/ai_eval/gutenberg_all/chapters.jsonl`: 908 chapters from 20 books, including Treasure
    Island (37 chapters).
- Qwen outputs for the same 40 chapters, used for comparison:
  - `downloads/ai_eval/qwen4-modal/qwen3-30b-a3b.jsonl`
  - `downloads/ai_eval/qwen4-modal/qwen4-35b-a3b.jsonl`
- The Way of Kings is in the local snapshot (local/), not in Gutenberg. Export it from local data only.

## Results so far (Haiku 5.5 via CLI)
- **Pride and Prejudice, ch 32–35** (about 4 normal chapters):
  - 76 s, 9 calls, 0 invalid outputs.
  - 93k input / 23k output tokens, $0.023 at list price.
  - Speakers: every line where the three models disagreed was hand-checked, and Haiku was right on
    all of them except one ambiguous line. Qwen4 gave Elizabeth's lines to Mrs. Collins and swapped
    Elizabeth and Fitzwilliam. Qwen3 dropped or misassigned lines.
  - Summaries: as detailed as Qwen4's, with no errors found. Qwen4 called Anne the "late niece".
  - Cast: more complete than Qwen3's.
  - Minor issue: "Lady Catherine De Bourgh" vs "Lady Catherine". Same person, but it splits names.
- **Sherlock Holmes, ch 9–12** (whole stories, 34k words, 768 quoted lines):
  - 216 s, 50 calls, 0 invalid outputs.
  - 479k input / 115k output tokens, $0.116 at list price.
  - **This used 1% of the user's Pro 5-hour limit**, so a 100k-word novel is about 3%.
  - Speakers agree with Qwen4 on 84–96% of lines and with Qwen3 on only 40–67%. These
    disagreements were not hand-checked.
- Speed comparisons with Qwen are not apples to apples (Qwen ran on a Modal L40S).

## Why 34k words cost 479k input tokens (measured by rebuilding the prompts locally)
- Chapter text, read once for summaries: 46k.
- Dialogue sent again for speaker attribution: 41k.
- JSON schemas sent with every call: 30k.
- Instructions: 13k.
- Known-cast line: 10k.
- **Our prompts total about 140k.**
- CLI overhead: about 2.5k per call × 50 calls, roughly 125k.
- With `--json-schema`, the CLI runs 2 turns, so each prompt is sent again as a cached read
  (roughly 215k).
- Output (115k) is the biggest cost driver: a speaker plus delivery (emotion/intensity/volume) per
  line, and character facts. Output costs 5× as much per token as input.
- There are so many calls because the parts were sized for Qwen on T4: speaker parts of 24 lines
  (SPEAKER_PART_LINES) and story parts of 20k characters (PART_CHARS).

## Agreed plan (the user approved the strategy; nothing built yet)
Build it as a Haiku-only "lean" mode in the eval script. Production and Qwen settings stay
unchanged. Each piece needs its own on/off setting so a quality drop can be traced to one piece.

1. **One CLI session per chapter** (`--session-id`, then `--resume`). Send the chapter once; later
   turns ask for speakers by paragraph number, and earlier turns are cached reads (about 10% of the
   cost). Not one session per book with compaction: that was rejected. Compaction rewrites history
   (breaks the cache), costs output tokens, keeps whatever it likes, carries errors forward, and
   doesn't match production's per-chapter jobs.
2. **Bigger pieces.** One story call per chapter and about 150 speaker lines per turn
   (about 50 calls down to about 8).
3. **JSON in the prompt instead of `--json-schema`**, so there's no second turn and no schema tool.
   Keep the validate-and-retry step.
4. **Compact output.** Number the cast, return rows like `[para, cast#, emotion, intensity, volume]`,
   and convert back in code to the exact production structure.
5. **`--effort low`** as a separate toggle. It's the most likely to hurt quality.
6. **Pack consecutive small chapters** into one call (about 8–10k words), with chapter markers and
   per-chapter outputs. Front matter under MIN_STORY_WORDS already makes no call.
7. **Storyline (thread) notes instead of a "previous chapter" context.**
   - Each chapter's output includes a thread label (POV + timeline, e.g. "Kaladin/present",
     "Kaladin/flashback", "Shallan/present") and a scene note of about 100 tokens: who's present,
     where, the ongoing action, and who spoke last.
   - Keep the latest note per thread. Each prompt carries the notes of the 5–6 most recently active
     threads. The model says which thread it continues or starts a new one; one-off interludes age
     out (names stay in the known cast).
   - The speaker pass gets the verbatim tail (last few lines plus their speakers) of the **last
     chapter of the same thread**. The story pass runs first and identifies the thread.
   - Spoiler-safe: only earlier chapters feed later ones. Chapters must be processed in order.
   - Optional toggle: the previous chapter's 2-line summary.
   - This is not the existing `app/services/ai/arcs.py`, which builds summaries of fixed chapter
     ranges after analysis, for Ask.

Estimated effect of 1–5 (unmeasured): input 479k → 60–80k and output 115k → 50–60k, so about
0.3–0.5% of the 5-hour limit for the 4 Sherlock stories.

## Next step (ask the user first: about 5% of the 5-hour limit)
- Build the lean mode (1–7, each with its own toggle).
- Run a baseline and a lean pass on:
  - *The Way of Kings*, the first ~12 chapters (prologue, Kaladin present/flashback, Shallan,
    interlude). This tests thread picking.
  - *Treasure Island*, ch 16–24 (the stockade siege). This tests a scene running across chapters.
- Then rerun the 4 Sherlock stories for the token and `/usage` comparison.
- Hand-check every speaker disagreement, especially the first lines of each chapter, plus every
  thread label.
- Report tokens, calls, list cost, the `/usage` change and quality per toggle.

## Edge cases to consider
- Fixed per-call overhead dominates tiny chapters: pack them.
- Very long chapters: Haiku has a 1M context, but keep speaker turns at about 150 lines so output
  stays complete. Watch for truncated JSON and missed lines on long dialogue runs.
- A chapter opening mid-conversation: needs the same thread's tail with speakers.
- Non-fixed POV rotation (WoK): runs of the same POV, flashbacks, interludes, possibly an
  unlabelled POV. The thread must come from the text, not from position.
- Epigraphs and italic text (WoK): production already marks italic paragraphs; keep
  `with_italic_marks`.
- Name variants ("Lady Catherine De Bourgh" vs "Lady Catherine"): rely on canonical_speaker and
  aliases. Check that compact cast numbering doesn't break this.
- Narrator lines and thoughts in quotes (e.g. "were Colonel Fitzwilliam's words"): ambiguous.
  Don't count them as errors blindly.
- Letter fragments and quoted signs ("Accompanied by their aunt"): may correctly get no speaker.
- A thread note that is wrong poisons later chapters of that thread. Validate names in notes
  against the text and cast (as guard_names does).
- Processing out of order (production look-ahead jobs): threads require reading order. Decide how
  to handle a chapter whose thread state isn't ready (wait, or run without notes).
- A failed chapter mid-sequence: later chapters fall back to no note for that thread; never block
  the book.
- Front matter, parts and contents pages: no model call (MIN_STORY_WORDS).
- Rate and usage limits: concurrency 3 worked; long runs can hit the 5-hour limit. Keep results
  incremental (the jsonl is written per chapter).

## Other open items (unchanged from earlier)

- **To review, not confirmed on a real book (noted 2026-12-23): similar names may merge two characters.** `short_form()` in `app/services/ai/insights.py` (added in b5f09e0, not live) treats a first name that starts another as the same person. Seen only with made-up input: with "Ann Lee" known, `guard_names` and `canonical_speaker` turn a new "Anna Lee" into "Ann Lee", even when the text names both. It is intended for "Huck Finn" / "Huckleberry Finn" (`tests/test_story_arcs.py:744`).
  First check whether it happens in the analysed books: look for pairs with the same last name where one first name starts the other, and see whether they are two people. If none are, close this. Possible fix: don't merge when the chapter's text has both full names.
- Qwen4 small Kaggle GPU test: run 3 was stuck in the queue and the user cancelled it (status
  CANCEL_ACKNOWLEDGED). It has not been re-pushed. Ask before any push. See JOBS.md and memory
  `qwen4-on-kaggle-t4`.
- Pending user decisions:
  - Alibaba API key and OK (<$1) for the qwen3.8-flash / qwen-flash comparison.
  - Whether to plan distilling Qwen4 into a smaller student model.

## Lean mode: built 2026-12-13, not yet run against Haiku
- `scripts/ai_eval/haiku_lean.py`: run with `haiku_cli_eval.py --lean [--no-session --no-big --no-prompt-json
  --no-compact --no-effort-low --no-pack --no-threads --prev-summary] [--first N --last M] --tag NAME`.
  Each run writes `<book>.<tag>.jsonl`, `.summary.json` (with the token split) and `.calls.json` (one entry per CLI call).
- Chapter sets: `downloads/ai_eval/lean/{wok,ti,sh}.jsonl`. WoK is DB ch 1–22 from local/dev.sqlite + local/r2 via
  `export_local_chapters.py` (no italic column locally). TI is dataset ch 16–24 (= book XIV–XXII).
- `lean_tokens.py`: dry estimate with no model calls, calibrated to the measured Sherlock baseline. The fake replies
  explain only ~28% of the measured output, so the rest is most likely Haiku's default (medium-effort) thinking.
  The effect of `--effort low` can't be estimated dry.
- Tests: `../AudioBookPython/.venv/bin/python -m pytest tests/test_haiku_lean.py`.
- Untested until the first real run: whether `--resume` turns really hit the prompt cache (check cache_read in .calls.json).

## Status 2026-12-13 (later)
- Phase 1 done (baseline vs first lean) and fixes made (0594945). `--seed X.lean.jsonl` continues a book from earlier lean results.
- Continuation runs `*.lean2.jsonl` (fixed lean, NEW chapters): TI dataset ch 25–37, Sherlock ch 13–16, WoK DB ch 23–33.
  Earlier lean records (WoK 1–22, TI 16–24, Sherlock 9–12) used the old code (cast-number rows): their speakers are weaker.
  TI ch 1–15 and Sherlock ch 1–8 are not analysed yet. Run files: downloads/ai_eval/lean/phase3.sh.
- Not yet done: Phase 2 (one setting off at a time), full summary comparison, baseline on new chapters (none exists, so no disagreement list).

## Usage tracking (do this around every Haiku phase)
- Before: `python3 scripts/ai_eval/usage_snapshot.py --phase KEY --before --title "Phase N: ..."`; after the runs: `--after`.
  It runs `claude -p "/usage"` (no model call, free) and stores the 5-hour and weekly percentages.
- Then `python3 scripts/ai_eval/lean_ledger.py` rebuilds `scripts/ai_eval/results/haiku-usage-ledger.md` (runs, tokens, list cost, /usage change per phase).
- The 5-hour % counts ALL Claude Code use in the window, the interactive chat included, not only the Haiku runs.
- Name run tags so the ledger groups them: `lean-no-pack`, `lean-no-session`, ... go to phase p4.

## Status 2026-12-13 (end of autonomous session)
- Final defaults and all measurements: `scripts/ai_eval/results/2026-12-13-haiku-lean.md`; cost ledger: `haiku-usage-ledger.md`.
- Analysed locally with Haiku (outputs in downloads/ai_eval/haiku-cli/): The Shining (all 38 chapters, `the-shining.final`), WoK DB ch 1-38, Treasure Island ch 3-37, Sherlock ch 9-16, P&P ch 2-10, Haunting Adeline 5 chapters (test).
- Next: import into local ai.sqlite? (not done); fix name-variant splits; production = API with thinking disabled + Batch API.
