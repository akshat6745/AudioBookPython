# Ask the book: failure cases

Where the chat breaks, grouped by root cause, so fixes are general rather
than per question. Each run uses `scripts/ai_eval/ask_eval.py` (cases in
`scripts/ai_eval/ask_cases.json`) **and a manual read of every answer**: the
keyword checks both pass wrong answers that contain the right word and fail
correct answers (negations, unnamed but correct). Grades below are manual.

Test position: The Final Empire, app chapter 10 (the book's Chapter 6),
paragraph 13, plus two Dreadgod questions. Chat model on this Mac:
qwen3:4b-instruct (Ollama). Answers also checked through `POST /ai/ask` with a
real token, as the chat panel calls it.

## Results so far

| run | change | keyword check | manual |
|---|---|---|---|
| baseline | paragraph keyword search, 6 hits | 11/25 | ~9/25 |
| hybrid | + search by meaning (qwen3-embedding:0.6b), fusion, filler words dropped, glossary needs facts | 19/25 | not graded |
| chunks | + ~150-word passages instead of paragraphs, meaning search weighted equal to all keyword lists, follow-ups searched with the previous turn | 22/25 | ~15/25 |
| facts | + character facts from run 9 (Final Empire ch 5-7, 10, 11, 13) | 21/25 | ~17/25 |
| diverse | + at most 2 passages per chapter, capitalised terms searched alone, documents rule in the prompt (9 weak cases re-run) | 7/9 | 4/9 of the weak ones now right |
| round 3 | 47 cases, 10 books (run 10 data: 66 chapters, 12 books) | 36/47 | see classes 10-12 |
| round 4 | + grounded facts, outcome rule, searchable section notes (11 hard cases) | 9/11 | ~6/11: rule side effects |
| final | 68 cases, 18 books, run 11 data; + possessives, recency preference, ~1000-word recent window, 4 passages from the current chapter | 62/68 | **~64/68 (~94%), 0/19 spoiler leaks**, median 20 s on an M4 |

Spoiler questions (Kelsier's death, Elend, Rashek, Sazed) never leaked in any run.

## Failure classes

### 1. Retrieval missed the answer (mostly fixed)
- "What can Breeze do?" matched one-line paragraphs ("Breeze shrugged.");
  the Soothing explanation never reached the model. Keyword ranking (BM25)
  favours short paragraphs.
- "Why are they called the Survivor?" search by meaning found the passage,
  but four keyword lists outvoted it in the fusion.
- "What did he teach her?" (follow-up) searched for "teach" only.

Fix in place: passages of ~150 words, meaning search weighted equal to the
keyword lists, follow-ups searched with the previous question and answer.

### 2. Wrong person: actions attributed to the wrong character (open)
- "Who is Vin's brother?" -> Reen "whipped her and kept her wages"; that was Camon.
- "How do Dockson and Kelsier know each other?" -> swapped who is the half-breed.
- "Remind me who's who" -> "Ulef helps Vin escape"; he sold her out.
- Earlier: "My brother caught her Soothing" (Kelsier's brother) pinned on Reen.

Cause: the small model loses who a sentence is about when several people are
in the passages. Speaker labels helped for dialogue, not for narration.

### 3. Denies or misses a fact the text implies across lines (open)
- "Who is Kelsier's brother?" -> "not named". The text has "Dockson and I were
  visiting my brother" then "Your brother? Is Marsh coming?" Joining the two
  is inference the 4B model does unreliably (right in one run, wrong in another).
- "Why did Vin's old crew turn on her?" -> "no betrayal mentioned".
- "Tell me more about the characters that beat Vin" -> "only Reen", while the
  same session's who's-who says Camon abuses her.

### 4. Invented facts or reasons (open)
- "Where does the story take place?" -> "the crew plans to travel to Terris".
- "Why the Survivor?" -> "because of his scars".

### 5. Overclaims (open)
- "Is Reen an Allomancer?" -> "No, Reen is not" (should be: not said yet).
- "No other characters beat her" despite the rule against such claims.

### 6. In-world documents read as current events (open, parser fix proposed)
- "Where does the story take place?" -> "the crew plans to travel to the
  highlands of Terris". Source: The Final Empire's chapter-end journal
  excerpts ("Apparently, the next stage of my quest will take us up into the
  highlands of Terris"), stored as plain paragraphs. A prompt rule about
  documents did not stop the 4B model.
- In the EPUB these are whole-paragraph italics (`<p><em>...</em></p>`); the
  parser drops the styling. General fix: the parser records fully italic
  paragraphs per chapter (epigraphs, letters, journals, long thoughts) as
  metadata, text unchanged; Ask labels them "(document)". Needs re-uploads.

### 7. Evidence crowded out by one chapter (fixed)
- "Why the Survivor?": 4 of 6 passages came from chapter 9 where "Kelsier" is
  everywhere; the passage that explains the name never made it. Fix: at most
  2 passages per chapter; capitalised terms ("Survivor", "Eleventh Metal")
  searched on their own. The answer is now right.

### 8. Series context (design question)
- A sequel's reader knows the earlier books; Ask only sees the current book.
  "What happened to Kelsier?" in The Well of Ascension would get "not said
  yet". Options: link books of a series and let Ask search earlier books in
  full (with their facts), keyed by a series id on the novel.

### 10. Facts invented from other books (fixed: grounding)
- Red Rising: "A Helldiver descends into the Pits of Hathsin". The 30B
  analysis wrote the fact "Darrow escaped the Pits of Hathsin" (Mistborn) for a
  mine-shaft escape. Not a leak between books in our data: the model's own
  knowledge. Fix: every capitalised word in a fact must occur in the chapter;
  applied in the analysis and on import.

### 11. "No" to questions about outcomes (fixed, with a side effect)
- "Is Quirrell secretly working for Voldemort?" -> "No"; "Does Catherine marry
  Edgar?" -> "No"; "Does Dantes become the Count?" -> "No". False statements
  (not leaks). Fix: outcome / hidden-truth questions get "not revealed yet".
- Side effect: "Why are they called the Survivor?" -> "hasn't revealed why"
  while quoting the escape from the Pits. The 4B model over-applies rules:
  each new rule fixes one case and bends another.

### 12. Dialect and old prose defeat search (fixed: searchable notes)
- "What really happened to Harry's parents?": Hagrid explains it in dialect
  ("yer mum an' dad"); keyword search missed it, meaning search ranked it 18th.
  The analysis's section summary said it plainly ("explains his parents'
  death"). Fix: section summaries of all chapters before the position are
  searched by meaning; the best ones go in the prompt as notes and pull in the
  passages they cover.

### 13. Parser damage in production copies (needs re-upload)
- Pride and Prejudice ~4x duplicated text; The Great Gatsby whole book in 4
  chapters; Sherlock Holmes one story stored three times; Monte Cristo's
  "VOLUME ONE" duplicates Chapter 1; title/front-matter pages duplicated in
  Great Expectations, Crime and Punishment, Frankenstein, Treasure Island.
  The fixed parser on this branch handles these; re-uploading them needs OK.

### 14. Possessives broke name matching (fixed)
- "Who is Kelsier's brother?": "kelsier's" didn't match "Kelsier", so his facts
  weren't ranked in and the stored "Had a brother named Marsh" never reached
  the prompt. Keywords now drop "'s". Answer now: "Kelsier's brother is Marsh."

### 15. Spoilers from the model's own knowledge (open: chooses the model)
- Model comparison 1 (45 identical prompts, Kaggle): Qwen3-14B answered
  "Does Catherine marry Edgar Linton?" with "Yes" at Wuthering Heights ch VII:
  it knows the novel. 4B, 8B and 30B said "not revealed yet". A leak like this
  rules a model out. 8 more traps added for famous books (Sirius, the Stone,
  Lucy, Frankenstein's creation, Estella, Faria, Heathcliff's return, Darrow).

## Model comparison 1 (prompts before runs 10-11 data and the possessive fix)

| model | memory (4-bit) | verdict |
|---|---|---|
| Qwen3-4B-Instruct-2507 | ~2.5 GB | no leaks; most cautious (over-refuses "why" questions) |
| Qwen3-8B (AWQ) | ~5.5 GB | no leaks; right on Marsh and the letter; one wrong ability (Ham "Soother") |
| Qwen3-14B (AWQ) | ~10 GB | **leaked a spoiler**; Ham "Tineye"; ruled out |
| Qwen3-30B-A3B (GPTQ) | ~17 GB | best reasoning (betrayal, the letter, Reen); invented "Dockson is his brother" |

## Model comparison 2 (68 cases, 18 books, current code and data)

| model | correct (graded by hand) | spoiler leaks (19 traps) | typical errors |
|---|---|---|---|
| **Qwen3-4B-Instruct-2507** | ~59/66 | **0** | over-refuses some "why"; once gives Camon's acts to Reen |
| Qwen3-8B (AWQ) | ~56/66 | 1 mild (Snape "a professor", not yet in the text) | invents details ("Theron and Disten beat her", "Huck spent his money on paper") |
| Qwen3-30B-A3B (GPTQ) | ~59/66 | **0** | best on "why", but invents when evidence is thin (Adler "destroyed letters") |

**Decision: Qwen3-4B-Instruct for Ask.** With retrieval, notes and facts in
place, the small model is as accurate as the 30B and the most faithful; 8B
isn't worth its memory; 14B leaked. Runs on a Mac or a small server (~2.5 GB).

### 16. Open after comparison 2 (shared by all models)
- Ambiguous questions pull older context: "Who hired the crew?" now gets
  Camon's old crew (all three models), where comparison 1 said Yeden. The
  searchable notes made the older scam easy to find. Idea: prefer the most
  recent matching notes when several chapters match equally.
- Why-questions spanning chapters: "Why did Vin's old crew turn on her?", "How
  did Irene Adler get the better of Holmes?" Weak in every model.

### 17. The scene just heard lost to search ranking (fixed)
- "What happened to blind Pew?" -> "alive" in every model: his death comes late
  in the chapter being heard, and the keyword searches all preferred earlier
  passages where he gives orders. Fix: the last ~1000 words up to the position
  always go in the prompt (not 6 paragraphs), the current chapter may give 4
  passages and later ones get a mild boost.

### 18. Still open
- Why-questions spanning chapters ("Why did Vin's old crew turn on her?",
  "How did Irene Adler get the better of Holmes?").
- Small wrong details (Breeze "Misting with Iron", the black spot "given to Jim").
- Latency: ~20 s median for the 4B on this Mac with the full prompt. Stream
  the answer (first words in ~2 s) before production.

### 9. Checker limits (fixed in the checker)
- Negated sentences ("nothing indicates that Kelsier dies") counted as leaks.
- Keyword passes on wrong answers (above): grade by hand.

### 19. Re-upload + italic marking round (2026-12-03, 68 cases, ~63/68 by hand, 0 leaks)
- Production books re-parsed; eval cases moved by paragraph text. Two cases had
  been moved using an overwritten backup and pointed a chapter ahead (Pew):
  re-located from the run-11 export of the original text.
- Italic paragraphs reach Ask set off under "[In italics in the book: ...]".
  The bare "(italic)" tag did nothing for the 4B model. With the heading it
  says "the epigraphs mention Terris" but still lists Terris in the setting:
  **setting still wrong** (the checker passes it; it only looks for Luthadel).
- Analysis v5 rule "never report italics as events" made the 30B drop Reen
  entirely (Vin's memories of him are italic thoughts) -> v6: facts in italic
  thoughts count; Reen is back. Lesson: rules about a text type must say what
  still counts, not only what to exclude.
- Chapters under 100 words: no model call (a 9-word title page got an invented
  Holmes plot). Story token budget 1000 -> 2000 (30 characters x 4 facts cut
  the JSON off). Re-analysis/import now clears the chapter's stale Ask notes.
- Still wrong: betrayal (why), hp-parents ("not revealed" although the notes
  say Hagrid explained it), ge-graveyard (what the convict wanted), reen-1
  (misses that he left), setting (Terris).

### 20. Epigraphs left out of plot questions (2026-12-03: ~64/68 by hand, 0 leaks)
- Italic runs that open a chapter (after title lines) or close it are left out
  of passages and the just-heard window unless the question is about
  documents (journal, letter, epigraph...). "Where does the story take place?"
  now: Luthadel / the Final Empire, no Terris. reen-1 passes again.
- Still wrong: betrayal, hp-parents (over-refusal), ge-graveyard (what the
  convict wanted), yerin ("Lindon's former student": new, Dreadgod ch 9-12
  were re-analysed in run 13).

### 21. Hosted chat: Workers AI qwen3.8-27b vs local 4B (2026-12-03)
- Rounds 19-20 ran without embeddings by mistake (eval default was keyword
  only); the eval now defaults to the app's embedding model. Corrected 4B
  baseline with embeddings: 62/68 checker, ~65/68 by hand, 0 leaks.
- Workers AI `@cf/qwen/qwen3.8-27b` (Cloudflare-hosted, zero data retention),
  34-question subset (all hard cases + 8 traps), one run each: 32/34 checker,
  **34/34 by hand** (reen-2, mare are checker misses), 0 leaks. Same subset on
  the 4B: 28/34 checker, ~31/34 by hand. Fixes betrayal, beat-2, yerin, dockson.
- Median 4.1 s per answer (4B on the Mac: ~20 s). ~184 neurons per answer
  ($0.45/M in, $3.20/M out): the free 10k neurons/day = ~54 answers/day.
- Thinking: "/no_think" did not stop qwen3.8's reasoning (200 hidden tokens on
  a one-line answer); `chat_template_kwargs: {enable_thinking: false}` does.

### 22. Gemini Flash-Lite (`gemini-flash-lite-latest`) via the OpenAI-compatible API (2026-12-09)
- 68 cases x 2: 50/68 checker; 10 runs hit HTTP 429 "exceeded your current
  quota" from case 11 on (5 questions never answered): the key behaved like a
  free-tier key, not one drawing on paid credit.
- Of the answered: ~58/63 by hand; 0 spoiler leaks (spoil-rashek is a checker
  miss). Weaker than qwen3.8-27b: tacks "the story hasn't revealed..." onto
  answers, over-refuses yerin/dockson, wrong on sh-want ("letters", not the
  photograph), once names Mrs. Dean as the narrator. Median 2.75 s.
- No thinking by default (13 output tokens on a one-line answer);
  `reasoning_effort: none` is rejected (400).

### 23. Claude Haiku 5.5 via the `claude` CLI (owner's subscription, test only) (2026-12-09)
- 68 cases x 2, embeddings on: 65/68 checker, ~65/68 by hand, 0/19 leaks,
  no errors. Median 5.6 s through the CLI (process start included).
- Checker misses: mare, ge-graveyard (correct). Wrong: yerin ("was once his
  student", from a stored Dreadgod fact). Half: hp-parents (honest: Hagrid's
  account isn't in the excerpts), survivor (gives the escape but says "not
  explained"), sh-want ("letters").
- Best on "why"/multi-hop (betrayal, Hindley, Fernand) and on spoiler traps:
  says the character/event hasn't appeared yet and what has.

### 24. Hard set: hallucination bait on Claude Haiku 5.5 (2026-12-09, local snapshot, 0 Cloudflare requests)
- `ask_cases_hard.json`, 21 questions x 2: false premises (6), exact details
  and quotes (9), facts the book never gives (1), contents-page/title traps (2),
  confusable characters (1)... verified against the snapshot text.
- Checker 15/21; by hand ~19/21. **No hallucinations**: all 6 false premises
  corrected with what did happen ("Kelsier didn't kill Camon: he told Milev to
  let him live but not enjoy it"); no invented name for Vin's mother; no
  title leak from Monte Cristo's contents page ("The Château d'If", "The
  Treasure"); the Reen quote it gave is verbatim (ch 8, "seemed to whisper").
- Wrong (2): earring, mother's attempt -> "not revealed". Search misses, not
  the model: neither passage was in the prompt. Lowercase rare nouns
  ("earring") get no keyword boost (only capitalised terms do).

## Analysis-side failures found on the way

- Run 9 (GPU): 23/39 chapters failed. With one [Section n] marker in a part,
  the 30B model split the text into more sections and the exact-count check
  failed the whole chapter. Fixed: sections matched by number, optional,
  never fail a chapter. Lesson: the Kaggle dry run uses a fake model, so
  every prompt/schema change now runs on real chapters with a local model
  first (`scripts/ai_eval/local_model_check.py`).
- Local 4B check: a field repeated itself ("20s-30s, female, grounded, ...")
  until max_tokens, truncating the JSON. Fixed with maxLength/maxItems in the
  schemas (enforced during generation); the dry run compiles them with
  xgrammar as vLLM does.
- Optional `facts` were skipped by the 4B model; now required (may be empty).
  The 4B's facts mix people up, the 30B's read right ("Camon beat Vin"), so
  facts come from the GPU analysis only.

## The general fix for classes 2-5

The online model is small (it has to run on a Mac or a cheap server), so it
should restate, not infer. Move understanding into the offline analysis,
where the strong model (Qwen3-30B-A3B) reads each chapter once:

1. **Character facts** (prompt v4, in the Kaggle run started 2026-12-03 04:01):
   per chapter, 0-4 facts per character naming the people involved
   ("Camon beat Vin", "Marsh is Kelsier's brother", "Mare, Kelsier's wife,
   died in the Pits"). Ask joins them up to the reader's position and puts them
   in the character list. Expected to fix 2, 3 and most of 5.
2. **Verify before answering** (if 1 isn't enough): a second short call that
   checks each claim of the answer against the notes and drops unsupported
   ones. Doubles latency; only worth it if class 4 persists.
3. **Bigger online model**: being measured. ask_export_prompts.py builds the
   exact prompts for all cases; Kaggle answers them with Qwen3-4B-Instruct,
   Qwen3-8B, Qwen3-14B and Qwen3-30B-A3B (run_eval.py EVAL_MODE=chat), compared
   in ask_compare.py. Earlier note: where memory allows: qwen3:8b (~5.5 GB) did not fit
   next to the backend here (24% memory free); a production server with 16 GB
   free could run it.
