# Haiku 5.5: effort x thinking (2026-12-22)

Lean runner (`haiku_cli_eval.py --lean`), `claude -p`, model `claude-haiku-5-5`. Blocks of Alice, The Time Machine, The Great
Gatsby, The War of the Worlds and Dorian Gray were rotated through the settings; Dorian Gray ch 3-4 ran at all five.
Different blocks had different chapters, so only the ch 3-4 row is like for like.

| Setting | Story chapters | List cost /10k words | Hidden thinking tokens /10k words | Summaries needing correction | Wrong speakers, Dorian 3-4 (189 lines) |
|---|---|---|---|---|---|
| low, "off" | 16 | $0.016 | 12k | 4 | 1 |
| low, on | 17 | $0.013 | 7k | 6 | 2 |
| medium, "off" | 17 | $0.024 | 22k | 3 | 3 |
| medium, on | 19 | $0.024 | 23k | 2 | 0 |
| high, on (blocks finished by 03:20) | 15 | $0.031 | 35k | 2 | 0 |

- "Thinking off" does not switch thinking off through the CLI: those runs thought as much as "on". Effort is the real control.
- Needing correction = cut off by the 80-word cap (9), or wrong or missing the main event, checked against each chapter's ending and the
  text where in doubt. Not every sentence of every summary was checked.
- low/on skipped every line of three chapters told inside quotes (Time Machine 14-16).
- Most blank speakers were our clean-up, not Haiku: title-only characters ("the King") and narrators a chapter never names.
  Fixed in `insights.py` (`grounded`, `told_by`); saved replies were re-finished without new calls.
- Known gap: `name_in_text` can leave a cut-off label ("The Time" for The Time Traveller); corrected by hand here.

## Improvements built and tested the same day
Use: `haiku_cli_eval.py --lean --think --no-effort-low` (medium effort), then `check_summaries.py RESULTS CHAPTERS OUT`.
- Haiku lists the events before the summary; over-long summaries are rewritten, not cut; skipped spoken lines are asked for once more;
  the text's own "said Alice" tag wins over the model (181 of 181 tags in Sherlock agree with Helium).
- Sonnet 5.6 (low effort) checks every summary against the chapter and rewrites the bad ones; a rewrite that fails too is flagged.

| Checker test | Result |
|---|---|
| 8 known bad summaries that were not simply cut off | 6 caught (the 2 passed only said "the narrator" for a named character) |
| 10 I had judged good | 3 failed, all real mistakes on re-reading |
| 15 I had corrected by hand | 14 passed, 1 fixed (missing ending) |
| New prompt, 19 of the hardest chapters again | 0 cut off, 9 passed, 10 fixed |
| New prompt, Treasure Island 3-12 (new book) | 9 passed, 1 fixed, 0 flagged |
| Five whole novels (86 chapters, 246k words) | 65 passed, 21 fixed, 0 flagged; $3.14 list, about $1.30 per 100k words |

A pass means Sonnet found nothing, not that nothing is wrong. "Fixed" rewrites were re-checked by the same model.

Speakers: a character met earlier with three or more lines in a chapter is now kept even when the chapter only says "the captain" or
"my mother". Replaying saved replies of six books changed 55 labels, in two of them (Time Machine, Treasure Island); four were unchanged.

## Haiku only: checker, prompt rules, names (later the same day)
Supersedes "Use" above. Now: `haiku_cli_eval.py --lean --think` at low effort (rules are on by default), then
`check_summaries.py RESULTS CHAPTERS OUT`, which uses Haiku at medium effort. No Sonnet.

Checker: one call tests each statement of the summary against an exact quote; a second judges the objections and rewrites only the faulty
sentences; the rewrite is checked again. On 20 known errors it caught 17 (19 after one wording fix, only the 3 misses rerun), at
$0.15-0.28 per 100k words against about $1.30 for Sonnet. It still "fixes" some correct sentences, and 2 of its 19 Huckleberry Finn
repairs were wrong, so repairs need a read.

| Book (chapters checked) | Version | Needed repair | Blank speaker lines | List cost /100k words, checks included |
|---|---|---|---|---|
| Eighty Days 15-38 (24) | no rules, medium | 10 | 0/542 | $0.66 |
| | rules, medium | 5 | 5/542 | $0.64 |
| | rules + last 3 summaries, medium | 10 | 0/542 | $0.62 |
| | rules + last 3 summaries, low | 7 | 0/542 | $0.47 |
| Twenty Thousand Leagues 1-25 (22) | no rules, medium | 8 | 4/567 | $0.54 |
| | rules, medium | 11 | 1/567 | $0.62 |
| | rules, low | 10 | 0/567 | $0.52 |
| Twenty Thousand Leagues 26-50 (24) | rules, low | 4 | 14/699 | $0.38 |
| Huckleberry Finn 1-48 (43) | no rules, low | 20 | 32/1324 | $0.51 |
| | rules, low | 19 | 52/1324 | $0.49 |

- The rules do not reliably reduce repairs (the first book suggested they halve them; the next two did not). They do help speakers: on
  the 107 Huckleberry Finn lines the text itself tags ("says the king", "I says"), 103 right and 1 wrong with rules, 99 right and 8 wrong
  without. The version without rules gave Huck's side of two long talks (ch 31-32) to the king.
- Earlier summaries as context did not help and were dropped. Low effort was no worse than medium in these small samples.
- Names, fixed in code: someone first met under a description takes the real name once the chapter uses it at least as often (Captain
  Nemo; Huckleberry Finn's duke stays "the duke"); a man and a woman both called "the stranger" no longer merge (Victor and Safie);
  "the narrator" as a speaker becomes the known narrator. The blank counts above are from before these fixes, which cover most of them.

## Sonnet 4.6 and 5.6 against Haiku (Huckleberry Finn 23-34, 33.6k words)
Speakers scored on the 410 lines that open with speech against a hand-corrected key, other names for the same person counted as right.

| Run | Wrong | Blank | Summaries needing repair (of 12, Haiku checker) | List cost | /100k words |
|---|---|---|---|---|---|
| Haiku 5.5, low | 42 (27 of them one name cut to "Huckleberry") | 43 | 8 | $0.11 | $0.32 |
| Sonnet 4.6, low, untrimmed | 31 (27 the same) | 64 | not checked | $1.61 | $4.79 |
| Sonnet 4.6, trimmed | 4 | 62 (mostly our clean-up) | 4 | $0.73 | $2.16 |
| Sonnet 5.6, trimmed | 5 | 12 | 4 | $0.57 | $1.71 |
| Sonnet 5.6, trimmed, one call | 7 | 9 | not checked | $0.51 | $1.52 |

- Trimmed = thinking off (5.6 still thinks a little), JSON on one line, 5-minute cache (`FORCE_PROMPT_CACHING_5M=1`).
- One call = `Lean.one_turn`: speakers come in the same reply as the story analysis.
- Fixed after these runs or between them: a wrong bracket no longer costs a retry; "the king" and an unnamed narrator are kept as speakers.
- Open: a character with several false names (the king: Capet, the baldhead, Royalty) can still change name between chapters.
- One run per setting, one book; the user chose 5.6 for further tuning.

### Whole novel: Wuthering Heights (36 chapters, 117.8k words, 1,299 lines opening with speech)

| | Haiku 5.5 low | Sonnet 5.6 trimmed, one call |
|---|---|---|
| Summaries repaired or flagged by the Haiku checker (of 35) | 18 | 7 |
| Lines with no speaker | 3 | 0 |
| List cost, before check | not split out | $1.68 ($1.43/100k words) |
| List cost, with check | $0.49/100k words | $1.85 ($1.57/100k words) |

- 5-hour window: 91% to 96% while the novel and part of the check ran, chat included.
- Sonnet took 17 calls, no retry. 2 of its 7 repairs were reworded by hand.
- Its one systematic speaker fault: the younger Catherine was labelled as her dead mother in 24 lines and split over three names (Cathy, Mrs. Heathcliff, Catherine Earnshaw). Fixed by hand; two people sharing a name is the open pipeline problem.
- Imported into `local/ai.sqlite` with those fixes.

## Haiku reads twice, Sonnet 5.6 edits (`sonnet_edit.py`)
Where full Sonnet's $1.68 for Wuthering Heights went: input $0.68, thinking $0.30, written output $0.70. Input alone keeps it above Haiku's price, so Sonnet must not read the whole book.

Now: one Haiku lean run (cast, sections, delivery, speakers, events), a second cheap Haiku read (events and speakers only), then Sonnet sees the event paragraphs and the lines where the reads differ or are blank. It writes the summary, settles those lines and joins names that are one person.

Two Haiku runs (Huck 23-34): of 407 lines, a difference or a blank caught 12 of 15 wrong lines and all blanks, while flagging about a fifth of the lines.

| | Full Sonnet 5.6 | Haiku x2 + Sonnet edit |
|---|---|---|
| Huck 23-34: summaries repaired (of 12) | 4 | 2 |
| Huck: not matching the key, other names for the same person set aside (410 lines) | 7 wrong, 9 blank | about 12 wrong, 1 blank |
| Wuthering Heights: summaries repaired (of 35) | 7 | 11 |
| Wuthering Heights: not matching the key (1,299 lines) | 24 lines given to the dead mother, plus a few | 16, about 5 real |
| Cost per 100k words, before check | $1.43 / $1.52 | $0.64 (WH) / $0.66 (Huck) |
| With check | $1.57 | about $0.80 |

- Costs count both Haiku reads. The WH run reused the older, dearer two-call Haiku run ($0.30/100k words); a one-call run costs $0.22.
- The WH key is full Sonnet's output with hand fixes, so it leans to full Sonnet. The Huck key leans to Haiku.
- Without the second read's events, repairs on Huck were 6 of 12; with them 2 of 12. One run each.
- `DISABLE_PROMPT_CACHING=1` works for one-shot calls: no 1.25x cache-write price.
- Sonnet 5.6 thinking cannot be switched off (docs: always on); about half of its output here.
- Not tried: Batch API (half price, but billed through an API key, not the subscription).

### First five chapters of A Tale of Two Cities (3-7, 13.2k words)
- Speakers: all 160 lines opening with speech checked by hand, none wrong or blank; the two Haiku reads agreed on every one.
- Summaries, first try: 5 of 5 "repaired", but only two had a real slip; the rest was hair-splitting and one repair made the summary worse. The checker's editor now also drops objections to a fair paraphrase; all 5 new summaries passed and were read by hand.
- Section summaries were cut at 40 words with "…" (5-60% of them in earlier imports too). Now kept to 60 words and cut only at a sentence end.
- "Lucie" appeared in a section six chapters before the book names her. Names not yet in the book are now found by code and that section is rewritten by Sonnet in the same call.
- Planted mistakes: the loosened checker still fixed 4 of 4 false statements, but let a dropped ending pass (1 of 1 missed).

### Next ten chapters (8-17, 31.9k words), then 3-17 edited again
- Speakers: 492 lines opening with speech read by hand against the text (long lines clipped): 1 wrong (a mender of roads the Marquis calls "Dolt" became a person called Dolt), 6 right but badly named ("the man Jerry"). Both fixed by the edit step now. The reads disagreed on 16 lines; Sonnet settled them rightly.
- Section notes came unchecked from the first Haiku read: one gave a wrong event, one chapter had none. Sonnet now writes them all in the same call, from paragraph ranges set by code.
- Names: Sonnet sees who spoke earlier, with the words that first described them. It joined "the wild-looking woman" (Dover) to Miss Pross (Soho). Words the book first uses later are found by code and held back in summaries and sections. A joined name still shows on earlier speaker lines.
- A wrong bracket made one call run twice; brackets are now mended.
- Summaries: 12 of 15 passed the check, 3 repaired, all read by hand.
- Cost per 100k words: first read $0.18, second read $0.08, edit $0.33, check $0.16: about $0.74 in all (first noted as $0.67, without the second read).

### Chapters 18-27 (27.8k words)
- Speakers: all 468 lines opening with speech read by hand (long lines clipped), none wrong or blank. 1 narrative paragraph with a quote inside was wrong (22/12: the crowd's shouts given to young Jerry), fixed by hand.
- Names: Sonnet swapped settled names for ones the book hardly uses (Ernest Defarge, Jeremiah Cruncher, Jacques Five). `keep_settled` now keeps the earlier name unless the new one brings a name used 5 times or more and not shared with others in the cast. Applied to these chapters by script; the edit call was not repeated.
- Summaries: 8 of 10 passed, 2 repaired (one false statement each), all read by hand. A chapter with a single section now gets the repaired summary as its section note too (chapter 16 had kept the old one).
- Cost per 100k words: $0.15 + $0.08 + $0.33 + $0.13 = $0.70.
- The book copy holds 16 stray page marks as paragraphs ("0403m"), left from pictures.

### Chapters 28-37 (27.5k words), and what is left to optimise
- Chapter 33 went badly wrong at first: the first read gave Defarge every line of a functionary, a farrier, a postmaster, an officer, a gaoler and a prisoner. The second read had them right, but `pair_names` took "the gaoler" and "the postmaster" for other names of Defarge and hid the difference. People the second read keeps apart are no longer paired. Edited again: all lines of the chapter right.
- The other nine chapters: every line opening with speech read by hand (long lines clipped), none wrong or blank.
- The second read now also labels quotes inside narration; only a disagreement goes to Sonnet. Live on chapter 33 only.
- Summaries: 7 of 10 passed at first, 3 repaired. One repair (chapter 37) was itself wrong, the first text was put back by hand; chapter 33 has a new summary since its rerun, repaired once.
- Cost per 100k words: $0.19 + $0.07 + $0.40 + $0.17 = $0.82, more than before because the edit needed two calls; chapter 33's rerun not counted.
- Tried, on chapters 18-27: (a) thinking off for Haiku, five settings and a prompt line: it goes on thinking, no saving; (b) "write the JSON straight away" for Sonnet: 7% off the edit, repairs unchanged at 2 of 10, kept; (c) excerpts cut from 70 to 42 words: 17% off the edit, but 4 of 10 summaries needed repair and the check cost more, dropped. One run each for (c) and the check of (b).

## A Tale of Two Cities, chapters 38-48, and the character list on Pride and Prejudice

- **Tale 38-48** (599 spoken lines, all read by hand): 13 lines of Defarge and two of The Vengeance had
  been given to Madame Defarge. The first read calls her "Citizeness Defarge", and `pair_names` joined the
  second read's "Defarge" to that, which hid the disagreement. Names with a man's and a woman's title are
  no longer paired, nor are two names the first read lists as two people. Two repairs by the checker
  reworded by hand. All 48 chapters are in `local/ai.sqlite`.
- **Character list** (`--people`, Pride and Prejudice 8-17, 264 lines, one run each way):

  | | with list | without |
  |---|---|---|
  | lines Sonnet was asked about | 13 | 31 |
  | Sonnet step | $0.071 | $0.095 |
  | whole chain | $0.151 | $0.202 |
  | wrong or blank lines | 3 | 2 |

  Names were steady with the list ("Mr. Bingley", not "Charles Bingley"). Part of the cost gap is chance:
  the first Haiku reads differ between the runs. In the list run the wrong lines were ones both Haiku
  reads agreed on (9/42, 10/29, 14/18), so nobody asked.
- **Asking about more agreed lines**: every untagged line in a scene of three or more people is 98 of 264
  lines, too many. Only lines given to the same person twice running, with nothing saying so: 6 lines in
  both books, all 6 needed changing or were a letter. That rule is in (`twice_running`).
- Captions ("The Apothecary came") now have no speaker, and a letter read aloud belongs to its writer.

## Pride and Prejudice 18-62 and Dracula 8-30 (character list on)

| | words | spoken lines | speaker labels corrected by hand | cost with check, per 100k words |
|---|---|---|---|---|
| Pride and Prejudice 18-62 | 96k | 896 | 2 swapped, 10 captions, 1 letter | $0.98 |
| Dracula 8-12 | 29k | 161 | 1 | $0.64 |
| Dracula 13-30 | 105k | 764 | 2 "Narrator", 4 naming a firm for its agent | $0.63 |

- **The checker is now the weak step.** In these 63 chapters (P&P 18-62, Dracula 13-30) it changed 15
  summaries and 7 of those had to be put right by hand: noon read as midnight (18), Dr. Vincent showing
  the coffin (17), "Piccadilly" removed though correct (25), a carrier the book itself names twice (22),
  and P&P 37, 39 and 61. It sees extracts, so it calls true things unsupported. Its "missing" findings were
  the useful ones. Next: test keeping only those, or sending its "wrong" findings back to Sonnet.
- **Imported into local/ai.sqlite**: Dracula 8-30 (rows 1-7 are the older run; names in 7 made to match) and
  all 61 story chapters of Pride and Prejudice. Twelve of those were cut short in the local copy only
  (2 December upload, old parser); the full text was put in on 23 December. Production already had it.
- **Live since 23 December**: nine books merged on the server with `scripts/ai_db/` (920 -> 1,249 chapters, 37
  books, every chapter's text matched). Server backup: `/data/ai/before-20261223.sqlite`. 25 of 70 books in the
  library have every story chapter analysed. The Way of Kings followed the same day (36 -> 94 chapters live, total
  1,307): its text had matched all along, but the exporter compared 58 chapters with another run whose folder had
  the same name. Fixed in `export_ai_db.py`. Backup before it: `/data/ai/before-wok-20261223.sqlite`.
