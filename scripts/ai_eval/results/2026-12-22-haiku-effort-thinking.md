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
