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
