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

### 6. Checker limits (fixed in the checker)
- Negated sentences ("nothing indicates that Kelsier dies") counted as leaks.
- Keyword passes on wrong answers (above): grade by hand.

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
3. **Bigger online model** where memory allows: qwen3:8b (~5.5 GB) did not fit
   next to the backend here (24% memory free); a production server with 16 GB
   free could run it.
