# Shrimad Valmiki Ramayana (Hindi): first 10 chapters, 23 December 2026

Library book `shrimad-valmiki-ramayana-hindi`: 653 chapters, 572k words, ‘ ’ around speech, private. Notes in Hindi (user's choice).

Trial on chapters 83-92 (Ayodhyakanda 1-10, 11,027 words), Haiku twice, Sonnet 5.6 edit, Haiku check, all read by hand:

- **Speakers**: 178 of 178 quoted paragraphs right. 4 lines where speech starts mid-paragraph or the opening mark is
  missing had no speaker; filled by hand. `sonnet_edit.py` now asks about such a line when the second reader named it.
- **Summaries**: no errors found in the 10. The checker changed one (91), a sound addition.
- **Cost**: $0.19 ($0.034 first read, $0.019 second, $0.094 Sonnet, $0.041 check), $1.70 per 100k words, about twice
  an English novel (4-5 tokens a word). Whole book: about $9.70 list.
- A crowd gets different labels within one scene ("ब्राह्मण और प्रधान जन", "सामन्त नरेश").

Code: Hindi names are matched with endings and honorifics taken off (`insights.py`), `--language Hindi` for
`sonnet_edit.py` and `check_summaries.py`, epithets joined through `people/ramayana.txt`. Reviewed records:
`downloads/ai_eval/haiku-cli/ramayana.reviewed.jsonl`; run with `downloads/ai_eval/haiku-cli/tools/chain_ram.sh`.
Not imported. Recap and Ask have not been tried on Hindi.

## Chapters 93-122 (Ayodhyakanda 11-40), 23 December

32,515 words, 690 quoted paragraphs, all read by hand (each change of speaker against the line before it):

- **Speakers**: 3 labels put right. Two were quoted people inside Siddhartha's story (the teller keeps his voice); one
  was narration printed with a stray opening mark. 5 paragraphs inside a speech had lost their opening mark in print and
  so had no speaker: `carry_on()` in `sonnet_edit.py` now fills those.
- **Summaries**: the checker changed 10 of 30; 1 change had to be corrected (114). Much better than on the English books.
- **Cost**: $0.61, of which about $0.04 was checking chapters 83-92 a second time by mistake (script fixed). The
  5-hour window went from 17% to 27%, the week from 77% to 78%.
- Reviewed so far: 83-122 (40 of 653). Next: Ayodhyakanda 41-119 = chapters 123-201.

## Chapters 123-201 (Ayodhyakanda 41-119), 23 December

66,168 words, 1,322 quoted paragraphs. All summaries read, and every change of speaker that the line before it does not
plainly confirm:

- **Speakers**: 54 labels gave a voice to somebody quoted inside a long story (Dasharatha telling of the hermit's son,
  Guha of Lakshmana). `one_teller()` in `sonnet_edit.py` now keeps the teller's voice while his speech is still open
  (more ‘ than ’). By hand: 2 lines of Shatrughna's lament in 159 were given to Bharata, 1 narration line unlabelled (127).
- **Summaries**: 1 error of the same kind (159, who wants to enter the fire). The checker changed 23 of 79; 2 changes
  taken back (148, 163: a death already told in the chapter before).
- **Cost**: $1.36; 5-hour window 29% to 44%, week 78% to 80%.
- Reviewed so far: 83-201, all of Ayodhyakanda (119 of 653). The rest runs by itself, one kanda after another.

## Chapters 202-277 (Aranyakanda), 23 December

59,835 words, 1,135 quoted paragraphs, checked the same way. First run with the first read split into 4 parts at once:
14 minutes, and the four parts call the characters by the same names.

- **Speakers**: 16 paragraphs in 6 chapters (211, 215, 239, 261, 263, 273) had the voice of a person quoted in a story,
  where the story's quotation closes before the teller goes on; put right by hand. (Reading a closing ’ with no
  narration after it as "same speaker" was tried and spread the wrong name instead.) 3 lines of the fourteen rakshasas
  had no speaker (221); 1 narration line unlabelled (246).
- **Summaries**: no errors in the ones left alone. The checker changed 22 of 76; 2 taken back, both said that Jatayu was
  already dead (253, 269; he dies in 270).
- **Cost**: $1.14; 5-hour window 44% to 52%, week 80% to 81%.
- Reviewed so far: 83-277 (195 of 653).

## Chapters 278-412 (Kishkindhakanda, Sundarakanda), 23 December

132k words, 2,848 spoken paragraphs, every one labelled. All summaries read.

- Teller put right by hand in 3 chapters: Jambavan (343), Hanuman telling Rama (411), Hanuman's long account of his
  journey (402, 33 paragraphs had gone to whoever he was quoting).
- Checker changed 41 summaries, 3 taken back: 294 and 297 had Vali dead before he dies in 299; 316 began with an old event.

## Chapters 413-476 (Yuddhakanda, first half), 23 December

All summaries read, none taken back. 2 paragraphs put right by hand (446, Sarma retelling the ministers' advice). One line of
narration with a stray opening mark (433, paragraph 19) rightly has no speaker.

## Chapters 477-540 (Yuddhakanda, second half), 23 December

All summaries read, none taken back. 1 paragraph of narration had a speaker (479, paragraph 123): removed.

## Uttarakanda, first half: 541-597

1041 spoken paragraphs. Agastya tells most of it, so the slips were in his retelling: 13 stretches relabelled (550, 553, 570,
572, 575, 591, 596, 597), among them the gods' plea and Kumbhakarna's regret in 550, both given to Brahma. The checker
gave Rama's account of the Lanka deeds to Agastya in 575; its change was undone. All 57 summaries read.

## Uttarakanda, second half: 598-653

737 spoken paragraphs, all quoted lines labelled. Fixed: Lakshmana's telling of the Vritra story had drifted to the gods and to
Brahmahatya (627, 628); the dog of 600-601 had two names. All 56 summaries read, none changed.

## Mahatmya and Balakanda (1-82): the book is complete

82 chapters, none missing, no summary changed by hand (checker: 69 ok, 13 fixed). 1,183 spoken paragraphs.
Speaker fixes by hand: chapters 1-5 write speech as "X ने कहा—" without quotation marks, so the models left nearly all of it
as narration; labelled from the text (सूतजी, नारद, सनत्कुमार, ऋषिगण and the people in their tales). Labels that drifted from the
teller to a character put back in 14, 15, 16, 41, 43, 45, 57, 60, 67.
72/12 (one line spoken by two people together) stays unlabelled.

All 653 chapters are in `downloads/ai_eval/haiku-cli/ramayana.reviewed.jsonl`: every one has a summary and sections,
11,510 spoken paragraphs, 572,000 words. NOT imported; recap and Ask not tried on Hindi.

Coverage check of the 20 Gutenberg books against `local/dev.sqlite`: every story chapter has an analysis. What is left out is
title pages, contents, prefaces, footnotes and licence text. The "Contents" pages of Dracula (2) and Monte Cristo (2) still carry
an old Qwen row marked as story; set is_story 0 when the openings are imported.

## Gutenberg books run beside it, 23 December (first read in 3 parts at once, character lists in `people/`)

Checked: every summary, every "said X" tag against the label, every place where one speaker follows himself.

- **Jane Eyre 11-41** (159k words, 2,666 spoken paragraphs): no wrong speaker found. Checker changed 12 summaries, 1 taken
  back (30). $1.24.
- **Crime and Punishment 9-43** (175k words, 2,731 spoken): no wrong speaker found, 1 missing filled. Checker changed 10,
  1 taken back (13, order of events).
- **Great Expectations 9-61** (165k words, 2,354 spoken): no wrong speaker found. Checker changed 14, 2 taken back (40, 42);
  1 clumsy sentence put right (23).
- **Dawnshard 3-23** (56k words, 1,088 spoken; not Gutenberg, ran the same way): the Sleepless talking mind to mind without
  quotation marks (section 9, 24 paragraphs) labelled by hand; the set-up only looks at quoted lines. The written spanreed
  talk with Vstim (section 12) is left to the narrator. Checker changed 10; its claim that the sailors were killed on deck (18) taken out.
- **Moby Dick 15-141** (191k words, 1076 spoken): no wrong speaker found. Five chapters printed like a play (37-40, 108 in the
  book's numbering) had no speakers, since the set-up only looks at quoted lines: labelled by hand. Its three-line chapter 122
  got no summary: written by hand. Checker changed 17, none taken back; 2 sentences put right.
- **The Count of Monte Cristo 12-119** (430k words, 10,938 spoken): needed the most work, because one man has many names.
  Dantès in prison was called the Count (16, 17), the Count was called Dantès at the end (106-119), and the "abbé" who visits
  Caderousse was called Faria, who is dead by then (28, 29: 113 lines). Now: Edmond Dantès up to 27, The Count from 28 on,
  whatever disguise he wears. "The doctor" joined to d'Avrigny. 10 swapped lines put right; 2 summaries (47, 72) corrected.
  For a book like this, check names by chapter range first.
- The last "chapter" of each book is the Gutenberg licence: leave it out of a run.

## Live (2026-12-23)

Jane Eyre, Great Expectations, Crime and Punishment, Moby Dick, Monte Cristo and Dawnshard imported into
`local/ai.sqlite` and merged on the server: 1,307 -> 1,682 chapters, 37 -> 38 books, nothing lost. Every chapter's text
matched production. Server backup: `/data/ai/before-six-20261223.sqlite`; local: `local/ai.sqlite.before-six-books-20261223`.
Moby Dick 127 (50 words) shows no summary: the importer blanks chapters under 100 words. The Ramayana is not imported.

## Openings redone (2026-12-23)

The first story chapters of six Gutenberg books still had Qwen notes. Redone with the hybrid chain and checked:
Monte Cristo 3-11, Jane Eyre 4-10, Great Expectations 2-8, Crime and Punishment 2-8, Moby Dick 5-14, Dracula 3-7, in
`downloads/ai_eval/haiku-cli/BOOK.opening.reviewed.jsonl`. Title pages, contents and short notes keep the old rows.
Two checker changes corrected (Great Expectations 5, Crime and Punishment 4). LIVE since 2026-12-23: 45 rows changed, no other
row changed. Server backup `/data/ai/before-openings-20261223.sqlite`, local `local/ai.sqlite.before-ramayana-20261223`.
`book_any.sh` retries forever-ish (6 times) when a chunk holds front matter with no summary: start at the first story chapter.

## Ask and recap in Hindi (2026-12-23)

The Ramayana is imported into `local/ai.sqlite` (653 chapters) and live since 2026-12-23 (see the end). Recap and the character list work in Hindi as they are.
Ask did not: the keyword search ignored Hindi words, SQLite split them at vowel signs, and every Hindi question had the same
saved-answer key, so a second question would get the first one's answer. Fixed in `ask.py` (tests: `tests/test_ai_ask_hindi.py`).
The production server needs `ask.py` and `insights.py` from this branch before the Ramayana goes live. Any Ramayana rows in `chunk_fts` / `chunk_done` made
by the old code must be cleared then (none on 2026-12-23).

Checked with 13 questions at chapters 200, 412 and 653, using the real prompts. Haiku 5.5 answered in place of Gemini, which was not
called. One wrong: "how did Hanuman burn Lanka" said it had not been told. Questions typed in English find no Hindi passages.
Search covers only the last 80 chapters (same as other books).

## Live (2026-12-23)

Server code: `release/hindi-ask` (a22a952), on top of the speaker-names release. A slow Hindi name lookup was found on the server
first (merging all books took 235 s instead of 4) and fixed: 2.8 s. The Ramayana was then merged: 1,682 -> 2,335 chapters,
38 -> 39 books, only the Ramayana changed, nothing lost, 11,291 of 11,510 spoken lines show a name. Hindi search and the
glossary answer were tried on the server with a copy of its database; Gemini was not called. Backups:
`/data/ai/before-ramayana-20261223.sqlite`, image `release-api:before-hindi`.

## Lord of the Mysteries 1-10: test of the analyze-novel skill

5.5 minutes, about $0.21 list. Summaries right; 16 speaker fixes: 10 narration lines with a quoted term (now dropped by
`review.py merge`), two fortune-tellers under one label, two inspectors swapped, one line without a speaker. Not imported.
