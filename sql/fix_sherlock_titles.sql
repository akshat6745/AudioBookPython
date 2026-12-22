-- The book file splits its first story into three chapters titled only "I.", "II."
-- and "III.", which read like the stories II and III that follow. Safe to re-run.
UPDATE chapters SET title = 'I. A SCANDAL IN BOHEMIA, PART 1'
 WHERE novel_id = 'the-adventures-of-sherlock-holmes' AND chapter_number = 3 AND title = 'I.';
UPDATE chapters SET title = 'I. A SCANDAL IN BOHEMIA, PART 2'
 WHERE novel_id = 'the-adventures-of-sherlock-holmes' AND chapter_number = 4 AND title = 'II.';
UPDATE chapters SET title = 'I. A SCANDAL IN BOHEMIA, PART 3'
 WHERE novel_id = 'the-adventures-of-sherlock-holmes' AND chapter_number = 5 AND title = 'III.';
