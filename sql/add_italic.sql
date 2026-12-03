-- Wholly italic paragraphs of each chapter (epigraphs, letters, journal
-- excerpts, long thoughts), as a JSON list of paragraph indexes, NULL when
-- unknown (stored before the parser recorded it). Additive: old code ignores it.
ALTER TABLE chapters ADD COLUMN italic_paragraphs TEXT;
