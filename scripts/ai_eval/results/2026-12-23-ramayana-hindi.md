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
