# The AI database on the server

Accounts, books, chapters and reading progress are in Cloudflare D1. The AI
tables (analysis, search index, cached answers, question quotas, spending) are
in one SQLite file, `/data/ai/ai.sqlite`, on the `ai_data` Docker volume.
`AI_DB_PATH` in `docker-compose.prod.yml` points the API at it. It survives
redeploys and container re-creation; **`docker compose down -v` deletes it**.

It is created empty when missing. If it can't be opened, only `/ai/*` fails.

## Add or update analysis

On the Mac (reads production, uploads one private file to R2):

    PYTHONPATH=. python scripts/ai_db/export_ai_db.py --upload \
        --run run14-arcs-v7=downloads/ai_eval/arcs30b/input/chapters.jsonl

On the server, in `~/release`, with the key it printed:

    sudo DOMAIN=... docker compose -f docker-compose.prod.yml exec api \
        python scripts/ai_db/merge_ai_db.py KEY --book the-final-empire           # dry run
    # the same with --apply writes; no restart needed

Chapters whose stored text is not exactly what was analysed are skipped and
listed (speaker labels are paragraph indexes). Quotas are never touched.

## Check it

`/opt/homebrew/bin/python3 scripts/check_prod_ai.py` (asks for your password), and
`--free-limit`, which registers a throwaway free account.

## Go back to the AI tables in D1

Put an empty `AI_DB_PATH=` line in the server's `.env`, then `up -d` (a plain
`restart` doesn't re-read it). The file stays on the volume. Quotas and cached
answers are not carried over, and books deleted meanwhile still have their old
analysis in D1.
