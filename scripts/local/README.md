# Running the backend locally (AI features demo)

Local mode replaces Cloudflare D1 with a SQLite file and R2 with files under
`local/` (git-ignored). It never contacts Cloudflare and never reads `.env`.

```zsh
PYTHON=/path/to/python3.11 scripts/local/run_local.sh          # http://127.0.0.1:8000
python scripts/local/seed_books.py EPUB...                       # demo user + real uploads
LOCAL_DATA_DIR=local python scripts/ai_eval/import_insights.py downloads/ai_eval/run8-six-books downloads/ai_eval/run7-four-books
python scripts/local/walkthrough.py                              # checks + downloads/ai_eval/local_walkthrough.md
(cd scripts/local && python make_recap_due.py way-of-kings 12 --db ../../local/dev.sqlite)
```

Demo user: `demo_reader` / `Demo-reader-2026!`. Settings: `LOCAL_DATA_DIR`,
`AI_FEATURES=recap`, `AI_RUN_JOBS=false` (jobs queue up; no model runs locally).

App in Chrome (AudiobookAppFlutter, branch ai-features):
`flutter build web --dart-define=API_BASE_URL=http://127.0.0.1:8000`, then
serve `build/web` (e.g. `python3 -m http.server 5173 --bind 127.0.0.1`) and open
http://127.0.0.1:5173.
