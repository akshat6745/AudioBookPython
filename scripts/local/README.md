# Running the backend locally

Default (`scripts/local/run_local.sh`): **real Cloudflare D1 + R2** (your accounts,
books and progress; credentials from the real `.env`), with only the AI tables
(`chapter_insights`, `ai_jobs`, `ai_usage`, ...) in `local/ai.sqlite`. Progress
saved here is saved to production, exactly as from the app. Load Kaggle insights
for your Cloudflare books (reads Cloudflare, writes only `local/ai.sqlite`):

    AI_DB_PATH=local/ai.sqlite python scripts/ai_eval/import_insights.py downloads/ai_eval/run7-four-books downloads/ai_eval/run8-six-books

Chapters whose stored text differs from what the model analysed (books parsed by
the old parser) are skipped.

Website against it (audiobook-web, branch ai-features):

    REACT_APP_API_BASE_URL=http://127.0.0.1:8000 npm start

---

Offline mode (`run_local.sh --offline`): no Cloudflare at all; the notes below.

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
