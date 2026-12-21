#!/bin/zsh
# Run the backend on this Mac.
#
#   PYTHON=/path/to/python3.11 scripts/local/run_local.sh [port]            # default
#   PYTHON=... scripts/local/run_local.sh --offline [port]
#
# Default: real Cloudflare D1 + R2 (your accounts, books, progress: the real
# .env is used), with only the AI tables in local/ai.sqlite. Progress you save
# here is saved to production, as from the app.
# --offline: SQLite + files only (local/dev.sqlite, local/r2), never Cloudflare;
# the real .env is never read.
set -e
repo=${0:A:h:h:h}
data=$repo/local
mode=cloud
[ "$1" = "--offline" ] && { mode=offline; shift; }
port=${1:-8000}
mkdir -p $data
export AI_FEATURES=${AI_FEATURES-recap,ask}
export AI_RUN_JOBS=${AI_RUN_JOBS:-false}
# Ask the book: a self-hosted model (scripts/local/start_chat_model.sh).
export AI_CHAT_URL=${AI_CHAT_URL-http://127.0.0.1:11434/v1}
export AI_CHAT_MODEL=${AI_CHAT_MODEL:-qwen3:4b-instruct}
export AI_EMBED_MODEL=${AI_EMBED_MODEL-qwen3-embedding:0.6b}
export AI_ASK_DAILY_LIMIT=${AI_ASK_DAILY_LIMIT:-200}
if [ $mode = offline ]; then
  [ -f $data/jwt_secret ] || head -c 32 /dev/urandom | base64 > $data/jwt_secret
  cd $data
  export LOCAL_DATA_DIR=$data
  export ENVIRONMENT=local
  export SUPABASE_URL=http://unused.local SUPABASE_KEY=unused
  export JWT_SECRET=$(cat $data/jwt_secret)
  unset CF_ACCOUNT_ID CF_API_TOKEN D1_DATABASE_ID R2_ACCESS_KEY_ID R2_SECRET_ACCESS_KEY R2_BUCKET_NAME R2_ENDPOINT_URL
else
  cd $repo
  unset LOCAL_DATA_DIR
  export ENVIRONMENT=local  # .env says production, which refuses localhost web apps
  export AI_DB_PATH=$data/ai.sqlite
fi
echo "Backend ($mode): http://127.0.0.1:$port  AI_FEATURES=$AI_FEATURES AI_RUN_JOBS=$AI_RUN_JOBS"
exec ${PYTHON:-python3} -m uvicorn app.main:app --app-dir $repo --host 127.0.0.1 --port $port
