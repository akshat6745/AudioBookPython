#!/bin/zsh
# Run the backend locally: SQLite + files instead of Cloudflare D1 + R2.
# Never reads the real .env (it starts from ./local, which has none).
#   PYTHON=/path/to/python3.11 scripts/local/run_local.sh [port]
set -e
repo=${0:A:h:h:h}
data=$repo/local
port=${1:-8000}
mkdir -p $data
[ -f $data/jwt_secret ] || head -c 32 /dev/urandom | base64 > $data/jwt_secret
cd $data
export LOCAL_DATA_DIR=$data
export ENVIRONMENT=local
export SUPABASE_URL=http://unused.local SUPABASE_KEY=unused
export JWT_SECRET=$(cat $data/jwt_secret)
export AI_FEATURES=${AI_FEATURES-recap}
export AI_RUN_JOBS=${AI_RUN_JOBS:-false}
unset CF_ACCOUNT_ID CF_API_TOKEN D1_DATABASE_ID R2_ACCESS_KEY_ID R2_SECRET_ACCESS_KEY R2_BUCKET_NAME R2_ENDPOINT_URL
echo "Local backend: http://127.0.0.1:$port  data: $data  AI_FEATURES=$AI_FEATURES AI_RUN_JOBS=$AI_RUN_JOBS"
exec ${PYTHON:-python3} -m uvicorn app.main:app --app-dir $repo --host 127.0.0.1 --port $port
