"""No test may reach the real Cloudflare account: a missed fake used to send
DELETEs to whatever database a local .env names. These win over .env."""

import os

for _name in ("CF_ACCOUNT_ID", "CF_API_TOKEN", "D1_DATABASE_ID",
              "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "R2_BUCKET_NAME"):
    os.environ[_name] = "test"
os.environ["R2_ENDPOINT_URL"] = "http://127.0.0.1:9"
os.environ["AI_DB_PATH"] = ""
