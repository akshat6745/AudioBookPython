from pydantic_settings import BaseSettings
from typing import Optional
import os
import json

class Settings(BaseSettings):
    # App Config
    ENVIRONMENT: str = "production"
    DEBUG: bool = False
    LOG_LEVEL: str = "INFO"
    HOST: str = "0.0.0.0"
    PORT: int = 8080

    # External Services
    SHEET_ID: Optional[str] = None
    
    # Supabase (kept for user auth + EPUB upload)
    SUPABASE_URL: str
    SUPABASE_KEY: str

    # Cloudflare D1 (novels + chapter metadata)
    CF_ACCOUNT_ID: Optional[str] = None
    CF_API_TOKEN: Optional[str] = None
    D1_DATABASE_ID: Optional[str] = None

    # Cloudflare R2 (chapter content files)
    R2_ACCESS_KEY_ID: Optional[str] = None
    R2_SECRET_ACCESS_KEY: Optional[str] = None
    R2_BUCKET_NAME: Optional[str] = None
    R2_ENDPOINT_URL: Optional[str] = None

    # Google Sign-In — the *Web* OAuth client ID, which is the audience the
    # Android app mints its ID tokens for. Google sign-in is disabled (503)
    # while this is unset.
    GOOGLE_CLIENT_ID: Optional[str] = None

    # Migration escape hatch: accept pre-migration plaintext passwords at
    # login. Defaults off so it fails closed; enable it only for the window
    # between deploying hash verification and running
    # scripts/hash_existing_passwords.py, then turn it back off.
    ALLOW_PLAINTEXT_LOGIN: bool = False

    # Access-token signing secret. No default on purpose — token issuing
    # fails loudly rather than signing with a guessable value. Generate with:
    #   python -c "import secrets; print(secrets.token_urlsafe(48))"
    # Rotating this value invalidates every outstanding token (global logout).
    JWT_SECRET: Optional[str] = None
    JWT_EXPIRY_DAYS: int = 30

    # Upload verification
    VERIFY_UPLOADS: bool = True # Automatically verify content after upload

    # TTS concurrency
    TTS_MAX_CONCURRENT: int = 10
    # One request per paragraph: dialogue at 2x speed alone needs about 60 a
    # minute, and skipping chapters loads a few paragraphs of each.
    TTS_RATE_LIMIT_REQUESTS: int = 120
    TTS_RATE_LIMIT_WINDOW_SECONDS: int = 60
    DOWNLOAD_RATE_LIMIT_REQUESTS: int = 5
    DOWNLOAD_RATE_LIMIT_WINDOW_SECONDS: int = 3600

    # Sign-ups from one address (IPv6: one /64). Counted per server process,
    # like every rate_limit, so two workers allow up to twice this.
    REGISTER_RATE_LIMIT_REQUESTS: int = 10
    REGISTER_RATE_LIMIT_WINDOW_SECONDS: int = 3600

    # EPUB uploads: per user, the file itself, and what it unpacks to (the
    # parser holds the whole book in memory). The Caddyfile caps request
    # bodies too; keep its max_size above MAX_EPUB_MB.
    UPLOAD_RATE_LIMIT_REQUESTS: int = 10
    UPLOAD_RATE_LIMIT_WINDOW_SECONDS: int = 3600
    MAX_EPUB_MB: int = 60
    MAX_EPUB_UNPACKED_MB: int = 200
    # Reading an EPUB runs in its own process, stopped after this long.
    EPUB_PARSE_SECONDS: int = 90

    # Feedback messages per user.
    FEEDBACK_RATE_LIMIT_REQUESTS: int = 5
    FEEDBACK_RATE_LIMIT_WINDOW_SECONDS: int = 3600

    # Wrong passwords from one address for one username, and sign-in attempts
    # from one address in all (many phones can share a mobile address).
    LOGIN_RATE_LIMIT_FAILURES: int = 10
    LOGIN_RATE_LIMIT_REQUESTS: int = 200
    LOGIN_RATE_LIMIT_WINDOW_SECONDS: int = 900

    # Admin usernames, comma-separated, matched exactly (capitals count).
    # They may change book covers and have no daily cap on Ask. Empty = nobody.
    ADMIN_USERS: str = ""

    # AI features (docs: AudiobookAppFlutter/docs/AI_FEATURES_PLAN.md).
    # Comma list of recap,ask,voices,ambience; empty = everything off.
    AI_FEATURES: str = ""
    AI_PROVIDER: str = "workers_ai"  # workers_ai | anthropic
    AI_WORKERS_MODEL: str = "@cf/meta/llama-3.1-8b-instruct"
    # Neurons per UTC day; stays under the free 10,000.
    AI_DAILY_NEURON_CAP: int = 9000
    # Most the app may spend on AI per UTC month, all users together (Workers AI
    # beyond the free allowance + paid providers). 0 = free usage only.
    AI_MONTHLY_BUDGET_USD: float = 0
    ANTHROPIC_API_KEY: Optional[str] = None
    # false: progress saves still queue AI jobs, but this server doesn't run
    # them (local demo without a model, or a worker-less deployment).
    AI_RUN_JOBS: bool = True
    # "Ask the book": a self-hosted chat model behind an OpenAI-compatible API
    # (Ollama: http://127.0.0.1:11434/v1). Unset = Ask answers only from
    # stored data (glossary) and reports the model as unavailable.
    AI_CHAT_URL: Optional[str] = None
    AI_CHAT_MODEL: str = "qwen3:4b-instruct"
    # Who answers Ask: "local" (the AI_CHAT_URL model), "anthropic" (Claude
    # through the API with ANTHROPIC_API_KEY; each answer is paid and needs
    # AI_MONTHLY_BUDGET_USD > 0) or "claude_cli" (the `claude` CLI on the
    # owner's Mac and subscription: local testing only, never production).
    AI_CHAT_PROVIDER: str = "local"
    AI_CHAT_CLAUDE_MODEL: str = "claude-haiku-5-5"
    AI_CHAT_CLI_MODEL: str = "haiku"
    # Key for a hosted OpenAI-compatible AI_CHAT_URL, sent as a Bearer token.
    # Gemini: AI_CHAT_URL=https://generativelanguage.googleapis.com/v1beta/openai
    # with a Gemini model in AI_CHAT_MODEL. Set it in .env only.
    AI_CHAT_API_KEY: Optional[str] = None
    # Optional "reasoning_effort" for that model ("none" keeps a thinking
    # model from spending the answer's token budget on thinking).
    AI_CHAT_REASONING_EFFORT: Optional[str] = None
    # Embedding model on the same server, for search by meaning (unset = keyword
    # search only). Ollama: qwen3-embedding:0.6b.
    AI_EMBED_MODEL: Optional[str] = None
    # Server for AI_EMBED_MODEL when it is not AI_CHAT_URL (a hosted chat API
    # with a local Ollama for embeddings). Unset = AI_CHAT_URL.
    AI_EMBED_URL: Optional[str] = None
    # Questions per user per UTC day that reach the model: Pro accounts
    # (users.plan = 'pro') get AI_ASK_DAILY_LIMIT, free ones
    # AI_FREE_ASK_DAILY_LIMIT, then a 402 "Pro, stay tuned" until the next
    # day. 0 makes Ask Pro-only. Cached answers don't count. Recaps stay free.
    AI_ASK_DAILY_LIMIT: int = 10
    AI_FREE_ASK_DAILY_LIMIT: int = 5
    # Requests a minute to the chat model, all users together: keep it just
    # under the model's own limit (Gemini's free tier: 15). 0 = no limit.
    AI_CHAT_REQUESTS_PER_MINUTE: int = 0
    # Questions a minute from one user, unlimited users too. 0 = no limit.
    AI_ASKS_PER_MINUTE_PER_USER: int = 3
    # Usernames with no per-user daily cap (the owner), comma-separated.
    # The app-wide AI budget still applies to them.
    AI_UNLIMITED_USERS: str = ""

    # Local development only: a folder for a SQLite database and chapter files
    # standing in for Cloudflare D1 and R2. Unset in production.
    LOCAL_DATA_DIR: Optional[str] = None
    # A SQLite file holding just the AI tables (chapter_insights, ai_quota,
    # ...). Everything else still uses Cloudflare. In production it is on the
    # ai_data volume (docker-compose.prod.yml); empty = AI tables in D1.
    AI_DB_PATH: Optional[str] = None
    
    @property
    def is_local(self) -> bool:
        return self.ENVIRONMENT.lower() in ("local", "dev", "development")

    class Config:
        env_file = ".env"
        case_sensitive = True
        extra = "ignore"  # unrelated keys in .env (e.g. PYTHON_VERSION)

def get_settings() -> Settings:
    """Get settings instance."""
    return settings

settings = Settings()
