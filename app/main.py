from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.base import BaseHTTPMiddleware
from contextlib import asynccontextmanager
from dotenv import load_dotenv
import aiohttp
import asyncio
import os
import structlog
import logging
import sys
import warnings

# Load .env FIRST before any app module that reads env vars at import time
# Local development (scripts/local/run_local.sh) must never pick up the real
# .env: load_dotenv() searches upward from this file, not the working dir.
if not os.environ.get("LOCAL_DATA_DIR"):
    load_dotenv()

from app.api import novels, tts, user, epub, download, download_v2, student_audio, ai
from app.core.settings import settings

# Configure structlog
logging.basicConfig(
    format="%(message)s",
    stream=sys.stdout,
    level=logging.INFO,
)

structlog.configure(
    processors=[
        structlog.stdlib.filter_by_level,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.stdlib.PositionalArgumentsFormatter(),
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        structlog.processors.JSONRenderer()
    ],
    context_class=dict,
    logger_factory=structlog.stdlib.LoggerFactory(),
    wrapper_class=structlog.stdlib.BoundLogger,
    cache_logger_on_first_use=True,
)

logger = structlog.get_logger()

session = None


def _open_ai_db() -> None:
    """Open (or create) the AI database file before the first request. A bad
    file must not stop the API: only the AI routes then fail."""
    from app.core.d1_client import get_ai_db
    if not settings.AI_DB_PATH:
        return
    try:
        get_ai_db()
    except Exception as e:  # noqa: BLE001
        logger.error("AI database unavailable; only AI features are affected",
                     error=f"{type(e).__name__}: {e}")


def _start_ai_loop():
    """One AI job loop per worker, only when a feature flag is on. Every
    feature reads the same per-chapter insights, so there is one handler.
    Returns the task, or None."""
    from app.services.ai import config as ai_config, jobs as ai_jobs
    from app.services.ai.provider import get_provider
    from app.core.d1_client import get_ai_db, get_d1_client

    if not ai_config.any_enabled() or not settings.AI_RUN_JOBS:
        return None
    if ai_jobs.get_handler() is None:
        from app.services.ai import insights
        ai_jobs.set_handler(insights.process_chapter)
    rt = ai_jobs.AIRuntime(get_d1_client(), get_provider(), get_ai_db())
    logger.info("AI job loop started", features=sorted(ai_config.enabled_features()))
    return asyncio.create_task(ai_jobs.ai_loop(rt))

@asynccontextmanager
async def lifespan(app: FastAPI):
    global session
    session = aiohttp.ClientSession()
    # Set the session in the novels module
    import app.api.novels as novels_module
    novels_module.session = session

    _open_ai_db()
    try:
        ai_task = _start_ai_loop()
    except Exception as e:  # noqa: BLE001
        ai_task = None
        logger.error("AI job loop not started", error=f"{type(e).__name__}: {e}")

    logger.info("Application startup complete", env=settings.ENVIRONMENT)
    yield
    if ai_task:
        ai_task.cancel()
        try:
            await ai_task
        except (asyncio.CancelledError, Exception):
            pass
    if session:
        await session.close()
    logger.info("Application shutdown complete")

app = FastAPI(title="Novel Reader API", lifespan=lifespan)


class NormalizeSlashesMiddleware(BaseHTTPMiddleware):
    """Collapse consecutive leading slashes (e.g. //novel/... → /novel/...)."""
    async def dispatch(self, request: Request, call_next):
        path = request.url.path
        if path.startswith("//"):
            normalized = "/" + path.lstrip("/")
            url = request.url.replace(path=normalized)
            return RedirectResponse(url=str(url), status_code=301)
        return await call_next(request)


def _any_localhost_origin():
    """Local development only: the Flutter web app on any localhost port.
    Where the AI tables live (AI_DB_PATH) says nothing about that."""
    if settings.LOCAL_DATA_DIR or settings.is_local:
        return r"http://(localhost|127\.0\.0\.1)(:\d+)?"
    return None


app.add_middleware(NormalizeSlashesMiddleware)
# Browser clients are pinned to known origins. Native mobile clients send no
# Origin header, so CORS doesn't apply to them. allow_credentials is False
# because we authenticate with a Bearer header rather than cookies — and
# "*" combined with credentials is invalid per spec, which is what this was.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://audiobook-web.netlify.app",
        "http://localhost:3000",
        "http://localhost:5000",
        "http://localhost:5001",
    ],
    allow_origin_regex=_any_localhost_origin(),
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error("Global exception handler caught error", error=str(exc), path=request.url.path)
    return JSONResponse(
        status_code=500,
        # The text of the error can name our accounts and servers: log only.
        content={"message": "Internal Server Error", "detail": "Internal Server Error"},
    )

@app.exception_handler(RequestValidationError)
async def invalid_request_handler(request: Request, exc: RequestValidationError):
    """FastAPI's own reply without the values sent: it repeats them, and one
    like Infinity can't be written as JSON, which made the reply a 500."""
    return JSONResponse(status_code=422, content={"detail": jsonable_encoder(
        [{key: error[key] for key in ("type", "loc", "msg")} for error in exc.errors()])})


app.include_router(novels.router)
app.include_router(tts.router)
app.include_router(user.router)
app.include_router(download.router)
app.include_router(download_v2.router)
app.include_router(epub.router)
app.include_router(student_audio.router)
app.include_router(ai.router)

@app.get("/health", status_code=200)
def health_check():
    return {"status": "healthy", "env": settings.ENVIRONMENT}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=settings.HOST, port=settings.PORT)