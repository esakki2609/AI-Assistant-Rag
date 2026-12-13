"""FastAPI entry point.

We use an "app factory" (create_app) instead of building the app at import time,
so tests can create a fresh app with their own settings.
"""

import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request

from app.api import chat, health
from app.core.config import get_settings
from app.core.logging import request_id_var, setup_logging
from app.rag import build_rag_service

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Runs once when the server starts (before `yield`) and once when it stops."""
    settings = get_settings()
    app.state.rag = build_rag_service(settings)

    # Index new/changed documents. Incremental, so a normal restart costs nothing.
    # If it fails (e.g. Gemini quota), keep serving the existing index instead of crashing.
    try:
        report = app.state.rag.ingest()
        logger.info(
            "ingestion_finished",
            extra={
                "indexed": len(report.indexed),
                "unchanged": len(report.skipped),
                "removed": len(report.removed),
            },
        )
    except Exception:
        logger.exception("Startup ingestion failed; serving the existing index")
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    setup_logging(settings.log_level, settings.log_format)

    app = FastAPI(title=settings.app_name, version="0.1.0", lifespan=lifespan)

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        """Runs around every request (like Express middleware): gives it an ID and times it."""
        # Reuse the caller's ID if a proxy/load balancer already set one; else make a new one.
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        token = request_id_var.set(request_id)
        started = time.perf_counter()
        try:
            response = await call_next(request)
            response.headers["X-Request-ID"] = request_id
            # For /chat/stream this measures until streaming STARTS;
            # the rag_answer log line has the full answer time.
            logger.info(
                "request",
                extra={
                    "method": request.method,
                    "path": request.url.path,
                    "status": response.status_code,
                    "duration_ms": round((time.perf_counter() - started) * 1000),
                },
            )
            return response
        finally:
            request_id_var.reset(token)  # don't leak this ID into the next request

    app.include_router(health.router)
    app.include_router(chat.router)
    return app


app = create_app()  # uvicorn imports this: `uvicorn app.main:app`
