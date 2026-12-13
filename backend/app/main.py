"""FastAPI entry point.

We use an "app factory" (create_app) instead of building the app at import time,
so tests can create a fresh app with their own settings.
"""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api import chat, health
from app.core.config import get_settings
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
            "Ingestion: %d indexed, %d unchanged, %d removed",
            len(report.indexed),
            len(report.skipped),
            len(report.removed),
        )
    except Exception:
        logger.exception("Startup ingestion failed; serving the existing index")
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    logging.basicConfig(level=settings.log_level)  # replaced by structured logging in Phase 7

    app = FastAPI(title=settings.app_name, version="0.1.0", lifespan=lifespan)
    app.include_router(health.router)
    app.include_router(chat.router)
    return app


app = create_app()  # uvicorn imports this: `uvicorn app.main:app`
