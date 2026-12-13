"""FastAPI entry point.

We use an "app factory" (create_app) instead of building the app at import time,
so tests can create a fresh app with their own settings.
"""

import logging

from fastapi import FastAPI

from app.api import health
from app.core.config import get_settings


def create_app() -> FastAPI:
    settings = get_settings()
    logging.basicConfig(level=settings.log_level)  # replaced by structured logging in Phase 7

    app = FastAPI(title=settings.app_name, version="0.1.0")
    app.include_router(health.router)
    return app


app = create_app()  # uvicorn imports this: `uvicorn app.main:app`
