"""Health endpoints, used by Docker / Kubernetes / load balancers.

/health        LIVENESS:  "is the process running?" Cheap, checks nothing else.
               If it fails, the platform restarts the container.
/health/ready  READINESS: "can it serve users right now?" Checks the vector store.
               If it fails (503), the load balancer stops sending traffic here,
               but does NOT restart it (Chroma may just be starting up).
"""

import logging
from typing import Annotated

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse

from app.api.chat import RagDep
from app.core.config import Settings, get_settings

logger = logging.getLogger(__name__)

router = APIRouter(tags=["health"])

# Dependency injection: FastAPI calls get_settings() and passes the result in.
# `Annotated[Type, Depends(...)]` is FastAPI's recommended style (type + "how to get it").
# In tests we can override get_settings to inject fake settings.
SettingsDep = Annotated[Settings, Depends(get_settings)]


@router.get("/health")
def health(settings: SettingsDep) -> dict[str, str]:
    return {"status": "ok", "app": settings.app_name, "environment": settings.environment}


@router.get("/health/ready")
def ready(rag: RagDep) -> JSONResponse:
    try:
        chunks = rag.collection.count()  # a real round trip to Chroma
    except Exception:
        logger.exception("readiness_check_failed")
        return JSONResponse({"status": "unavailable", "vector_store": "down"}, status_code=503)
    # An empty index is "up but useless": report it, so it's visible on a dashboard.
    return JSONResponse({"status": "ready", "vector_store": "up", "chunks": chunks})
