"""Health endpoint: used by Docker / load balancers to ask "is this service alive?"."""

from typing import Annotated

from fastapi import APIRouter, Depends

from app.core.config import Settings, get_settings

router = APIRouter(tags=["health"])

# Dependency injection: FastAPI calls get_settings() and passes the result in.
# `Annotated[Type, Depends(...)]` is FastAPI's recommended style (type + "how to get it").
# In tests we can override get_settings to inject fake settings.
SettingsDep = Annotated[Settings, Depends(get_settings)]


@router.get("/health")
def health(settings: SettingsDep) -> dict[str, str]:
    # Phase 7 extends this to also check that Chroma is reachable ("readiness").
    return {"status": "ok", "app": settings.app_name, "environment": settings.environment}
