from typing import Annotated

from fastapi import APIRouter, Depends, status
from fastapi.responses import JSONResponse

from service.db.repository import HealthCheck, get_health_check
from service.schemas import HealthNotReadyResponse, HealthReadyResponse

router = APIRouter(tags=["Сервис"])


@router.get(
    "/health",
    response_model=HealthReadyResponse,
    summary="Готовность каталога",
    description="Проверяет доступность PostgreSQL и схемы каталога без чтения записей.",
    responses={
        503: {"model": HealthNotReadyResponse, "description": "База данных или её схема не готовы"},
    },
)
def get_health(
    health_check: Annotated[HealthCheck, Depends(get_health_check)],
) -> HealthReadyResponse | JSONResponse:
    state = health_check()
    if state == "ready":
        return HealthReadyResponse(status="ready")

    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content=HealthNotReadyResponse(status="not_ready", reason=state).model_dump(),
    )
