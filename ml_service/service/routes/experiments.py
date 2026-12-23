from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, status

from service.catalog import build_experiment_list_item
from service.db.dependencies import DatabaseUnavailable
from service.db.repository import ExperimentLister, get_experiment_lister
from service.schemas import ErrorResponse, ExperimentListResponse, Platform

router = APIRouter(tags=["Эксперименты"])


@router.get(
    "/experiments",
    response_model=ExperimentListResponse,
    response_model_exclude_unset=True,
    summary="Список экспериментов",
    description="Возвращает страницу каталога. total учитывает фильтр, но не пагинацию.",
    responses={503: {"model": ErrorResponse, "description": "Каталог временно недоступен"}},
)
def get_experiments(
    lister: Annotated[ExperimentLister, Depends(get_experiment_lister)],
    platform: Annotated[Platform | None, Query(description="Фильтр по площадке")] = None,
    limit: Annotated[int, Query(ge=1, le=100, description="Максимальный размер страницы")] = 20,
    offset: Annotated[int, Query(ge=0, description="Сколько записей пропустить")] = 0,
) -> ExperimentListResponse:
    try:
        total, experiments = lister.list_experiments(platform=platform, limit=limit, offset=offset)
    except DatabaseUnavailable as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="База данных каталога недоступна или её схема не готова",
        ) from error

    return ExperimentListResponse(
        items=[build_experiment_list_item(experiment) for experiment in experiments],
        total=total,
        limit=limit,
        offset=offset,
    )
