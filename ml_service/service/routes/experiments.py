from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status

from bd.experiment_training import UnsupportedTemplate
from service.auth import AccessClaims, require_experiment_writer
from service.catalog import build_experiment_list_item
from service.db.dependencies import DatabaseUnavailable
from service.db.repository import (
    ExperimentCreator,
    ExperimentLister,
    get_experiment_creator,
    get_experiment_lister,
)
from service.schemas import (
    CreateExperimentRequest,
    ErrorResponse,
    ExperimentListItem,
    ExperimentListResponse,
    Platform,
)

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


@router.post(
    "/experiments",
    status_code=status.HTTP_201_CREATED,
    response_model=ExperimentListItem,
    response_model_exclude_unset=True,
    summary="Запустить эксперимент по шаблону",
    responses={
        401: {"model": ErrorResponse, "description": "Требуется действительный JWT"},
        403: {"model": ErrorResponse, "description": "Нет права запускать эксперименты"},
        404: {"model": ErrorResponse, "description": "Шаблон не найден"},
        409: {"model": ErrorResponse, "description": "Шаблон не поддерживает запуск"},
        503: {"model": ErrorResponse, "description": "База данных или авторизация недоступны"},
    },
)
def post_experiment(
    request: CreateExperimentRequest,
    response: Response,
    user: Annotated[AccessClaims, Depends(require_experiment_writer)],
    creator: Annotated[ExperimentCreator, Depends(get_experiment_creator)],
) -> ExperimentListItem:
    try:
        experiment = creator.create(request.template_id, user.sub)
    except UnsupportedTemplate as error:
        raise HTTPException(status_code=409, detail="Для шаблона нельзя запустить обучение") from error
    except DatabaseUnavailable as error:
        raise HTTPException(status_code=503, detail="База данных каталога недоступна") from error
    if experiment is None:
        raise HTTPException(status_code=404, detail="Шаблон не найден")
    response.headers["Location"] = f"/experiments/{experiment.id}"
    return build_experiment_list_item(experiment)
