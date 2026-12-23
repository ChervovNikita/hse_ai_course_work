import re
from typing import Annotated, Literal, NoReturn

from fastapi import APIRouter, Depends, HTTPException, Path, Query, status
from fastapi.exceptions import RequestValidationError

from service.catalog import build_experiment_detail
from service.db.dependencies import DatabaseUnavailable
from service.db.repository import ExperimentReader, get_experiment_reader
from service.schemas import ErrorResponse, ExperimentDetailResponse, Platform

router = APIRouter(tags=["Эксперименты"])
public_id_pattern = re.compile(r"A[1-9][0-9]*")


def invalid_request(location: tuple[str, str], message: str, value: str | None) -> NoReturn:
    raise RequestValidationError(
        [{"type": "value_error", "loc": location, "msg": message, "input": value}]
    )


@router.get(
    "/experiments/{id}",
    response_model=ExperimentDetailResponse,
    response_model_exclude_unset=True,
    summary="Карточка эксперимента",
    description="Поиск по публичному ID или по исходному идентификатору и площадке.",
    responses={
        404: {"model": ErrorResponse, "description": "Эксперимент не найден"},
        409: {"model": ErrorResponse, "description": "Исходный идентификатор неоднозначен"},
        503: {"model": ErrorResponse, "description": "Каталог временно недоступен"},
    },
)
def get_experiment(
    id: Annotated[str, Path(description="Публичный ID или исходный идентификатор записи")],
    reader: Annotated[ExperimentReader, Depends(get_experiment_reader)],
    by: Annotated[Literal["id", "origin_id"], Query(description="Режим поиска")] = "id",
    platform: Annotated[Platform | None, Query(description="Обязательно при by=origin_id")] = None,
) -> ExperimentDetailResponse:
    if by == "id" and not public_id_pattern.fullmatch(id):
        invalid_request(("path", "id"), "Ожидается A и положительный номер без ведущих нулей", id)
    if by == "origin_id":
        if not id.strip() or id != id.strip():
            invalid_request(("path", "id"), "Origin ID должен быть непустым и без крайних пробелов", id)
        if platform is None:
            invalid_request(("query", "platform"), "Укажи площадку для поиска по origin_id", None)

    try:
        if by == "origin_id" and platform is not None:
            matches = reader.find_by_origin(id, platform)
            if len(matches) > 1:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="На площадке найдено несколько экспериментов с таким origin_id",
                )
            experiment = matches[0] if matches else None
        else:
            experiment = reader.find_by_id(id)
    except DatabaseUnavailable as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="База данных каталога недоступна или её схема не готова",
        ) from error

    if experiment is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Эксперимент не найден")
    return build_experiment_detail(experiment)
