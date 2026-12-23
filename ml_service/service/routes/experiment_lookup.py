import re
from typing import Annotated, Literal, NoReturn

from fastapi import Depends, HTTPException, Path, Query, status
from fastapi.exceptions import RequestValidationError

from bd.models import Experiment
from service.db.dependencies import DatabaseUnavailable
from service.db.repository import ExperimentReader, get_experiment_reader
from service.schemas import ErrorResponse, Platform
from utils.experiment_ids import PUBLIC_EXPERIMENT_ID_PATTERN

LookupMode = Literal["id", "origin_id"]
ExperimentIdPath = Annotated[str, Path(description="Публичный ID или исходный идентификатор записи")]
LookupModeQuery = Annotated[LookupMode, Query(description="Режим поиска")]
LookupPlatformQuery = Annotated[Platform | None, Query(description="Обязательно при by=origin_id")]
ExperimentReaderDependency = Annotated[ExperimentReader, Depends(get_experiment_reader)]
LOOKUP_RESPONSES: dict[int | str, dict[str, object]] = {
    404: {"model": ErrorResponse, "description": "Эксперимент не найден"},
    409: {"model": ErrorResponse, "description": "Исходный идентификатор неоднозначен"},
    503: {"model": ErrorResponse, "description": "Каталог временно недоступен"},
}
PUBLIC_ID_PATTERN = re.compile(PUBLIC_EXPERIMENT_ID_PATTERN)


def _invalid_request(location: tuple[str, str], message: str, value: str | None) -> NoReturn:
    raise RequestValidationError(
        [{"type": "value_error", "loc": location, "msg": message, "input": value}]
    )


def find_experiment(
    reader: ExperimentReader, key: str, by: LookupMode, platform: Platform | None
) -> Experiment:
    if by == "id" and not PUBLIC_ID_PATTERN.fullmatch(key):
        _invalid_request(("path", "id"), "Ожидается публичный ID, например A2 или SERVICE1", key)
    if by == "origin_id":
        if not key.strip() or key != key.strip():
            _invalid_request(
                ("path", "id"), "Origin ID должен быть непустым и без крайних пробелов", key
            )
        if platform is None:
            _invalid_request(("query", "platform"), "Укажи площадку для поиска по origin_id", None)

    try:
        if by == "origin_id" and platform is not None:
            matches = reader.find_by_origin(key, platform)
            if len(matches) > 1:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="На площадке найдено несколько экспериментов с таким origin_id",
                )
            experiment = matches[0] if matches else None
        else:
            experiment = reader.find_by_id(key)
    except DatabaseUnavailable as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="База данных каталога недоступна или её схема не готова",
        ) from error

    if experiment is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Эксперимент не найден")
    return experiment
