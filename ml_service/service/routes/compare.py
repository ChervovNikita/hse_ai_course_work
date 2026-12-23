from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, status

from service.catalog import build_experiment_list_item
from service.comparison import compare_experiments
from service.db.dependencies import DatabaseUnavailable
from service.routes.experiment_lookup import (
    ExperimentReaderDependency,
)
from service.schemas import ErrorResponse, ExperimentComparisonResponse, SplitFilter
from utils.experiment_ids import PUBLIC_EXPERIMENT_ID_PATTERN

router = APIRouter(tags=["Эксперименты"])
PublicExperimentId = Annotated[str, Query(pattern=PUBLIC_EXPERIMENT_ID_PATTERN)]


@router.get(
    "/models/compare",
    response_model=ExperimentComparisonResponse,
    response_model_exclude_unset=True,
    summary="Сравнение двух экспериментов",
    description="Возвращает полные записи и различия, не ранжируя эксперименты.",
    responses={
        400: {"model": ErrorResponse, "description": "Сравнение эксперимента с собой"},
        404: {"model": ErrorResponse, "description": "Один из экспериментов не найден"},
        503: {"model": ErrorResponse, "description": "Каталог временно недоступен"},
    },
)
def get_comparison(
    left_experiment_id: PublicExperimentId,
    right_experiment_id: PublicExperimentId,
    reader: ExperimentReaderDependency,
    split: Annotated[
        SplitFilter, Query(description="Фильтр различий по оценкам; записи остаются полными")
    ] = "all",
) -> ExperimentComparisonResponse:
    try:
        left = reader.find_by_id(left_experiment_id)
        if left is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Левый эксперимент не найден")
        if left_experiment_id == right_experiment_id:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Нужны два разных эксперимента",
            )
        right = reader.find_by_id(right_experiment_id)
        if right is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Правый эксперимент не найден")
    except DatabaseUnavailable as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="База данных каталога недоступна или её схема не готова",
        ) from error

    return compare_experiments(
        build_experiment_list_item(left), build_experiment_list_item(right), split
    )
