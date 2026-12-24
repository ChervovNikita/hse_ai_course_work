from typing import Annotated

from fastapi import APIRouter, Query

from service.catalog import build_experiment_metrics
from service.routes.experiment_lookup import (
    LOOKUP_RESPONSES,
    ExperimentIdPath,
    ExperimentReaderDependency,
    LookupModeQuery,
    LookupPlatformQuery,
    find_experiment,
)
from service.schemas import ExperimentMetricsResponse, SplitFilter

router = APIRouter(tags=["Эксперименты"])


@router.get(
    "/experiments/{id}/metrics",
    response_model=ExperimentMetricsResponse,
    response_model_exclude_unset=True,
    summary="Метрики эксперимента",
    description="Возвращает сохранённые оценки. При отсутствии оценок выдаёт пустой список.",
    responses=LOOKUP_RESPONSES,
)
def get_experiment_metrics(
    id: ExperimentIdPath,
    reader: ExperimentReaderDependency,
    by: LookupModeQuery = "id",
    platform: LookupPlatformQuery = None,
    split: Annotated[
        SplitFilter, Query(description="train, validation, test или all (все сохранённые оценки)")
    ] = "all",
) -> ExperimentMetricsResponse:
    return build_experiment_metrics(find_experiment(reader, id, by, platform), split)
