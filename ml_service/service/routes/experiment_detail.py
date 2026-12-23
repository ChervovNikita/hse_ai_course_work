from fastapi import APIRouter

from service.catalog import build_experiment_detail
from service.routes.experiment_lookup import (
    LOOKUP_RESPONSES,
    ExperimentIdPath,
    ExperimentReaderDependency,
    LookupModeQuery,
    LookupPlatformQuery,
    find_experiment,
)
from service.schemas import ExperimentDetailResponse

router = APIRouter(tags=["Эксперименты"])


@router.get(
    "/experiments/{id}",
    response_model=ExperimentDetailResponse,
    response_model_exclude_unset=True,
    summary="Карточка эксперимента",
    description="Поиск по публичному ID или по исходному идентификатору и площадке.",
    responses=LOOKUP_RESPONSES,
)
def get_experiment(
    id: ExperimentIdPath,
    reader: ExperimentReaderDependency,
    by: LookupModeQuery = "id",
    platform: LookupPlatformQuery = None,
) -> ExperimentDetailResponse:
    return build_experiment_detail(find_experiment(reader, id, by, platform))
