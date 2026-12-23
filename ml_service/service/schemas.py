from typing import Literal

from pydantic import BaseModel, JsonValue

from bd.models import ExperimentStatus

Platform = Literal["wb", "amazon"]
Split = Literal["train", "validation", "test"]
SplitFilter = Literal["train", "validation", "test", "all"]
HealthFailure = Literal["database_unavailable", "schema_not_ready"]


class InfoResponse(BaseModel):
    name: str
    description: str
    parts: list[Literal["A", "B"]]
    platforms: list[Platform]
    metrics: list[Literal["macro_f1", "mae", "accuracy", "f1"]]


class ErrorResponse(BaseModel):
    detail: str


class HealthReadyResponse(BaseModel):
    status: Literal["ready"]


class HealthNotReadyResponse(BaseModel):
    status: Literal["not_ready"]
    reason: HealthFailure


class ModelConfig(BaseModel):
    name: str
    C: float | None = None
    alpha: float | None = None
    loss: str | None = None


class FeaturesConfig(BaseModel):
    text: str | None = None
    word: list[int] | None = None
    char: list[int] | None = None
    min_df: int | None = None
    max_features: int | None = None
    sublinear: bool | None = None
    binary: bool | None = None
    meta: list[str] | None = None
    select_k: int | None = None


class TrainingConfig(BaseModel):
    model: ModelConfig | None = None
    features: FeaturesConfig | None = None
    imbalance: str | None = None
    filters: list[str] | None = None
    decoding: str | None = None


class EvaluationSplit(BaseModel):
    split: Split


class MetricResponse(BaseModel):
    name: str
    value: float | None
    class_label: int | None = None


class EvaluationResponse(EvaluationSplit):
    trained_on: Literal["fit", "train"] | None = None
    split_id: str | None = None
    metrics: list[MetricResponse]


class ExperimentResponse(BaseModel):
    id: str
    origin_id: str
    platform: Platform
    title: str
    description: str | None
    training_config: TrainingConfig
    dataset_version: str | None
    status: ExperimentStatus


class ExperimentDetailResponse(ExperimentResponse):
    available_splits: list[Split]


class ExperimentListItem(ExperimentResponse):
    evaluations: list[EvaluationResponse]


class ExperimentListResponse(BaseModel):
    items: list[ExperimentListItem]
    total: int
    limit: int
    offset: int


class ExperimentMetricsResponse(BaseModel):
    id: str
    origin_id: str
    platform: Platform
    evaluations: list[EvaluationResponse]


class DifferenceSide(BaseModel):
    state: Literal["value", "null", "missing"]
    value: JsonValue


class ExperimentDifference(BaseModel):
    path: str
    reason: Literal["different", "unknown", "missing"]
    left: DifferenceSide
    right: DifferenceSide


class ExperimentComparisonResponse(BaseModel):
    left: ExperimentListItem
    right: ExperimentListItem
    split: SplitFilter
    differences: list[ExperimentDifference]
