from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    SecretStr,
    StringConstraints,
    field_validator,
)

from bd.models import AccessLevel, ExperimentStatus
from utils.experiment_ids import PUBLIC_EXPERIMENT_ID_PATTERN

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


Username = Annotated[str, StringConstraints(min_length=1, max_length=64, strip_whitespace=True)]


class LoginRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    username: Username
    password: Annotated[SecretStr, Field(min_length=1, max_length=256)]


class RegisterRequest(LoginRequest):
    password: Annotated[SecretStr, Field(min_length=12, max_length=256)]
    code: Annotated[SecretStr, Field(min_length=1, max_length=256)] | None = None


class RegisterResponse(BaseModel):
    username: Username
    assess: AccessLevel


class TokenResponse(BaseModel):
    access_token: str
    token_type: Literal["bearer"]
    expires_in: int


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


class PartBTrainingConfig(BaseModel):
    pipeline: Literal["catboost_v1"]
    model: dict[str, JsonValue]
    features: dict[str, JsonValue]
    imbalance: str
    filters: list[str]
    decoding: str
    decode_params: dict[str, JsonValue]
    trained_on: Literal["fit", "train"]
    split: dict[str, JsonValue]


class EvaluationSplit(BaseModel):
    split: Split


class MetricResponse(BaseModel):
    name: str
    value: float | None
    class_label: int | None = None


class EvaluationResponse(EvaluationSplit):
    trained_on: Literal["fit", "train"] | None = None
    split_id: str | None = None
    decoding: str | None = None
    metrics: list[MetricResponse]


class ExperimentResponse(BaseModel):
    id: str
    origin_id: str
    platform: Platform
    title: str
    description: str | None
    training_config: Annotated[PartBTrainingConfig | TrainingConfig, Field(union_mode="left_to_right")]
    dataset_version: str | None
    status: ExperimentStatus
    optional_parameters: dict[str, str] | None
    is_model_available: bool
    author: str | None


class ExperimentDetailResponse(ExperimentResponse):
    available_splits: list[Split]


class ExperimentListItem(ExperimentResponse):
    evaluations: list[EvaluationResponse]


class ExperimentListResponse(BaseModel):
    items: list[ExperimentListItem]
    total: int
    limit: int
    offset: int


class CreateExperimentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    template_id: Annotated[str, StringConstraints(pattern=PUBLIC_EXPERIMENT_ID_PATTERN)]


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


class ForwardRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    experiment_id: Annotated[str, StringConstraints(pattern=PUBLIC_EXPERIMENT_ID_PATTERN)]
    text: Annotated[str, Field(min_length=1, max_length=10_000)]
    optional_parameters: dict[str, JsonValue] = Field(default_factory=dict)

    @field_validator("text")
    @classmethod
    def reject_blank_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Текст отзыва не может быть пустым")
        return value


class ForwardResponse(BaseModel):
    experiment_id: str
    platform: Platform
    rating: Annotated[int, Field(ge=1, le=5)]


class ForwardParameterProblem(BaseModel):
    code: Literal["missing_model_parameters", "invalid_model_parameters"]
    fields: list[str]


class ForwardValidationIssue(BaseModel):
    loc: list[str | int]
    msg: str
    type: str


class ForwardValidationResponse(BaseModel):
    detail: list[ForwardValidationIssue] | ForwardParameterProblem
