import os
from collections.abc import Callable, Mapping
from pathlib import Path

from pydantic import JsonValue

from bd.models import Experiment
from utils.part_a_inference import (
    DEFAULT_MODEL_DIR,
    load_part_a_artifact,
    predict_part_a,
)
from utils.part_b_inference import PART_B_ID, load_part_b_artifact, predict_part_b

ModelPredictor = Callable[[Experiment, str, Mapping[str, JsonValue]], int]


class MissingModelParameters(ValueError):
    def __init__(self, fields: list[str]) -> None:
        self.fields = fields
        super().__init__("Missing additional model inputs")


def validate_forward_parameters(
    experiment: Experiment,
    provided: Mapping[str, JsonValue] | None,
) -> None:
    """Require every input advertised by an experiment before calling its model."""
    values = provided or {}
    missing = sorted(name for name in (experiment.optional_parameters or {}) if values.get(name) is None)
    if missing:
        raise MissingModelParameters(missing)


def predict_rating(experiment: Experiment, text: str, parameters: Mapping[str, JsonValue]) -> int:
    model_dir = Path(os.getenv("ML_MODEL_DIR") or DEFAULT_MODEL_DIR)
    if PART_B_ID.fullmatch(experiment.id):
        part_b = load_part_b_artifact(
            model_dir / "part_b" / f"{experiment.id}.joblib", experiment.id, experiment.origin_id,
            experiment.platform, experiment.training_config,
        )
        return predict_part_b(part_b, text)
    artifact = load_part_a_artifact(model_dir, experiment.id, experiment.origin_id, experiment.platform)
    return predict_part_a(artifact, text, parameters)


def get_model_predictor() -> ModelPredictor:
    return predict_rating
