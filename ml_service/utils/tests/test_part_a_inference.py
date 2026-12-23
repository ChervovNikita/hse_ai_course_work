import os
from pathlib import Path

import pytest
from ml_service.utils.part_a_inference import (
    DEFAULT_MODEL_DIR,
    ArtifactInputError,
    ArtifactUnavailable,
    load_part_a_artifact,
    predict_part_a,
)


def test_part_a_loader_reports_missing_artifact(tmp_path: Path) -> None:
    with pytest.raises(ArtifactUnavailable):
        load_part_a_artifact(tmp_path, "A2", "f02_word12", "wb")


def test_part_a_predictor_reports_missing_and_invalid_feature_types() -> None:
    pytest.importorskip("pandas")
    pytest.importorskip("sklearn")
    artifact = {"features": {"dataset": "wb", "text": "plain", "blocks": [("flags", None)]}}

    with pytest.raises(ArtifactInputError) as error:
        predict_part_a(artifact, "Отзыв", {"has_text": True, "has_pros": False, "has_cons": "no"})

    assert error.value.missing == ["cons", "pros"]
    assert error.value.invalid == ["has_cons"]


def test_real_a2_artifact_predicts_without_training() -> None:
    if os.getenv("ML_FORWARD_SMOKE") != "1":
        pytest.skip("Set ML_FORWARD_SMOKE=1 to check the local A2 file")
    model_dir = Path(os.getenv("ML_MODEL_DIR") or DEFAULT_MODEL_DIR)
    artifact = load_part_a_artifact(model_dir, "A2", "f02_word12", "wb")
    assert load_part_a_artifact(model_dir, "A2", "f02_word12", "wb") is artifact

    rating = predict_part_a(artifact, "Товар пришёл вовремя, но упаковка была повреждена", {})

    assert type(rating) is int and 1 <= rating <= 5
