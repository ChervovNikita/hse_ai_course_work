from pathlib import Path

import pytest

from utils.export_part_b import save, select
from utils.part_a_inference import ArtifactUnavailable
from utils.part_b_catalog import training_config
from utils.part_b_inference import load_part_b_artifact, predict_part_b


def test_part_b_export_round_trip(tmp_path: Path) -> None:
    pandas = pytest.importorskip("pandas")
    for package in ("catboost", "emoji", "joblib", "sklearn"):
        pytest.importorskip(package)

    def frame(prefix: str) -> object:
        return pandas.DataFrame([
            {"product_id": f"{prefix}{i}", "rating": rating, "full_text": word}
            for i in range(5) for rating, word in enumerate(("awful", "bad", "okay", "good", "great"), 1)
        ])

    recipe = select(["B4"], False)["B4"]
    partitions = {key: frame(key) for key in ("fit", "validation", "test")}
    save("B4", recipe, partitions, tmp_path, overwrite=False)
    path = tmp_path / "B4.joblib"
    loaded = load_part_b_artifact(path, "B4", "lr_fit_am", "amazon", training_config(recipe))
    assert predict_part_b(loaded, "great") == 5
    with pytest.raises(ArtifactUnavailable):
        load_part_b_artifact(path, "B4", "lr_fit_wb", "wb", training_config(recipe))
