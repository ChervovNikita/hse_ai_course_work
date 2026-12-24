from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from experiments.part_a.common import Data

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
joblib = pytest.importorskip("joblib")
pytest.importorskip("sklearn")


def make_data() -> Data:
    from experiments.part_a.common import Data

    rows = []
    for product in range(12):
        for rating in range(1, 6):
            full_text = f"Товар! оценка mark{rating} прод{product % 3}"
            rows.append(
                {
                    "product_id": product,
                    "rating": rating,
                    "full_text": full_text,
                    "subject_root": f"category{product % 2}",
                    "has_text": 1,
                    "has_pros": rating % 2,
                    "has_cons": product % 2,
                }
            )
    return Data("wb", train=pd.DataFrame(rows))


def test_saved_features_match_validation_matrix(tmp_path: Path) -> None:
    from experiments.part_a.common import (
        fit_feature_artifact,
        transform_feature_artifact,
    )

    data = make_data()
    _, validation, features = fit_feature_artifact(
        data,
        {
            "text": "full",
            "word": [1, 2],
            "char": [2, 3],
            "min_df": 1,
            "meta": ["flags", "length", "punct", "category"],
            "select_k": 8,
        },
    )
    path = tmp_path / "features.joblib"
    joblib.dump(features, path)
    # A caller provides review fields, not auxiliary counts computed by Data.
    frames = data.df.iloc[data.val_idx].drop(columns="n_words")

    restored = transform_feature_artifact(frames, joblib.load(path))

    np.testing.assert_array_equal(restored.toarray(), validation.toarray())


@pytest.mark.parametrize(
    ("name", "decode"),
    [("logreg", "argmax"), ("logreg", "median"), ("logreg", "bias"), ("ridge_reg", "thresholds")],
)
def test_fitted_decoders_survive_save_and_reload(name: str, decode: str, tmp_path: Path) -> None:
    from experiments.part_a.common import (
        build_features,
        fit_model_with_decoder,
        make_model,
        predict_fitted,
    )

    data = make_data()
    x_fit, x_val = build_features(data, {"text": "full", "word": [1, 1], "min_df": 1})
    config = {"model": {"name": name}, "decode": decode}
    model = make_model(config["model"])
    decoder = fit_model_with_decoder(
        model, config, x_fit, data.y_fit, np.ones(len(data.y_fit)), data.groups_fit
    )
    expected = predict_fitted(model, decoder, x_val)

    path = tmp_path / "model.joblib"
    joblib.dump((model, decoder), path)
    restored_model, restored_decoder = joblib.load(path)

    np.testing.assert_array_equal(predict_fitted(restored_model, restored_decoder, x_val), expected)
    assert set(expected) <= {1, 2, 3, 4, 5}
