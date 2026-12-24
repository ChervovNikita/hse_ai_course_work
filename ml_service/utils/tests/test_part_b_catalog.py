import pytest

from bd.models import Experiment
from service.catalog import build_experiment_list_item
from utils.export_part_b import select
from utils.part_b_catalog import catalog_rows


def test_part_b_catalog_keeps_platforms_and_saved_metrics_separate() -> None:
    rows = {row["id"]: row for row in catalog_rows()}
    assert len(rows) == 46
    assert rows["B1"]["origin_id"] == "sqrt_fit_wb"
    assert rows["B2"]["origin_id"] == "sqrt_fit_am"
    assert rows["B11"]["evaluations"] == []
    assert len(rows["B15"]["evaluations"]) == 1
    assert rows["B15"]["evaluations"][0]["trained_on"] == "train"
    assert len(rows["B19"]["evaluations"]) == 2  # two decoders, not two trained models
    assert len(rows["B46"]["evaluations"]) == 1
    assert all(evaluation["split"] in ("test", "validation")
               for row in rows.values() for evaluation in row["evaluations"])


def test_part_b_schema_preserves_nested_recipe_and_decoding() -> None:
    row = next(row for row in catalog_rows() if row["id"] == "B44")
    item = build_experiment_list_item(Experiment(**row, is_model_available=False))
    payload = item.model_dump(exclude_unset=True)
    assert payload["training_config"]["features"]["svd"]["n_components"] == 256
    assert payload["training_config"]["features"]["stack"]["model"]["name"] == "ensemble"
    assert payload["evaluations"][0]["decoding"] == "joint_shift"
    assert payload["evaluations"][0]["metrics"][0] == {"name": "macro_f1", "value": 0.55651}


def test_export_selection_accepts_both_id_types() -> None:
    assert list(select(["sqrt_fit_am", "B2", "B1"], False)) == ["B2", "B1"]
    assert len(select(None, True)) == 46
    with pytest.raises(ValueError, match="A1"):
        select(["A1"], False)
