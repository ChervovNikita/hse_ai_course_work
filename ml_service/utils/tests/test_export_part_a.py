from pathlib import Path

import pytest
from ml_service.utils import export_part_a
from ml_service.utils.export_part_a import (
    CATALOG_SIZE,
    export,
    load_catalog,
    select_experiments,
)


def test_default_exports_only_wb_baseline() -> None:
    catalog = load_catalog()

    [config] = select_experiments(catalog, None, False)

    assert (config.id, config.origin_id, config.platform, config.decode) == (
        "A2", "f02_word12", "wb", "argmax"
    )


def test_selection_preserves_requested_ids_and_uses_actual_csv_configs() -> None:
    selected = select_experiments(load_catalog(), ["A112", "A2", "A112"], False)

    assert [row.id for row in selected] == ["A112", "A2"]
    assert selected[0].decode == "bias"
    assert selected[0].features["word"] == [1, 3]


def test_all_selects_the_catalog_in_csv_order() -> None:
    catalog = load_catalog()

    assert select_experiments(catalog, None, True) == catalog
    assert [row.id for row in catalog] == [f"A{i}" for i in range(1, CATALOG_SIZE + 1)]


def test_unknown_id_fails_before_training() -> None:
    with pytest.raises(ValueError, match="A0"):
        select_experiments(load_catalog(), ["A0"], False)


def test_existing_artifact_in_serving_folder_updates_availability_without_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = select_experiments(load_catalog(), None, False)[0]
    artifact = tmp_path / "A2.joblib"
    artifact.write_bytes(b"test artifact")
    monkeypatch.setattr(export_part_a, "OUTPUT_DIR", tmp_path)
    calls: list[list[str]] = []

    def run(command: list[str], *, cwd: Path, check: bool) -> None:
        assert cwd == export_part_a.SERVICE_DIR
        assert check is True
        calls.append(command)

    monkeypatch.setattr(export_part_a.subprocess, "run", run)
    export([config], tmp_path, overwrite=False)

    assert calls == [
        [str(export_part_a.DB_PYTHON), "-m", "bd.model_availability", "A2", str(artifact)]
    ]
    assert artifact.read_bytes() == b"test artifact"


def test_existing_artifact_outside_serving_folder_does_not_update_database(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = select_experiments(load_catalog(), None, False)[0]
    (tmp_path / "A2.joblib").write_bytes(b"test artifact")
    monkeypatch.setattr(export_part_a, "OUTPUT_DIR", tmp_path / "published")

    def run(*args: object, **kwargs: object) -> None:
        pytest.fail("A private export should not update PostgreSQL")

    monkeypatch.setattr(export_part_a.subprocess, "run", run)
    export([config], tmp_path, overwrite=False)
