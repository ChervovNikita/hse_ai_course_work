import os
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from bd.experiment_training import process_next_training_job
from bd.training_worker import train_experiment
from service.db.dependencies import get_engine, open_session
from service.db.repository import ExperimentRepository
from service.forward import get_model_predictor
from service.main import app


def test_training_lifecycle_and_catalog(tmp_path: Path) -> None:
    if not os.getenv("ML_DB_TEST_PROJECT", "").startswith("ml-service-db-check-"):
        pytest.skip("Run this write test only through the temporary database script")

    repository = ExperimentRepository(open_session)
    template = repository.find_by_id("A2")
    assert template is not None
    with ThreadPoolExecutor(max_workers=2) as pool:
        created = list(pool.map(lambda author: repository.create("A2", author), ("writer", "reader")))
    first, second = sorted(
        (item for item in created if item is not None),
        key=lambda item: int(item.id.removeprefix("SERVICE")),
    )
    assert first.id != second.id
    assert {first.author, second.author} == {"writer", "reader"}
    for experiment in (first, second):
        assert experiment.id == experiment.origin_id
        assert experiment.status == "running"
        assert not experiment.is_model_available
        assert experiment.evaluations == []
        assert experiment.dataset_version is None
        assert experiment.training_config == template.training_config

    # Real child processes, with no ML libraries, datasets or existing weights.
    runner = tmp_path / "training-python"
    runner.write_text(
        f"#!{sys.executable}\n"
        "import json, pathlib, sys\n"
        "request = json.load(sys.stdin)\n"
        f"if request['id'] == {second.id!r}: sys.exit(7)\n"
        "assert request['training_config']['decoding'] == 'argmax'\n"
        "out = pathlib.Path(sys.argv[-1])\n"
        "(out / (request['id'] + '.joblib')).write_bytes(b'test artifact')\n"
        "metrics = dict(macro_f1=0.4, mae=0.5, accuracy=0.6)\n"
        "metrics.update({f'f1_{i}': 0.4 for i in range(1, 6)})\n"
        "(out / 'metrics.json').write_text(json.dumps(metrics))\n",
        encoding="utf-8",
    )
    runner.chmod(0o700)

    with TestClient(app) as client:
        assert client.post("/forward", json={"experiment_id": first.id, "text": "Отзыв"}).status_code == 409
        detail = client.get(f"/experiments/{first.id}").json()
        assert detail["status"] == "running"
        assert detail["dataset_version"] is None

    trainer = partial(train_experiment, python=runner, model_dir=tmp_path)
    for _ in range(2):
        with Session(get_engine()) as session, session.begin():
            assert process_next_training_job(session, trainer)
    with Session(get_engine()) as session, session.begin():
        assert not process_next_training_job(session, trainer)

    assert (tmp_path / "part_a" / f"{first.id}.joblib").is_file()
    assert not (tmp_path / "part_a" / f"{second.id}.joblib").exists()
    app.dependency_overrides[get_model_predictor] = lambda: lambda experiment, text, parameters: 4
    try:
        with TestClient(app) as client:
            page = client.get("/experiments", params={"offset": 140}).json()
            items = {item["id"]: item for item in page["items"]}
            assert items[first.id]["status"] == "completed"
            assert items[first.id]["is_model_available"] is True
            assert items[first.id]["dataset_version"] == "wb-v1"
            assert items[second.id]["status"] == "failed"
            assert items[second.id]["is_model_available"] is False
            assert items[second.id]["dataset_version"] is None
            metrics = client.get(f"/experiments/{first.id}/metrics").json()["evaluations"]
            assert metrics[0]["metrics"][0] == {"name": "macro_f1", "value": 0.4}
            comparison = client.get(
                "/models/compare", params={"left_experiment_id": "A2", "right_experiment_id": first.id}
            )
            assert comparison.status_code == 200
            assert comparison.json()["left"]["dataset_version"] == "wb-v1"
            assert comparison.json()["right"]["dataset_version"] == "wb-v1"
            assert comparison.json()["right"]["author"] == first.author
            response = client.post("/forward", json={"experiment_id": first.id, "text": "Отзыв"})
            assert response.status_code == 200
            assert response.json()["rating"] == 4
    finally:
        app.dependency_overrides.pop(get_model_predictor)
    original = repository.find_by_id("A2")
    assert original is not None
    assert original.evaluations == template.evaluations
    assert original.author == "chervovn04"
