import csv
import json
from collections.abc import Iterator
from itertools import count, islice

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from bd.import_experiments import SOURCE_CSV
from bd.models import Experiment
from service.db.dependencies import get_engine
from service.main import app


@pytest.fixture
def client() -> Iterator[TestClient]:
    with TestClient(app) as test_client:
        yield test_client


def test_experiment_detail_matches_csv_by_id_and_origin_id(client: TestClient) -> None:
    with SOURCE_CSV.open(encoding="utf-8", newline="") as stream:
        source = next(islice(csv.DictReader(stream), 1, 2))
    assert source["exp_id"] == "f02_word12"
    assert source["dataset"] == "wb"

    by_id = client.get("/experiments/A2")
    by_origin = client.get(
        "/experiments/f02_word12", params={"by": "origin_id", "platform": "wb"}
    )

    assert by_id.status_code == by_origin.status_code == 200
    expected = {
        "id": "A2",
        "origin_id": source["exp_id"],
        "platform": source["dataset"],
        "title": source["exp_id"],
        "description": source["note"].strip() or None,
        "training_config": {
            "model": json.loads(source["model"]),
            "features": json.loads(source["features"]),
            "imbalance": source["imbalance"],
            "filters": json.loads(source["filters"]),
            "decoding": source["decode"],
        },
        "dataset_version": "wb-v1",
        "status": "completed",
        "optional_parameters": None,
        "is_model_available": False,
        "author": "chervovn04",
        "available_splits": ["validation"],
    }
    assert by_id.json() == by_origin.json() == expected


def test_experiment_detail_returns_404_for_missing_public_id(client: TestClient) -> None:
    with Session(get_engine()) as session:
        existing_ids = set(session.scalars(select(Experiment.id)))
    missing_id = next(f"A{number}" for number in count(1) if f"A{number}" not in existing_ids)

    response = client.get(f"/experiments/{missing_id}")

    assert response.status_code == 404
    assert response.json()["detail"] == "Эксперимент не найден"
