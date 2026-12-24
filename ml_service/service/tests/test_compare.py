from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from bd.models import Experiment
from service.db.dependencies import DatabaseUnavailable
from service.db.repository import get_experiment_reader
from service.main import app
from service.schemas import Platform

COMPARISON_URL = "/models/compare"


class CompareReader:
    def __init__(self) -> None:
        self.unavailable = False
        self.experiments = {
            "A1": Experiment(
                id="A1",
                origin_id="first",
                platform="wb",
                dataset_version="wb-v1",
                title="Первый",
                description=None,
                status="completed",
                is_model_available=False,
                training_config={"model": {"name": "logreg", "C": 1.0}},
                evaluations=[
                    {
                        "split": "validation",
                        "trained_on": "fit",
                        "split_id": None,
                        "metrics": [
                            {"name": "f1", "class_label": 2, "value": 0.19},
                            {"name": "macro_f1", "value": 0.48},
                        ],
                    }
                ],
            ),
            "A2": Experiment(
                id="A2",
                origin_id="second",
                platform="amazon",
                dataset_version="amazon-v1",
                title="Второй",
                description=None,
                status="completed",
                is_model_available=True,
                optional_parameters={"category": "Категория товара"},
                training_config={"model": {"name": "logreg", "C": 2.0}},
                evaluations=[
                    {
                        "split": "validation",
                        "trained_on": "fit",
                        "split_id": None,
                        "metrics": [
                            {"name": "mae", "value": None},
                            {"name": "f1", "class_label": 2, "value": 0.19},
                        ],
                    }
                ],
            ),
        }

    def find_by_id(self, experiment_id: str) -> Experiment | None:
        if self.unavailable:
            raise DatabaseUnavailable
        return self.experiments.get(experiment_id)

    def find_by_origin(self, origin_id: str, platform: Platform) -> list[Experiment]:
        return []


@pytest.fixture
def reader() -> CompareReader:
    return CompareReader()


@pytest.fixture
def client(reader: CompareReader) -> Iterator[TestClient]:
    app.dependency_overrides[get_experiment_reader] = lambda: reader
    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        app.dependency_overrides.pop(get_experiment_reader)


def test_compare_returns_full_records_and_differences(client: TestClient) -> None:
    response = client.get(
        COMPARISON_URL, params={"left_experiment_id": "A1", "right_experiment_id": "A2"}
    )

    assert response.status_code == 200
    body = response.json()
    assert body["split"] == "all"
    assert body["left"]["id"] == "A1"
    assert body["right"]["id"] == "A2"
    assert body["left"]["dataset_version"] == "wb-v1"
    assert body["right"]["dataset_version"] == "amazon-v1"
    assert body["left"]["optional_parameters"] is None
    assert body["right"]["optional_parameters"] == {"category": "Категория товара"}
    assert body["left"]["is_model_available"] is False
    assert body["right"]["is_model_available"] is True
    assert body["right"]["evaluations"][0]["metrics"][0] == {"name": "mae", "value": None}
    differences = {row["path"]: row for row in body["differences"]}
    assert differences["platform"]["reason"] == "different"
    assert differences["optional_parameters"]["reason"] == "unknown"
    assert differences["is_model_available"]["reason"] == "different"
    assert differences["training_config.model.C"]["right"]["value"] == 2.0
    assert differences["dataset_version"] == {
        "path": "dataset_version",
        "reason": "different",
        "left": {"state": "value", "value": "wb-v1"},
        "right": {"state": "value", "value": "amazon-v1"},
    }
    assert differences["evaluations.validation[0].split_id"]["reason"] == "unknown"
    assert differences["evaluations.validation[0].metrics.macro_f1"]["right"]["state"] == "missing"
    assert differences["evaluations.validation[0].metrics.mae"]["right"]["value"]["value"] is None
    assert differences["evaluations.train"]["reason"] == "missing"
    assert not any(path.startswith("evaluations.validation[0].metrics.f1[2]") for path in differences)


def test_compare_marks_null_metric_value_as_unknown(
    client: TestClient, reader: CompareReader
) -> None:
    reader.experiments["A1"].evaluations[0]["metrics"] = [{"name": "mae", "value": 0.3}]

    response = client.get(
        COMPARISON_URL,
        params={"left_experiment_id": "A1", "right_experiment_id": "A2", "split": "validation"},
    )

    assert response.status_code == 200
    differences = {row["path"]: row for row in response.json()["differences"]}
    assert differences["evaluations.validation[0].metrics.mae.value"] == {
        "path": "evaluations.validation[0].metrics.mae.value",
        "reason": "unknown",
        "left": {"state": "value", "value": 0.3},
        "right": {"state": "null", "value": None},
    }


def test_compare_filters_only_evaluation_differences(client: TestClient) -> None:
    response = client.get(
        COMPARISON_URL,
        params={"left_experiment_id": "A1", "right_experiment_id": "A2", "split": "train"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["left"]["evaluations"][0]["split"] == "validation"
    assert body["right"]["evaluations"][0]["split"] == "validation"
    assert [row["path"] for row in body["differences"] if row["path"].startswith("evaluations.")] == [
        "evaluations.train"
    ]


def test_compare_returns_400_for_same_existing_id(client: TestClient) -> None:
    response = client.get(
        COMPARISON_URL, params={"left_experiment_id": "A1", "right_experiment_id": "A1"}
    )
    assert response.status_code == 400


def test_compare_returns_404_for_missing_id(client: TestClient) -> None:
    response = client.get(
        COMPARISON_URL, params={"left_experiment_id": "A1", "right_experiment_id": "A3"}
    )
    assert response.status_code == 404


def test_compare_returns_405_for_post(client: TestClient) -> None:
    assert client.post(COMPARISON_URL).status_code == 405


@pytest.mark.parametrize(
    ("params", "field"),
    [
        ({"left_experiment_id": "A1"}, "right_experiment_id"),
        ({"left_experiment_id": "A0", "right_experiment_id": "A2"}, "left_experiment_id"),
        ({"left_experiment_id": "A1", "right_experiment_id": "A2", "split": ""}, "split"),
    ],
)
def test_compare_returns_422_for_invalid_parameters(
    client: TestClient, params: dict[str, str], field: str
) -> None:
    response = client.get(COMPARISON_URL, params=params)
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["query", field]


def test_compare_returns_503_when_database_is_unavailable(
    client: TestClient, reader: CompareReader
) -> None:
    reader.unavailable = True
    response = client.get(
        COMPARISON_URL, params={"left_experiment_id": "A1", "right_experiment_id": "A2"}
    )
    assert response.status_code == 503
