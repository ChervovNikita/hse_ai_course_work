from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from bd.models import Experiment
from service.db.dependencies import DatabaseUnavailable
from service.db.repository import get_experiment_reader
from service.main import app
from service.schemas import Platform


def make_experiment(
    experiment_id: str, platform: Platform, *, has_test: bool = False
) -> Experiment:
    evaluations: list[dict[str, object]] = [
        {
            "split": "validation",
            "trained_on": "fit",
            "split_id": None,
            "metrics": [{"name": "f1", "value": 0.19, "class_label": 2}],
        },
    ]
    if has_test:
        evaluations.append(
            {"split": "train", "trained_on": "train", "metrics": [{"name": "macro_f1", "value": 0.6}]}
        )
        evaluations.append(
            {
                "split": "test",
                "trained_on": "train",
                "split_id": "test-v1",
                "metrics": [{"name": "macro_f1", "value": 0.48}],
            }
        )
    return Experiment(id=experiment_id, origin_id="same-source", platform=platform, evaluations=evaluations)


class InMemoryReader:
    def __init__(self) -> None:
        self.experiments = [make_experiment("A1", "wb", has_test=True), make_experiment("A2", "amazon")]
        self.unavailable = False

    def find_by_id(self, experiment_id: str) -> Experiment | None:
        if self.unavailable:
            raise DatabaseUnavailable
        return next((row for row in self.experiments if row.id == experiment_id), None)

    def find_by_origin(self, origin_id: str, platform: Platform) -> list[Experiment]:
        if self.unavailable:
            raise DatabaseUnavailable
        return [
            row for row in self.experiments if row.origin_id == origin_id and row.platform == platform
        ]


@pytest.fixture
def reader() -> InMemoryReader:
    return InMemoryReader()


@pytest.fixture
def client(reader: InMemoryReader) -> Iterator[TestClient]:
    app.dependency_overrides[get_experiment_reader] = lambda: reader
    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        app.dependency_overrides.pop(get_experiment_reader)


def test_metrics_returns_saved_evaluations_by_default(
    client: TestClient, reader: InMemoryReader
) -> None:
    response = client.get("/experiments/A1/metrics", params={"extra": ""})

    assert response.status_code == 200
    assert response.json() == {
        "id": "A1",
        "origin_id": "same-source",
        "platform": "wb",
        "evaluations": reader.experiments[0].evaluations,
    }


@pytest.mark.parametrize(
    ("split", "expected"),
    [
        ("train", ["train"]),
        ("validation", ["validation"]),
        ("test", ["test"]),
        ("all", ["validation", "train", "test"]),
    ],
)
def test_metrics_selects_requested_split(client: TestClient, split: str, expected: list[str]) -> None:
    response = client.get("/experiments/A1/metrics", params={"split": split})

    assert response.status_code == 200
    assert [evaluation["split"] for evaluation in response.json()["evaluations"]] == expected


def test_metrics_finds_origin_id_on_selected_platform(client: TestClient) -> None:
    response = client.get(
        "/experiments/same-source/metrics", params={"by": "origin_id", "platform": "amazon"}
    )

    assert response.status_code == 200
    assert response.json()["id"] == "A2"


def test_metrics_returns_empty_evaluations_without_substitution(client: TestClient) -> None:
    response = client.get("/experiments/A2/metrics", params={"split": "test"})

    assert response.status_code == 200
    assert response.json()["evaluations"] == []


def test_metrics_returns_404_for_missing_experiment(client: TestClient) -> None:
    response = client.get("/experiments/A3/metrics")

    assert response.status_code == 404


def test_metrics_returns_405_for_post(client: TestClient) -> None:
    assert client.post("/experiments/A1/metrics").status_code == 405


def test_metrics_returns_409_when_origin_id_matches_multiple_rows(
    client: TestClient, reader: InMemoryReader
) -> None:
    reader.experiments.append(make_experiment("A3", "wb"))

    response = client.get(
        "/experiments/same-source/metrics", params={"by": "origin_id", "platform": "wb"}
    )

    assert response.status_code == 409


@pytest.mark.parametrize(
    ("key", "params", "location"),
    [
        ("A1", {"split": ""}, ["query", "split"]),
        ("A1", {"split": "unknown"}, ["query", "split"]),
        ("A01", {}, ["path", "id"]),
        ("A1", {"by": "other"}, ["query", "by"]),
        ("same-source", {"by": "origin_id"}, ["query", "platform"]),
        ("same-source", {"by": "origin_id", "platform": "other"}, ["query", "platform"]),
    ],
)
def test_metrics_returns_422_for_invalid_parameters(
    client: TestClient, key: str, params: dict[str, str], location: list[str]
) -> None:
    response = client.get(f"/experiments/{key}/metrics", params=params)

    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == location


def test_metrics_returns_503_when_database_is_unavailable(
    client: TestClient, reader: InMemoryReader
) -> None:
    reader.unavailable = True

    response = client.get("/experiments/A1/metrics")

    assert response.status_code == 503
