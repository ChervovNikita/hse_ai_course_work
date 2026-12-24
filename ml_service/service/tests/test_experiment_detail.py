from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from bd.models import Experiment
from service.db.dependencies import DatabaseUnavailable
from service.db.repository import get_experiment_reader
from service.main import app
from service.schemas import Platform


def make_experiment(experiment_id: str, platform: Platform) -> Experiment:
    return Experiment(
        id=experiment_id,
        origin_id="f02_word12",
        platform=platform,
        title="Бейзлайн",
        description=None,
        dataset_version=f"{platform}-v1",
        status="completed",
        is_model_available=False,
        training_config={"model": {"name": "logreg", "C": 2.0}},
        evaluations=[{"split": "validation", "metrics": [{"name": "macro_f1", "value": 0.457}]}],
    )


class InMemoryReader:
    def __init__(self) -> None:
        self.experiments = [make_experiment("A1", "wb"), make_experiment("A2", "amazon")]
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


def test_detail_returns_json_for_public_id(client: TestClient) -> None:
    response = client.get("/experiments/A1")

    assert response.status_code == 200
    assert response.json() == {
        "id": "A1",
        "origin_id": "f02_word12",
        "platform": "wb",
        "title": "Бейзлайн",
        "description": None,
        "training_config": {"model": {"name": "logreg", "C": 2.0}},
        "dataset_version": "wb-v1",
        "status": "completed",
        "optional_parameters": None,
        "is_model_available": False,
        "author": None,
        "available_splits": ["validation"],
    }


def test_detail_searches_origin_id_with_platform(
    client: TestClient, reader: InMemoryReader
) -> None:
    reader.experiments[1].evaluations = []

    response = client.get(
        "/experiments/f02_word12", params={"by": "origin_id", "platform": "amazon", "extra": ""}
    )

    assert response.status_code == 200
    assert response.json()["id"] == "A2"
    assert response.json()["platform"] == "amazon"
    assert response.json()["dataset_version"] == "amazon-v1"
    assert response.json()["available_splits"] == []


def test_detail_returns_saved_status(client: TestClient, reader: InMemoryReader) -> None:
    reader.experiments[0].status = "stopped"

    response = client.get("/experiments/A1")

    assert response.status_code == 200
    assert response.json()["status"] == "stopped"


def test_detail_returns_model_metadata(client: TestClient, reader: InMemoryReader) -> None:
    reader.experiments[0].optional_parameters = {"category": "Категория товара"}
    reader.experiments[0].is_model_available = True

    response = client.get("/experiments/A1")

    assert response.status_code == 200
    assert response.json()["optional_parameters"] == {"category": "Категория товара"}
    assert response.json()["is_model_available"] is True


def test_detail_returns_404_for_missing_public_id(client: TestClient) -> None:
    response = client.get("/experiments/A999")

    assert response.status_code == 404
    assert response.json()["detail"] == "Эксперимент не найден"


def test_detail_returns_409_for_ambiguous_origin_id(
    client: TestClient, reader: InMemoryReader
) -> None:
    reader.experiments.append(make_experiment("A3", "wb"))

    response = client.get("/experiments/f02_word12", params={"by": "origin_id", "platform": "wb"})

    assert response.status_code == 409
    assert "несколько" in response.json()["detail"]


@pytest.mark.parametrize(
    ("url", "params", "location"),
    [
        ("/experiments/A01", {}, ["path", "id"]),
        ("/experiments/f02_word12", {"by": "origin_id"}, ["query", "platform"]),
    ],
)
def test_detail_returns_422_for_invalid_lookup(
    client: TestClient, url: str, params: dict[str, str], location: list[str]
) -> None:
    response = client.get(url, params=params)

    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == location


def test_detail_returns_503_when_database_is_unavailable(
    client: TestClient, reader: InMemoryReader
) -> None:
    reader.unavailable = True

    response = client.get("/experiments/A1")

    assert response.status_code == 503
    assert "недоступна" in response.json()["detail"]


def test_detail_returns_405_for_post(client: TestClient) -> None:
    response = client.post("/experiments/A1")

    assert response.status_code == 405
