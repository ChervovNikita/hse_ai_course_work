from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from bd.import_experiments import SOURCE_CSV, load_experiments
from bd.models import Experiment
from service.db.dependencies import DatabaseUnavailable
from service.db.repository import get_experiment_lister
from service.main import app
from service.schemas import Platform


def make_experiment(experiment_id: str, platform: Platform) -> Experiment:
    return Experiment(
        id=experiment_id,
        origin_id=f"source_{experiment_id}",
        platform=platform,
        title=experiment_id,
        description=None,
        dataset_version=f"{platform}-v1",
        training_config={"model": {"name": "logreg", "C": 2.0}},
        evaluations=[
            {
                "split": "validation",
                "trained_on": "fit",
                "split_id": None,
                "metrics": [{"name": "f1", "value": 0.19, "class_label": 2}],
            }
        ],
        status="completed",
        is_model_available=False,
    )


class InMemoryLister:
    def __init__(self) -> None:
        self.experiments = [
            make_experiment("A1", "wb"),
            make_experiment("A10", "wb"),
            make_experiment("A2", "amazon"),
        ]
        self.unavailable = False

    def list_experiments(
        self, platform: Platform | None, limit: int, offset: int
    ) -> tuple[int, list[Experiment]]:
        if self.unavailable:
            raise DatabaseUnavailable
        matching = [exp for exp in self.experiments if platform is None or exp.platform == platform]
        matching.sort(key=lambda exp: int(exp.id[1:]))
        return len(matching), matching[offset : offset + limit]


@pytest.fixture
def lister() -> InMemoryLister:
    return InMemoryLister()


@pytest.fixture
def client(lister: InMemoryLister) -> Iterator[TestClient]:
    app.dependency_overrides[get_experiment_lister] = lambda: lister
    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        app.dependency_overrides.pop(get_experiment_lister)


def test_experiments_returns_all_fields_and_default_page(
    client: TestClient, lister: InMemoryLister
) -> None:
    lister.experiments[0].status = "failed"
    lister.experiments[0].dataset_version = None
    lister.experiments[0].optional_parameters = {"has_title": "Есть ли заголовок"}
    lister.experiments[0].is_model_available = True
    response = client.get("/experiments", params={"extra": ""})

    assert response.status_code == 200
    body = response.json()
    assert (body["total"], body["limit"], body["offset"]) == (3, 20, 0)
    assert [item["id"] for item in body["items"]] == ["A1", "A2", "A10"]
    assert body["items"][0] == {
        "id": "A1",
        "origin_id": "source_A1",
        "platform": "wb",
        "title": "A1",
        "description": None,
        "training_config": {"model": {"name": "logreg", "C": 2.0}},
        "evaluations": [
            {
                "split": "validation",
                "trained_on": "fit",
                "split_id": None,
                "metrics": [{"name": "f1", "value": 0.19, "class_label": 2}],
            }
        ],
        "dataset_version": None,
        "status": "failed",
        "optional_parameters": {"has_title": "Есть ли заголовок"},
        "is_model_available": True,
        "author": None,
    }
    assert body["items"][1]["optional_parameters"] is None
    assert body["items"][1]["is_model_available"] is False
    assert body["items"][1]["dataset_version"] == "amazon-v1"


def test_part_a_import_records_both_dataset_versions() -> None:
    experiments = load_experiments(SOURCE_CSV)
    assert len(experiments) == 140
    assert {(row["platform"], row["dataset_version"]) for row in experiments} == {
        ("wb", "wb-v1"),
        ("amazon", "amazon-v1"),
    }


def test_experiments_filters_before_pagination(client: TestClient) -> None:
    response = client.get("/experiments", params={"platform": "wb", "offset": 1, "limit": 1})

    assert response.status_code == 200
    body = response.json()
    assert (body["total"], body["limit"], body["offset"]) == (2, 1, 1)
    assert [item["id"] for item in body["items"]] == ["A10"]


def test_experiments_returns_empty_page_after_end(client: TestClient) -> None:
    response = client.get("/experiments", params={"offset": 3})

    assert response.status_code == 200
    assert response.json() == {"items": [], "total": 3, "limit": 20, "offset": 3}


@pytest.mark.parametrize(
    "params",
    [
        {"platform": "unknown"},
        {"platform": ""},
        {"limit": 0},
        {"limit": 101},
        {"limit": ""},
        {"offset": -1},
        {"offset": "1.5"},
    ],
)
def test_experiments_returns_422_for_invalid_parameters(
    client: TestClient, params: dict[str, int | str]
) -> None:
    response = client.get("/experiments", params=params)

    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["query", next(iter(params))]


def test_experiments_returns_503_when_database_is_unavailable(
    client: TestClient, lister: InMemoryLister
) -> None:
    lister.unavailable = True

    response = client.get("/experiments")

    assert response.status_code == 503
    assert response.json()["detail"] == "База данных каталога недоступна или её схема не готова"


def test_experiments_returns_405_for_delete(client: TestClient) -> None:
    assert client.delete("/experiments").status_code == 405
