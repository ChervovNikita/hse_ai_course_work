from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from bd.models import Experiment
from service.db.dependencies import get_engine
from service.main import app
from service.schemas import Platform


@pytest.fixture
def client() -> Iterator[TestClient]:
    with TestClient(app) as test_client:
        yield test_client


def read_catalog(platform: Platform | None = None) -> list[Experiment]:
    statement = select(Experiment)
    if platform is not None:
        statement = statement.where(Experiment.platform == platform)
    with Session(get_engine()) as session:
        rows = list(session.scalars(statement))
    return sorted(rows, key=lambda row: (len(row.id), row.id))


def test_experiments_returns_published_data_in_id_order(client: TestClient) -> None:
    expected = read_catalog()
    response = client.get("/experiments")

    assert response.status_code == 200
    body = response.json()
    assert (body["total"], body["limit"], body["offset"]) == (len(expected), 20, 0)
    assert [item["id"] for item in body["items"]] == [row.id for row in expected[:20]]
    for item, stored in zip(body["items"], expected):
        assert item["evaluations"] == stored.evaluations
        assert item["dataset_version"] == stored.dataset_version == f"{stored.platform}-v1"
        assert item["status"] == stored.status
        assert item["optional_parameters"] == stored.optional_parameters
        assert item["is_model_available"] == stored.is_model_available


@pytest.mark.parametrize("platform", ["wb", "amazon"])
def test_experiments_filters_and_paginates_in_postgres(
    client: TestClient, platform: Platform
) -> None:
    expected = read_catalog(platform)
    total = len(expected)
    page = client.get("/experiments", params={"platform": platform, "limit": 3, "offset": 2})
    empty_page = client.get("/experiments", params={"platform": platform, "offset": total})

    assert page.status_code == empty_page.status_code == 200
    body = page.json()
    assert (body["total"], body["limit"], body["offset"]) == (total, 3, 2)
    items = body["items"]
    assert all(item["platform"] == platform for item in items)
    assert [item["id"] for item in items] == [row.id for row in expected[2:5]]
    assert empty_page.json() == {"items": [], "total": total, "limit": 20, "offset": total}
