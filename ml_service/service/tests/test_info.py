from collections.abc import Iterator

import pytest
from fastapi import status
from fastapi.testclient import TestClient

from service.main import app


@pytest.fixture
def client() -> Iterator[TestClient]:
    with TestClient(app) as test_client:
        yield test_client


def test_info_returns_catalog_description(client: TestClient) -> None:
    response = client.get("/info")

    assert response.status_code == status.HTTP_200_OK
    assert response.json() == {
        "name": "Каталог экспериментов",
        "description": "Результаты экспериментов по предсказанию оценки отзыва на Wildberries и Amazon",
        "parts": ["A"],
        "platforms": ["wb", "amazon"],
        "metrics": ["macro_f1", "mae", "accuracy", "f1"],
    }


def test_info_ignores_unknown_query_params(client: TestClient) -> None:
    response = client.get("/info", params={"extra": "", "other": "ignored"})

    assert response.status_code == status.HTTP_200_OK
    assert response.json() == client.get("/info").json()


def test_info_rejects_post(client: TestClient) -> None:
    response = client.post("/info")

    assert response.status_code == status.HTTP_405_METHOD_NOT_ALLOWED


def test_info_exposes_response_schema_in_openapi(client: TestClient) -> None:
    response = client.get("/openapi.json")

    assert response.status_code == status.HTTP_200_OK
    schema = response.json()["paths"]["/info"]["get"]["responses"]["200"]["content"]
    assert schema["application/json"]["schema"] == {"$ref": "#/components/schemas/InfoResponse"}
