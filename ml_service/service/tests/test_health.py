from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from service.db.repository import HealthState, get_health_check
from service.main import app


@pytest.fixture
def health_state(request: pytest.FixtureRequest) -> HealthState:
    state: HealthState = getattr(request, "param", "ready")
    return state


@pytest.fixture
def client(health_state: HealthState) -> Iterator[TestClient]:
    app.dependency_overrides[get_health_check] = lambda: lambda: health_state
    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        app.dependency_overrides.pop(get_health_check)


def test_health_returns_ready_without_parameters_or_with_extra_query(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ready"}

    response = client.get("/health", params={"extra": ""})

    assert response.status_code == 200
    assert response.json() == {"status": "ready"}


@pytest.mark.parametrize("health_state", ["database_unavailable", "schema_not_ready"], indirect=True)
def test_health_returns_503_with_reason(client: TestClient, health_state: HealthState) -> None:
    response = client.get("/health")

    assert response.status_code == 503
    assert response.json() == {"status": "not_ready", "reason": health_state}


def test_health_returns_405_for_post(client: TestClient) -> None:
    assert client.post("/health").status_code == 405
