import os

from fastapi.testclient import TestClient

from service.main import app


def test_health_reports_database_schema_readiness() -> None:
    expected = {
        "before_migration": (503, {"status": "not_ready", "reason": "schema_not_ready"}),
        "after_migration": (200, {"status": "ready"}),
    }
    status_code, body = expected[os.environ["POSTGRES_HEALTH_STAGE"]]

    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == status_code
    assert response.json() == body
