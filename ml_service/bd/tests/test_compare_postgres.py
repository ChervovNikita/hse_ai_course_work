from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from bd.models import Experiment
from service.db.dependencies import get_engine
from service.main import app


def test_compare_returns_full_postgres_rows_and_selected_differences() -> None:
    with Session(get_engine()) as session:
        left, right = session.scalars(select(Experiment).order_by(Experiment.id).limit(2)).all()

    with TestClient(app) as client:
        response = client.get(
            "/models/compare",
            params={
                "left_experiment_id": left.id,
                "right_experiment_id": right.id,
                "split": "validation",
            },
        )

    assert response.status_code == 200
    body = response.json()
    for key, stored in (("left", left), ("right", right)):
        assert body[key]["id"] == stored.id
        assert body[key]["origin_id"] == stored.origin_id
        assert body[key]["status"] == stored.status
        assert body[key]["optional_parameters"] == stored.optional_parameters
        assert body[key]["is_model_available"] == stored.is_model_available
        assert body[key]["evaluations"] == stored.evaluations
    diff_paths = {row["path"] for row in body["differences"]}
    assert "id" in diff_paths
    assert all(
        path.startswith("evaluations.validation")
        for path in diff_paths
        if path.startswith("evaluations.")
    )
