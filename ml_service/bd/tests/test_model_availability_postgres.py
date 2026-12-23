import os
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from bd.model_availability import mark_model_available
from bd.models import Experiment
from service.db.dependencies import get_engine
from service.main import app


def test_availability_is_published_and_preserved_on_reimport(tmp_path: Path) -> None:
    if not os.getenv("ML_DB_TEST_PROJECT", "").startswith("ml-service-db-check-"):
        pytest.skip("Run this write test only through the temporary database script")

    with Session(get_engine()) as session:
        experiment_id = session.scalars(
            select(Experiment.id).where(Experiment.is_model_available.is_(False)).limit(1)
        ).one()
    artifact = tmp_path / f"{experiment_id}.joblib"
    artifact.write_bytes(b"test artifact")

    assert mark_model_available(experiment_id, artifact)
    assert mark_model_available(experiment_id, artifact)
    subprocess.run(
        [sys.executable, "-m", "bd.import_experiments"],
        cwd=Path(__file__).resolve().parents[2],
        check=True,
    )

    with TestClient(app) as client:
        response = client.get(f"/experiments/{experiment_id}")

    assert response.status_code == 200
    assert response.json()["is_model_available"] is True
