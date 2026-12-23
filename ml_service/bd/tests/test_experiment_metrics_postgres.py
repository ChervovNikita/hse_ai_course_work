from collections import Counter

from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from bd.models import Experiment
from service.db.dependencies import get_engine
from service.main import app


def test_metrics_matches_stored_evaluations_on_both_lookup_modes() -> None:
    with Session(get_engine()) as session:
        experiments = list(session.scalars(select(Experiment)))
    origins = Counter((row.platform, row.origin_id) for row in experiments)
    sample = next(
        row
        for row in experiments
        if row.id.startswith("A") and row.evaluations and origins[(row.platform, row.origin_id)] == 1
    )
    expected = {
        "id": sample.id,
        "origin_id": sample.origin_id,
        "platform": sample.platform,
        "evaluations": sample.evaluations,
    }
    url = f"/experiments/{sample.id}/metrics"

    with TestClient(app) as client:
        all_metrics = client.get(url)
        by_origin = client.get(
            f"/experiments/{sample.origin_id}/metrics",
            params={"by": "origin_id", "platform": sample.platform},
        )

        assert all_metrics.status_code == by_origin.status_code == 200
        assert all_metrics.json() == by_origin.json() == expected

        for query_split, saved_split in (("train", "validation"), ("test", "test")):
            response = client.get(url, params={"split": query_split})
            selected = [row for row in sample.evaluations if row["split"] == saved_split]

            assert response.status_code == 200
            assert response.json() == {**expected, "evaluations": selected}
