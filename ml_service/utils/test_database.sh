#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
python=.venv/bin/python
if [[ ! -x "$python" ]]; then
    printf 'Create ml_service/.venv and install dependencies first (see ml_service/TESTING.md).\n' >&2
    exit 1
fi

project="ml-service-db-check-$("$python" -c 'from uuid import uuid4; print(uuid4().hex)')"
compose=(docker compose --project-name "$project" -f bd/compose.yaml)

export POSTGRES_HOST=127.0.0.1
export POSTGRES_DB=ml_service_check
export POSTGRES_USER=ml_service_check
# Leave the published port empty so Docker assigns an available localhost port.
export POSTGRES_PORT=""

umask 077
secret_dir="$(mktemp -d)"
export POSTGRES_PASSWORD_FILE="$secret_dir/postgres_password"
compose_attempted=0

cleanup() {
    local status=$?
    if [[ $compose_attempted -eq 1 ]] && ! "${compose[@]}" down --volumes; then
        printf 'Could not clean up Compose project %s\n' "$project" >&2
        if [[ $status -eq 0 ]]; then
            status=1
        fi
    fi
    if ! rm -f -- "$POSTGRES_PASSWORD_FILE" || ! rmdir -- "$secret_dir"; then
        printf 'Could not remove temporary secret directory %s\n' "$secret_dir" >&2
        if [[ $status -eq 0 ]]; then
            status=1
        fi
    fi
    exit "$status"
}
trap cleanup EXIT

"$python" -c 'from secrets import token_urlsafe; print(token_urlsafe(24))' > "$POSTGRES_PASSWORD_FILE"
compose_attempted=1
"${compose[@]}" up -d --wait --wait-timeout 60
address="$("${compose[@]}" port db 5432)"
if [[ ! "$address" =~ ^127\.0\.0\.1:([1-9][0-9]*)$ ]]; then
    printf 'Unexpected address for the test PostgreSQL: %s\n' "$address" >&2
    exit 1
fi
export POSTGRES_PORT="${BASH_REMATCH[1]}"

POSTGRES_HEALTH_STAGE=before_migration "$python" -m pytest bd/tests/test_health_postgres.py
"$python" -m alembic -c bd/alembic.ini upgrade head
POSTGRES_HEALTH_STAGE=after_migration "$python" -m pytest bd/tests/test_health_postgres.py
"$python" -m bd.import_experiments

"$python" - <<'PY'
import csv
import json
from itertools import islice

from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import Session

from bd.import_experiments import SOURCE_CSV, load_experiments
from bd.models import Experiment
from bd.settings import database_url

engine = create_engine(database_url())
expected_ids = {experiment["id"] for experiment in load_experiments(SOURCE_CSV)}
with Session(engine) as session:
    stored = dict(session.execute(select(Experiment.id, Experiment.status)).all())
    missing = expected_ids - stored.keys()
    if not expected_ids or missing:
        raise SystemExit(f"Expected {len(expected_ids)} CSV experiments; missing {len(missing)}")
    if any(stored[experiment_id] != "completed" for experiment_id in expected_ids):
        raise SystemExit("Expected all imported CSV experiments to be completed")
    configured = session.scalars(
        select(Experiment.id)
        .where(Experiment.id.in_(expected_ids), Experiment.optional_parameters.is_not(None))
        .limit(1)
    ).first()
    if configured is not None:
        raise SystemExit("Expected SQL NULL in optional_parameters for imported CSV experiments")
    available = session.scalars(
        select(Experiment.id)
        .where(Experiment.id.in_(expected_ids), Experiment.is_model_available.is_(True))
        .limit(1)
    ).first()
    if available is not None:
        raise SystemExit("Expected newly imported experiments to have is_model_available=false")
    authors = dict(session.execute(select(Experiment.id, Experiment.author)).all())
    if any(authors[experiment_id] != "chervovn04" for experiment_id in expected_ids):
        raise SystemExit("Expected author=chervovn04 for all 140 Part A rows")
    snapshot_versions = session.execute(
        select(Experiment.platform, Experiment.dataset_version).where(Experiment.id.in_(expected_ids))
    ).all()
    if any(version != f"{platform}-v1" for platform, version in snapshot_versions):
        raise SystemExit("Expected all Part A records to have their platform's fixed dataset version")

    sample = session.scalars(
        select(Experiment)
        .where(Experiment.id.in_(expected_ids))
        .order_by(func.random())
        .limit(1)
    ).one()
    index = int(sample.id[1:]) - 1
    with SOURCE_CSV.open(encoding="utf-8", newline="") as stream:
        source = next(islice(csv.DictReader(stream), index, index + 1))

    expected_config = {
        "model": json.loads(source["model"]),
        "features": json.loads(source["features"]),
        "imbalance": source["imbalance"],
        "filters": json.loads(source["filters"]),
        "decoding": source["decode"],
    }
    expected_metrics = {
        (name, None): float(source[name])
        for name in ("macro_f1", "mae", "accuracy")
        if source[name]
    }
    for label in range(1, 6):
        if source[f"f1_{label}"]:
            expected_metrics[("f1", label)] = float(source[f"f1_{label}"])

    fields = {
        "origin_id": source["exp_id"].strip(),
        "platform": source["dataset"],
        "title": source["exp_id"].strip(),
        "description": source["note"].strip() or None,
        "status": "completed",
        "training_config": expected_config,
    }
    for field, expected in fields.items():
        actual = getattr(sample, field)
        if (field != "description" and not actual) or actual != expected:
            raise SystemExit(f"{sample.id}: invalid or missing field {field}")

    if len(sample.evaluations) != 1:
        raise SystemExit(f"{sample.id}: expected one validation evaluation")
    evaluation = sample.evaluations[0]
    if evaluation.get("split") != "validation" or evaluation.get("trained_on") != "fit":
        raise SystemExit(f"{sample.id}: unexpected evaluation split")
    metrics = evaluation.get("metrics") or []
    actual_metrics = {(metric["name"], metric.get("class_label")): metric["value"] for metric in metrics}
    if not metrics or len(metrics) != len(expected_metrics) or actual_metrics != expected_metrics:
        raise SystemExit(f"{sample.id}: metrics are missing or differ from the CSV")
    print(f"OK: {len(stored)} rows in PostgreSQL; all {len(expected_ids)} CSV experiments present.")
    print(f"Random imported row {sample.id} ({sample.origin_id}) matches the CSV.")
PY

"$python" -m pytest \
    bd/tests/test_experiment_detail_postgres.py \
    bd/tests/test_experiments_postgres.py \
    bd/tests/test_experiment_metrics_postgres.py \
    bd/tests/test_compare_postgres.py
ML_DB_TEST_PROJECT="$project" "$python" -m pytest bd/tests/test_model_availability_postgres.py
ML_DB_TEST_PROJECT="$project" "$python" -m pytest bd/tests/test_training_postgres.py
ML_DB_TEST_PROJECT="$project" "$python" -m pytest bd/tests/test_auth_users_postgres.py
