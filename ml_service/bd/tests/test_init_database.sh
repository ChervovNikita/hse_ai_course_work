#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
python=.venv/bin/python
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

from bd.import_experiments import SOURCE_CSV
from bd.models import Experiment
from bd.settings import database_url

engine = create_engine(database_url())
with Session(engine) as session:
    count = session.scalar(select(func.count()).select_from(Experiment))
    if count != 140:
        raise SystemExit(f"Expected 140 experiments, found {count}")
    completed = session.scalar(
        select(func.count()).select_from(Experiment).where(Experiment.status == "completed")
    )
    if completed != count:
        raise SystemExit(f"Expected all {count} imported experiments to be completed, found {completed}")

    sample = session.scalars(select(Experiment).order_by(func.random()).limit(1)).one()
    prefix, number = sample.id[:1], sample.id[1:]
    if prefix != "A" or not number.isdecimal() or not 1 <= int(number) <= 140:
        raise SystemExit(f"Unexpected experiment ID: {sample.id}")
    index = int(number) - 1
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
    print(f"OK: {count} experiments; random row {sample.id} ({sample.origin_id}) matches the CSV.")
PY

"$python" -m pytest bd/tests/test_experiment_detail_postgres.py
