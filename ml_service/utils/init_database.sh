#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
python=.venv/bin/python

if [[ ! -x "$python" ]]; then
    printf 'Create ml_service/.venv and install dependencies first (see ml_service/DEPLOYMENT.md).\n' >&2
    exit 1
fi

export POSTGRES_PASSWORD_FILE="${POSTGRES_PASSWORD_FILE:-$HOME/.config/hse-ml-service/postgres_password}"
if [[ "$POSTGRES_PASSWORD_FILE" != /* || ! -f "$POSTGRES_PASSWORD_FILE" || ! -r "$POSTGRES_PASSWORD_FILE" || ! -s "$POSTGRES_PASSWORD_FILE" ]]; then
    printf 'Prepare a password file with ml_service/utils/prepare_secrets.py (see ml_service/DEPLOYMENT.md).\n' >&2
    exit 1
fi

docker compose -f bd/compose.yaml up -d --wait --wait-timeout 60
"$python" -m alembic -c bd/alembic.ini upgrade head
"$python" -m bd.import_experiments
PYTHONPATH="..${PYTHONPATH:+:$PYTHONPATH}" "$python" -m bd.import_part_b
