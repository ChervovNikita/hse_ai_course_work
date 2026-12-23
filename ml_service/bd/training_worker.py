"""Run Part A training jobs from PostgreSQL; run separately from the API."""

import argparse
import json
import logging
import math
import os
import subprocess
import tempfile
import time
from collections.abc import Mapping
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from bd.experiment_training import TrainingFailed, process_next_training_job
from bd.models import Experiment
from bd.settings import database_url

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TRAIN_PYTHON = ROOT / ".venv" / "bin" / "python"
DEFAULT_MODEL_DIR = ROOT / "ml_service" / "models"
LOGGER = logging.getLogger(__name__)


def build_evaluations(values: Mapping[str, object]) -> list[dict[str, object]]:
    metrics: list[dict[str, object]] = []
    for key in ("macro_f1", "mae", "accuracy", *(f"f1_{i}" for i in range(1, 6))):
        value = values.get(key)
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
            raise ValueError(f"Missing or invalid validation metric: {key}")
        if key.startswith("f1_"):
            metrics.append({"name": "f1", "value": value, "class_label": int(key[-1])})
        else:
            metrics.append({"name": key, "value": value})
    return [{"split": "validation", "trained_on": "fit", "split_id": None, "metrics": metrics}]


def train_experiment(experiment: Experiment, python: Path, model_dir: Path) -> list[dict[str, object]]:
    output = model_dir / "part_a"
    request = {
        "id": experiment.id,
        "origin_id": experiment.origin_id,
        "platform": experiment.platform,
        "training_config": experiment.training_config,
    }
    try:
        output.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=f".{experiment.id}-", dir=output) as workspace:
            staged = Path(workspace)
            subprocess.run(
                [str(python), "-m", "ml_service.utils.train_service_experiment", str(staged)],
                input=json.dumps(request),
                text=True,
                cwd=ROOT,
                check=True,
            )
            metrics = json.loads((staged / "metrics.json").read_text(encoding="utf-8"))
            if not isinstance(metrics, dict):
                raise TypeError("Trainer did not return a metrics object")
            evaluations = build_evaluations(metrics)
            artifact = staged / f"{experiment.id}.joblib"
            if not artifact.is_file() or artifact.stat().st_size == 0:
                raise ValueError("Trainer did not produce an artifact")
            artifact.replace(output / artifact.name)
    except (OSError, TypeError, ValueError, subprocess.SubprocessError) as error:
        LOGGER.exception("Training failed for %s", experiment.id)
        raise TrainingFailed(experiment.id) from error
    return evaluations


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true", help="Process at most one available job and exit")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    python = Path(os.getenv("ML_TRAIN_PYTHON") or DEFAULT_TRAIN_PYTHON).absolute()
    model_dir = Path(os.getenv("ML_MODEL_DIR") or DEFAULT_MODEL_DIR).absolute()
    if not python.is_file() or not os.access(python, os.X_OK):
        parser.error("ML_TRAIN_PYTHON must point to an executable Python interpreter")
    engine = create_engine(database_url(), pool_pre_ping=True)
    try:
        while True:
            with Session(engine) as session, session.begin():
                processed = process_next_training_job(
                    session, lambda experiment: train_experiment(experiment, python, model_dir)
                )
            if args.once:
                return
            if not processed:
                time.sleep(2)
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
