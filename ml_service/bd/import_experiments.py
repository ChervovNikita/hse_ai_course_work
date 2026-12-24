import argparse
import csv
import json
from collections import Counter
from itertools import islice
from pathlib import Path
from typing import cast

from sqlalchemy import Table, create_engine
from sqlalchemy.dialects.postgresql import insert

from bd.dataset_versions import PART_A_DATASET_VERSIONS
from bd.models import Experiment
from bd.settings import database_url

SOURCE_CSV = Path(__file__).resolve().parents[2] / "experiments" / "part_a" / "results.csv"
PLATFORM_COUNTS = {"wb": 71, "amazon": 69}
ROW_COUNT = sum(PLATFORM_COUNTS.values())
GROUPS = {"features", "models", "imbalance", "data", "decoding", "selection", "combo"}


def parse_experiment(number: int, row: dict[str, str]) -> dict[str, object]:
    platform = row["dataset"]
    if row["group"] not in GROUPS or platform not in PLATFORM_COUNTS:
        raise ValueError(f"A{number}: unexpected group or platform in the first {ROW_COUNT} rows")
    origin_id = row["exp_id"].strip()
    if not origin_id:
        raise ValueError(f"A{number}: missing exp_id")

    metrics: list[dict[str, object]] = [
        {"name": name, "value": float(row[name])}
        for name in ("macro_f1", "mae", "accuracy")
        if row[name]
    ]
    for label in range(1, 6):
        value = row[f"f1_{label}"]
        if value:
            metrics.append({"name": "f1", "value": float(value), "class_label": label})

    return {
        "id": f"A{number}",
        "origin_id": origin_id,
        "platform": platform,
        "dataset_version": PART_A_DATASET_VERSIONS[platform],
        "title": origin_id,
        "description": row["note"].strip() or None,
        "status": "completed",
        "author": "chervovn04",
        "optional_parameters": None,
        "training_config": {
            "model": json.loads(row["model"]),
            "features": json.loads(row["features"]),
            "imbalance": row["imbalance"],
            "filters": json.loads(row["filters"]),
            "decoding": row["decode"],
        },
        "evaluations": [
            {"split": "validation", "trained_on": "fit", "split_id": None, "metrics": metrics}
        ],
    }


def load_experiments(path: Path) -> list[dict[str, object]]:
    with path.open(encoding="utf-8", newline="") as stream:
        rows = csv.DictReader(stream)
        experiments = [
            parse_experiment(number, row)
            for number, row in enumerate(islice(rows, ROW_COUNT), start=1)
        ]
    counts = Counter(experiment["platform"] for experiment in experiments)
    if counts != PLATFORM_COUNTS:
        raise ValueError(f"Expected {PLATFORM_COUNTS} in the first {ROW_COUNT} rows, got {dict(counts)}")
    return experiments


def upsert_experiments(experiments: list[dict[str, object]]) -> None:
    table = cast(Table, Experiment.__table__)
    statement = insert(table).values(experiments)
    statement = statement.on_conflict_do_update(
        index_elements=[table.c.id],
        set_={
            column.name: statement.excluded[column.name]
            for column in table.columns
            if not column.primary_key
            and column.name not in {"status", "optional_parameters", "is_model_available", "author"}
        },
    )
    engine = create_engine(database_url())
    try:
        with engine.begin() as connection:
            connection.execute(statement)
    finally:
        engine.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(description="Import the first 140 Part A CSV records.")
    parser.add_argument("--csv", type=Path, default=SOURCE_CSV)
    args = parser.parse_args()
    experiments = load_experiments(args.csv)
    upsert_experiments(experiments)
    print(f"Imported {len(experiments)} experiments (A1–A{len(experiments)}).")


if __name__ == "__main__":
    main()
