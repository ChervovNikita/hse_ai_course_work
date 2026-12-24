"""Stable public IDs shared by the Part B importer and exporter."""

import csv
import math
from pathlib import Path
from typing import Any

from experiments.part_b.experiments import all_experiments

RESULTS = Path(__file__).resolve().parents[2] / "experiments" / "part_b" / "results.csv"
# Append new codes only; each reserves two IDs (WB first, Amazon second).
CODES = (
    "sqrt_fit", "lr_fit", "chi100", "chi1000", "chi5000", "bal_fit", "bal_art", "rare", "lin_fit",
    "svd256", "svd512", "svd1024", "bal_diag", "lda0", "lda16", "lda32", "lda64", "lda_shift",
    "stk_ctl", "stack", "stats", "stk_stats", "lin_shift",
)


def recipes() -> dict[str, dict[str, Any]]:
    source = {row["exp_id"]: row for row in all_experiments()}
    ids = [f"{code}_{suffix}" for code in CODES for suffix in ("wb", "am")]
    if len(set(ids)) != len(ids) or set(source) != set(ids):
        raise ValueError("Part B recipes and the public ID registry disagree")
    return {f"B{i}": source[origin_id] for i, origin_id in enumerate(ids, 1)}


def training_config(recipe: dict[str, Any]) -> dict[str, Any]:
    return {
        "pipeline": "catboost_v1",
        "model": recipe["model"],
        "features": recipe["features"],
        "imbalance": recipe["imbalance"],
        "filters": recipe["filters"],
        "decoding": recipe["decode"],
        "decode_params": recipe["decode_params"],
        "trained_on": recipe["trained_on"],
        "split": recipe["split"],
    }


def catalog_rows(path: Path = RESULTS) -> list[dict[str, Any]]:
    registered = recipes()
    by_origin = {recipe["exp_id"]: (public_id, recipe) for public_id, recipe in registered.items()}
    evaluations: dict[str, list[dict[str, Any]]] = {public_id: [] for public_id in registered}
    seen = set()
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            public_id, recipe = by_origin[row["exp_id"]]
            which, decoder = row["split"], row["decode"]
            key = (public_id, which, decoder)
            valid_decoders = {recipe["decode"], *recipe["decode_params"].get("also_evaluated", [])}
            if (row["dataset"] != recipe["dataset"] or row["trained_on"] != recipe["trained_on"]
                or which not in {"test", "validation"} or decoder not in valid_decoders or key in seen):
                raise ValueError(f"{path}: inconsistent evaluation {key}")
            seen.add(key)
            metrics: list[dict[str, Any]] = []
            columns: list[tuple[str, str, int | None]] = [
                (name, name, None) for name in ("macro_f1", "mae", "accuracy")
            ]
            columns.extend((f"{name}_{label}", name, label)
                           for name in ("f1", "mae", "precision", "recall") for label in range(1, 6))
            for column, name, label in columns:
                if value := row[column]:
                    number = float(value)
                    if not math.isfinite(number) or not 0 <= number <= (4 if name == "mae" else 1):
                        raise ValueError(f"{path}: invalid metric {column} for {key}")
                    metric: dict[str, Any] = {"name": name, "value": number}
                    if label is not None:
                        metric["class_label"] = label
                    metrics.append(metric)
            if not metrics:
                raise ValueError(f"{path}: missing metrics for {key}")
            evaluations[public_id].append({
                "split": which, "trained_on": recipe["trained_on"], "split_id": None,
                "decoding": decoder, "metrics": metrics,
            })
    return [{
        "id": public_id,
        "origin_id": recipe["exp_id"],
        "platform": recipe["dataset"],
        "dataset_version": recipe["dataset_version"],
        "title": recipe["exp_id"],
        "description": recipe["note"],
        "status": "completed",
        "author": None,
        "optional_parameters": None,
        "training_config": training_config(recipe),
        "evaluations": sorted(evaluations[public_id], key=lambda item: (
            item["split"] != "validation", item["decoding"] != recipe["decode"],
        )),
    } for public_id, recipe in registered.items()]
