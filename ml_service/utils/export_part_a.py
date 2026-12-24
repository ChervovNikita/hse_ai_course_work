from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import tempfile
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from itertools import islice
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from experiments.part_a.common import Data
    from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parents[2]
SOURCE_CSV = ROOT / "experiments" / "part_a" / "results.csv"
OUTPUT_DIR = ROOT / "ml_service" / "models" / "part_a"
SERVICE_DIR = ROOT / "ml_service"
DB_PYTHON = SERVICE_DIR / ".venv" / "bin" / "python"
CATALOG_SIZE = 140
DEFAULT_ID = "A2"
METRIC_NAMES = ("macro_f1", "mae", "accuracy", *(f"f1_{i}" for i in range(1, 6)))


@dataclass(frozen=True)
class ExperimentConfig:
    id: str
    origin_id: str
    platform: str
    features: dict[str, object]
    model: dict[str, object]
    imbalance: str
    filters: list[str]
    decode: str
    published_metrics: dict[str, float]

    def training_config(self) -> dict[str, object]:
        return {
            "features": self.features,
            "model": self.model,
            "imbalance": self.imbalance,
            "filters": self.filters,
            "decode": self.decode,
        }


def load_catalog(path: Path = SOURCE_CSV) -> list[ExperimentConfig]:
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(islice(csv.DictReader(stream), CATALOG_SIZE))
    if len(rows) != CATALOG_SIZE:
        raise ValueError(f"{path}: expected at least {CATALOG_SIZE} experiment rows")
    return [
        ExperimentConfig(
            id=f"A{number}",
            origin_id=row["exp_id"],
            platform=row["dataset"],
            features=json.loads(row["features"]),
            model=json.loads(row["model"]),
            imbalance=row["imbalance"],
            filters=json.loads(row["filters"]),
            decode=row["decode"],
            published_metrics={name: float(row[name]) for name in METRIC_NAMES if row[name]},
        )
        for number, row in enumerate(rows, start=1)
    ]


def select_experiments(
    catalog: list[ExperimentConfig], requested_ids: Sequence[str] | None, export_all: bool
) -> list[ExperimentConfig]:
    if export_all:
        return catalog
    by_id = {config.id: config for config in catalog}
    ids = list(dict.fromkeys(requested_ids or [DEFAULT_ID]))
    unknown = [experiment_id for experiment_id in ids if experiment_id not in by_id]
    if unknown:
        raise ValueError(f"Unknown Part A IDs: {', '.join(unknown)}")
    return [by_id[experiment_id] for experiment_id in ids]


def _checksum(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _package_versions() -> dict[str, str]:
    versions = {}
    for package in ("numpy", "pandas", "scipy", "scikit-learn", "joblib", "nltk", "pymorphy3", "pymorphy3-dicts-ru"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            pass
    return versions


def _update_model_availability(config: ExperimentConfig, artifact: Path) -> None:
    if artifact.parent.resolve() != OUTPUT_DIR.resolve():
        return
    try:
        subprocess.run(
            [str(DB_PYTHON), "-m", "bd.model_availability", config.id, str(artifact.resolve())],
            cwd=SERVICE_DIR,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError(
            f"{config.id}: artifact kept at {artifact}, but availability was not updated. "
            "Check the service environment, PostgreSQL and migrations, then rerun without --overwrite."
        ) from error


def export(
    configs: list[ExperimentConfig], output_dir: Path, *, overwrite: bool, publish: bool = True
) -> dict[str, dict[str, float]]:
    metrics: dict[str, dict[str, float]] = {}
    groups: dict[str, dict[str, list[ExperimentConfig]]] = defaultdict(lambda: defaultdict(list))
    for config in configs:
        output = output_dir / f"{config.id}.joblib"
        if output.exists() and not overwrite:
            print(f"{config.id}: artifact already exists; skip training", flush=True)
            if publish:
                _update_model_availability(config, output)
            continue
        features_key = json.dumps(config.features, sort_keys=True)
        groups[config.platform][features_key].append(config)
    if not groups:
        return metrics

    import joblib
    import numpy as np
    from experiments.part_a import common
    from ml import prepare_splits

    output_dir.mkdir(parents=True, exist_ok=True)
    versions = _package_versions()
    csv_checksum = _checksum(SOURCE_CSV)
    split_code_checksum = _checksum(ROOT / "ml" / "prepare_splits.py")
    loaders: dict[str, Callable[[], object]] = {
        "wb": prepare_splits.load_wb,
        "amazon": prepare_splits.load_amazon,
    }

    for platform, feature_groups in groups.items():
        print(f"{platform}: preparing the original train/fit/validation split", flush=True)
        train, _ = prepare_splits.split(loaders[platform]())
        data = common.Data(platform, train=train)
        del train
        dataset_checksum = _checksum(ROOT / "data" / f"{platform}_reviews.csv.gz")
        for group in feature_groups.values():
            spec = group[0].features
            print(f"{platform}: fitting features for {', '.join(config.id for config in group)}", flush=True)
            x_fit, x_val, feature_artifact = common.fit_feature_artifact(data, spec)
            for config in group:
                metrics[config.id] = _export_one(
                    config,
                    output_dir,
                    data,
                    x_fit,
                    x_val,
                    feature_artifact,
                    versions,
                    csv_checksum,
                    split_code_checksum,
                    dataset_checksum,
                    joblib,
                    np,
                    common,
                )
                if publish:
                    _update_model_availability(config, output_dir / f"{config.id}.joblib")
            del x_fit, x_val, feature_artifact
        del data
    return metrics


def _export_one(
    config: ExperimentConfig,
    output_dir: Path,
    data: Data,
    x_fit: csr_matrix,
    x_val: csr_matrix,
    feature_artifact: dict[str, object],
    versions: dict[str, str],
    csv_checksum: str,
    split_code_checksum: str,
    dataset_checksum: str,
    joblib: ModuleType,
    np: ModuleType,
    common: ModuleType,
) -> dict[str, float]:
    output = output_dir / f"{config.id}.joblib"
    print(f"{config.id} ({config.origin_id}): training {config.model['name']} + {config.decode}", flush=True)
    training_config = config.training_config()
    rows, weights = common.select_rows(data, x_fit, training_config)
    model = common.make_model(config.model)
    decoder = common.fit_model_with_decoder(
        model, training_config, x_fit[rows], data.y_fit[rows], weights, data.groups_fit[rows]
    )
    predictions = common.predict_fitted(model, decoder, x_val)
    observed = {name: float(value) for name, value in common.metrics(data.y_val, predictions).items()}
    artifact = {
        "format_version": 1,
        "experiment_id": config.id,
        "origin_id": config.origin_id,
        "platform": config.platform,
        "training_split": "fit",
        "training_config": training_config,
        "training_rows": len(rows),
        "feature_count": x_fit.shape[1],
        "features": feature_artifact,
        "model": model,
        "decoder": decoder,
        "published_metrics": config.published_metrics,
        "export_validation_metrics": observed,
        "versions": versions,
        "source_csv_checksum": csv_checksum,
        "split_code_checksum": split_code_checksum,
        "dataset_checksum": dataset_checksum,
    }

    # Read back only the artifact we just wrote. Do not publish a partial or unverified file.
    sample_idx = data.val_idx[:32]
    with tempfile.TemporaryDirectory(prefix=f".{config.id}-", dir=output_dir) as temporary_dir:
        staged = Path(temporary_dir) / output.name
        joblib.dump(artifact, staged, compress=3)
        restored = joblib.load(staged)
        transformed = common.transform_feature_artifact(data.df.iloc[sample_idx], restored["features"])
        np.testing.assert_array_equal(
            common.predict_fitted(restored["model"], restored["decoder"], transformed),
            predictions[: len(sample_idx)],
        )
        staged.replace(output)

    print(f"{config.id}: saved {output} (prediction round-trip OK)", flush=True)
    for metric in ("macro_f1", "mae"):
        if metric not in config.published_metrics:
            print(f"{metric}: validation={observed[metric]:.6f}", flush=True)
            continue
        published = config.published_metrics[metric]
        print(
            f"{metric}: validation={observed[metric]:.6f}, CSV={published:.6f}, "
            f"delta={observed[metric] - published:+.6f}",
            flush=True,
        )
    return observed


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Export trained artifacts for the Part A catalog.")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--all", action="store_true", help="Export all 140 catalog entries")
    selection.add_argument("--id", action="append", help="Export this ID; repeat for several (default A2)")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--overwrite", action="store_true", help="Replace existing artifacts")
    parser.add_argument("--list", action="store_true", help="Show the selection without training")
    args = parser.parse_args(argv)
    try:
        configs = select_experiments(load_catalog(), args.id, args.all)
    except ValueError as error:
        parser.error(str(error))
    if args.list:
        for config in configs:
            print(f"{config.id}\t{config.platform}\t{config.origin_id}\t{config.decode}")
        return
    if Path.cwd().resolve() != ROOT:
        parser.error("Run the export from the repository root")
    try:
        export(configs, args.output_dir, overwrite=args.overwrite)
    except RuntimeError as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
