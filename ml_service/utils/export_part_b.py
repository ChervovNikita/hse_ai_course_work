"""Train and save one or more Part B artifacts, without requiring PostgreSQL."""

import argparse
import os
import tempfile
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from importlib import import_module
from pathlib import Path
from typing import Any

from .part_b_catalog import recipes, training_config
from .part_b_inference import load_part_b_artifact, model_root, versions

DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def select(selected: Sequence[str] | None, export_all: bool) -> dict[str, dict[str, Any]]:
    catalog = recipes()
    if export_all:
        return catalog
    origin_ids = {row["exp_id"]: public_id for public_id, row in catalog.items()}
    ids = list(dict.fromkeys(origin_ids.get(name, name) for name in selected or ("B1",)))
    if unknown := [name for name in ids if name not in catalog]:
        raise ValueError(f"Unknown Part B experiment IDs: {', '.join(unknown)}")
    return {name: catalog[name] for name in ids}


def save(
    public_id: str, recipe: dict[str, Any], partitions: dict[str, Any], output: Path, *, overwrite: bool
) -> None:
    numpy = import_module("numpy")
    joblib = import_module("joblib")
    train = import_module("experiments.part_b.train")
    pipeline = import_module("experiments.part_b.pipeline")
    config = training_config(recipe)
    path = output / f"{public_id}.joblib"
    print(f"{public_id} ({recipe['exp_id']}): training on {recipe['trained_on']}", flush=True)
    artifact = {
        **train.fit_artifact(recipe, partitions),
        "format_version": 1,
        "experiment_id": public_id,
        "origin_id": recipe["exp_id"],
        "platform": recipe["dataset"],
        "dataset_version": recipe["dataset_version"],
        "training_config": config,
        "versions": versions(),
    }
    sample = partitions["test"].full_text.iloc[:16].tolist()
    expected = pipeline.predict(artifact, sample)
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{public_id}-", dir=output) as temp:
        staged = Path(temp) / path.name
        joblib.dump(artifact, staged, compress=3)
        restored = load_part_b_artifact(staged, public_id, recipe["exp_id"], recipe["dataset"], config, cache=False)
        numpy.testing.assert_array_equal(pipeline.predict(restored, sample), expected)
        # /forward predicts one at a time; make sure batch shape/order agree as well.
        numpy.testing.assert_array_equal(
            [pipeline.predict(restored, [text])[0] for text in sample], expected,
        )
        if overwrite:
            staged.replace(path)
        else:
            path.hardlink_to(staged)
    print(f"{public_id}: saved {path}; {artifact['observed_metrics']}", flush=True)


def export(
    selected: dict[str, dict[str, Any]], output: Path, data_dir: Path, *, overwrite: bool
) -> None:
    prepare = import_module("ml.prepare_splits")
    groups: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    for public_id, recipe in selected.items():
        path = output / f"{public_id}.joblib"
        if (path.exists() or path.is_symlink()) and not overwrite:
            load_part_b_artifact(
                path, public_id, recipe["exp_id"], recipe["dataset"], training_config(recipe), cache=False,
            )
            print(f"{public_id}: artifact already exists; skip training", flush=True)
        else:
            groups.setdefault(recipe["dataset"], []).append((public_id, recipe))
    for dataset, entries in groups.items():
        loader = prepare.load_wb if dataset == "wb" else prepare.load_amazon
        reviews = load_reviews(loader, data_dir)[["product_id", "full_text", "rating"]]
        train, test = prepare.split(reviews)
        del reviews
        fit, validation = prepare.split(train)
        partitions = {"train": train, "fit": fit, "validation": validation, "test": test}
        for public_id, recipe in entries:
            save(public_id, recipe, partitions, output, overwrite=overwrite)


def load_reviews(loader: Callable[[], Any], data_dir: Path) -> Any:
    directory = data_dir.resolve(strict=True)
    if directory.name == "data":
        with in_directory(directory.parent):
            return loader()
    # Keep the original loader and split script (also used by Part A) unchanged.
    with tempfile.TemporaryDirectory(prefix="part-b-data-") as temp, in_directory(Path(temp)):
        Path("data").symlink_to(directory, target_is_directory=True)
        return loader()


@contextmanager
def in_directory(path: Path) -> Iterator[None]:
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--id", action="append", help="Public ID or origin ID; can be repeated (default: B1)")
    selection.add_argument("--all", action="store_true", help="Train the whole catalog")
    parser.add_argument("--list", action="store_true", help="Print selected recipes, without training")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing artifacts after verification")
    parser.add_argument("--output-dir", type=Path, default=model_root() / "part_b")
    parser.add_argument("--data-dir", type=Path, default=Path(os.getenv("ML_DATA_DIR") or DATA_DIR))
    args = parser.parse_args()
    try:
        configs = select(args.id, args.all)
    except ValueError as error:
        parser.error(str(error))
    if args.list:
        for public_id, recipe in configs.items():
            print(public_id, recipe["exp_id"], recipe["dataset"], recipe["trained_on"])
        return
    export(configs, args.output_dir, args.data_dir, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
