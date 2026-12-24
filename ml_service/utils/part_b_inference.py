"""Load only trusted Part B artifacts from the model store."""

import os
import re
import warnings
from functools import lru_cache
from importlib import import_module
from importlib.metadata import version
from pathlib import Path
from typing import Any

from .part_a_inference import DEFAULT_MODEL_DIR, ArtifactUnavailable, PredictionFailed

PART_B_ID = re.compile(r"B[1-9][0-9]*")
PACKAGES = ("catboost", "emoji", "joblib", "numpy", "pandas", "scikit-learn", "scipy", "threadpoolctl")


def versions() -> dict[str, str]:
    return {package: version(package) for package in PACKAGES}


def model_root() -> Path:
    return Path(os.getenv("ML_MODEL_DIR") or DEFAULT_MODEL_DIR)


@lru_cache(maxsize=4)
def _read_cached(path: Path, fingerprint: tuple[int, int, int]) -> dict[str, Any]:
    return _read(path)


def _read(path: Path) -> dict[str, Any]:
    sklearn = import_module("sklearn.exceptions")
    with warnings.catch_warnings():
        warnings.simplefilter("error", sklearn.InconsistentVersionWarning)
        artifact = import_module("joblib").load(path)
    if not isinstance(artifact, dict) or artifact.get("format_version") != 1:
        raise ValueError("Unsupported Part B artifact format")
    if artifact.get("versions") != versions():
        raise ValueError("Incompatible Part B dependencies")
    return artifact


def load_part_b_artifact(
    path: Path, public_id: str, origin_id: str, platform: str, config: dict[str, object], *, cache: bool = True
) -> dict[str, Any]:
    try:
        if not PART_B_ID.fullmatch(public_id) or path.name != f"{public_id}.joblib" or path.is_symlink():
            raise ValueError("Unexpected Part B artifact path")
        stat = path.stat()
        if not path.is_file() or stat.st_size <= 0:
            raise ValueError("Missing or empty Part B artifact")
        resolved = path.resolve()
        artifact = _read_cached(resolved, (stat.st_ino, stat.st_mtime_ns, stat.st_size)) if cache else _read(resolved)
        if (artifact.get("experiment_id"), artifact.get("origin_id"), artifact.get("platform"),
            artifact.get("training_config")) != (public_id, origin_id, platform, config):
            raise ValueError("Part B artifact does not match the catalog")
        return artifact
    except Exception as error:
        raise ArtifactUnavailable from error


def predict_part_b(artifact: dict[str, Any], text: str) -> int:
    try:
        prediction = import_module("experiments.part_b.pipeline").predict(artifact, [text])[0]
        rating = int(prediction)
        if rating != prediction or not 1 <= rating <= 5:
            raise ValueError("Expected an integer rating from 1 to 5")
        return rating
    except Exception as error:
        raise PredictionFailed from error
