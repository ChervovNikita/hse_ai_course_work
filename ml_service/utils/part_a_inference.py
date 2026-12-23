import re
import warnings
from collections.abc import Mapping
from functools import lru_cache
from importlib import import_module
from importlib.metadata import version
from pathlib import Path
from typing import Any

PUBLIC_PART_A_ID = re.compile(r"A[1-9][0-9]*")
DEFAULT_MODEL_DIR = Path(__file__).resolve().parents[1] / "models"


class ArtifactUnavailable(RuntimeError):
    """A trusted local artifact could not be loaded."""


class PredictionFailed(RuntimeError):
    """A loaded model did not return a valid prediction."""


class ArtifactInputError(ValueError):
    def __init__(self, *, missing: list[str], invalid: list[str]) -> None:
        self.missing = missing
        self.invalid = invalid
        super().__init__("Invalid additional inputs for the saved feature pipeline")


@lru_cache(maxsize=32)
def _read_artifact(path: Path, fingerprint: tuple[int, int, int]) -> dict[str, Any]:
    # The cache key changes after a new file is deployed under the same name.
    joblib = import_module("joblib")
    sklearn_exceptions = import_module("sklearn.exceptions")

    with warnings.catch_warnings():
        warnings.simplefilter("error", sklearn_exceptions.InconsistentVersionWarning)
        artifact = joblib.load(path)
    if not isinstance(artifact, dict) or artifact.get("format_version") != 1:
        raise ValueError("Unsupported Part A artifact format")
    if not isinstance(artifact.get("features"), dict) or not isinstance(artifact.get("decoder"), dict):
        raise TypeError("Missing fitted feature pipeline or decoder")
    if "model" not in artifact:
        raise ValueError("Missing fitted model")
    _validate_versions(artifact.get("versions", {}))
    return artifact


def _validate_versions(saved: dict[str, str]) -> None:
    for package in ("numpy", "pandas", "scipy", "scikit-learn", "joblib"):
        if saved.get(package) != version(package):
            raise ValueError(f"Incompatible inference dependency: {package}")


def load_part_a_artifact(
    model_dir: Path, experiment_id: str, origin_id: str, platform: str
) -> dict[str, Any]:
    if not PUBLIC_PART_A_ID.fullmatch(experiment_id):
        raise ArtifactUnavailable
    try:
        directory = (model_dir / "part_a").resolve()
        path = (directory / f"{experiment_id}.joblib").resolve()
        if path.parent != directory or not path.is_file():
            raise FileNotFoundError("Expected a model inside the trusted artifact directory")
        stat = path.stat()
        artifact = _read_artifact(path, (stat.st_ino, stat.st_mtime_ns, stat.st_size))
        if (
            artifact.get("experiment_id"),
            artifact.get("origin_id"),
            artifact.get("platform"),
        ) != (experiment_id, origin_id, platform):
            raise ValueError("Model metadata does not match the catalog")
        return artifact
    except Exception as error:
        raise ArtifactUnavailable from error


def _review_fields(
    fitted: Mapping[str, Any], text: str, parameters: Mapping[str, object]
) -> dict[str, object]:
    dataset = fitted["dataset"]
    blocks = {kind for kind, _ in fitted["blocks"]}
    required: dict[str, type[object]] = {}
    if dataset == "wb" and fitted["text"] == "plain":
        required.update(pros=str, cons=str)
    if "flags" in blocks:
        if dataset == "wb":
            required.update(has_text=bool, has_pros=bool, has_cons=bool)
        else:
            required["has_title"] = bool
    if "category" in blocks:
        category = "subject_root" if dataset == "wb" else "category"
        required[category] = str

    missing = sorted(key for key in required if parameters.get(key) is None)
    invalid = sorted(
        key for key, expected in required.items()
        if parameters.get(key) is not None and type(parameters[key]) is not expected
    )
    if missing or invalid:
        raise ArtifactInputError(missing=missing, invalid=invalid)

    fields = {key: parameters[key] for key in required}
    fields.update(text=text, full_text=text)
    if "has_title" in fields:
        fields["title"] = "present" if fields.pop("has_title") else ""
    return fields


def predict_part_a(
    artifact: Mapping[str, Any], text: str, optional_parameters: Mapping[str, object]
) -> int:
    try:
        pandas = import_module("pandas")
        common = import_module("experiments.part_a.common")
    except ImportError as error:
        raise ArtifactUnavailable from error

    try:
        fitted = artifact["features"]
        row = _review_fields(fitted, text, optional_parameters)
        features = common.transform_feature_artifact(pandas.DataFrame([row]), fitted)
        prediction = common.predict_fitted(artifact["model"], artifact["decoder"], features)[0]
        rating = int(prediction)
        if rating != prediction or not 1 <= rating <= 5:
            raise ValueError("Expected an integer rating from 1 to 5")
        return rating
    except ArtifactInputError:
        raise
    except Exception as error:
        raise PredictionFailed from error
