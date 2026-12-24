import argparse
from pathlib import Path

from sqlalchemy import create_engine, update
from sqlalchemy.exc import SQLAlchemyError

from bd.models import Experiment
from bd.settings import database_url
from utils.part_a_inference import ArtifactUnavailable, PredictionFailed
from utils.part_b_inference import (
    PART_B_ID,
    load_part_b_artifact,
    model_root,
    predict_part_b,
)


def mark_model_available(experiment_id: str, artifact: Path) -> bool:
    if not artifact.is_file() or artifact.stat().st_size == 0:
        raise ValueError(f"Model artifact is missing or empty: {artifact}")
    statement = (
        update(Experiment)
        .where(Experiment.id == experiment_id)
        .values(is_model_available=True)
        .returning(Experiment.id)
    )
    if PART_B_ID.fullmatch(experiment_id):
        from utils.part_b_catalog import recipes, training_config

        recipe = recipes().get(experiment_id)
        if recipe is None:
            return False
        expected = model_root() / "part_b" / f"{experiment_id}.joblib"
        if artifact.is_symlink() or artifact.resolve() != expected.resolve():
            raise ValueError("Register the Part B artifact from the model store")
        config = training_config(recipe)
        try:
            loaded = load_part_b_artifact(expected, experiment_id, recipe["exp_id"], recipe["dataset"], config)
            predict_part_b(loaded, "Хороший товар" if recipe["dataset"] == "wb" else "Good product")
        except (ArtifactUnavailable, PredictionFailed) as error:
            raise ValueError("Part B artifact failed verification") from error
        statement = statement.where(
            Experiment.origin_id == recipe["exp_id"], Experiment.platform == recipe["dataset"],
            Experiment.training_config == config,
        )
    engine = create_engine(database_url())
    try:
        with engine.begin() as connection:
            return connection.execute(statement).scalar_one_or_none() is not None
    finally:
        engine.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(description="Publish the availability of a saved model.")
    parser.add_argument("experiment_id")
    parser.add_argument("artifact", type=Path)
    args = parser.parse_args()
    try:
        found = mark_model_available(args.experiment_id, args.artifact)
    except (OSError, ValueError, SQLAlchemyError):
        parser.exit(1, f"{args.experiment_id}: could not validate the artifact or update PostgreSQL.\n")
    if not found:
        parser.exit(1, f"{args.experiment_id}: experiment not found; import the catalog first.\n")
    print(f"{args.experiment_id}: is_model_available=true", flush=True)


if __name__ == "__main__":
    main()
