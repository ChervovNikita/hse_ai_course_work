import argparse
from pathlib import Path

from sqlalchemy import create_engine, update
from sqlalchemy.exc import SQLAlchemyError

from bd.models import Experiment
from bd.settings import database_url


def mark_model_available(experiment_id: str, artifact: Path) -> bool:
    if not artifact.is_file() or artifact.stat().st_size == 0:
        raise ValueError(f"Model artifact is missing or empty: {artifact}")
    engine = create_engine(database_url())
    statement = (
        update(Experiment)
        .where(Experiment.id == experiment_id)
        .values(is_model_available=True)
        .returning(Experiment.id)
    )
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
