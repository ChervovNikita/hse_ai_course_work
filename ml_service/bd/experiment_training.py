import re
from collections.abc import Callable
from copy import deepcopy

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from bd.dataset_versions import PART_A_DATASET_VERSIONS
from bd.models import Experiment, ExperimentTrainingJob, service_experiment_number

PART_A_TEMPLATE = re.compile(r"A(?:[1-9][0-9]?|1[0-3][0-9]|140)")
Trainer = Callable[[Experiment], list[dict[str, object]]]


class UnsupportedTemplate(ValueError):
    """The experiment has no supported training pipeline."""


def create_experiment(session: Session, template_id: str, author: str) -> Experiment | None:
    template = session.get(Experiment, template_id)
    if template is None:
        return None
    if not PART_A_TEMPLATE.fullmatch(template.id) and not (
        template.status == "completed" and session.get(ExperimentTrainingJob, template.id) is not None
    ):
        raise UnsupportedTemplate(template.id)

    number = session.execute(select(service_experiment_number.next_value())).scalar_one()
    experiment_id = f"SERVICE{number}"
    experiment = Experiment(
        id=experiment_id,
        origin_id=experiment_id,
        platform=template.platform,
        title=template.title,
        description=template.description,
        training_config=deepcopy(template.training_config),
        evaluations=[],
        optional_parameters=deepcopy(template.optional_parameters),
        status="running",
        is_model_available=False,
        author=author,
    )
    session.add(experiment)
    session.flush()
    session.add(ExperimentTrainingJob(experiment_id=experiment_id, template_id=template.id))
    return experiment


def process_next_training_job(session: Session, train: Trainer) -> bool:
    # Keep the job row locked until the result commits. If the worker dies, PostgreSQL
    # releases the lock and rolls back, so another worker can retry the same job.
    job = session.scalars(
        select(ExperimentTrainingJob)
        .where(ExperimentTrainingJob.finished.is_(False))
        .order_by(func.length(ExperimentTrainingJob.experiment_id), ExperimentTrainingJob.experiment_id)
        .limit(1)
        .with_for_update(skip_locked=True)
    ).first()
    if job is None:
        return False
    experiment = session.get(Experiment, job.experiment_id)
    if experiment is None:
        raise RuntimeError("Training job references a missing experiment")

    try:
        experiment.evaluations = train(experiment)
    except TrainingFailed:
        experiment.status = "failed"
        experiment.is_model_available = False
    else:
        experiment.status = "completed"
        experiment.is_model_available = True
        experiment.dataset_version = PART_A_DATASET_VERSIONS[experiment.platform]
    job.finished = True
    return True


class TrainingFailed(RuntimeError):
    """The training process or artifact publication failed."""
