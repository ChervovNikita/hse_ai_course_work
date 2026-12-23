from bd.models import Experiment
from service.schemas import EvaluationSplit, ExperimentDetailResponse


def build_experiment_detail(experiment: Experiment) -> ExperimentDetailResponse:
    return ExperimentDetailResponse.model_validate(
        {
            "id": experiment.id,
            "origin_id": experiment.origin_id,
            "platform": experiment.platform,
            "title": experiment.title,
            "description": experiment.description,
            "training_config": experiment.training_config,
            "dataset_version": experiment.training_config.get("dataset_version"),
            "status": experiment.status,
            "available_splits": list(
                dict.fromkeys(
                    EvaluationSplit.model_validate(evaluation).split
                    for evaluation in experiment.evaluations
                )
            ),
        }
    )
