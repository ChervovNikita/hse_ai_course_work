from bd.models import Experiment
from service.schemas import (
    EvaluationSplit,
    ExperimentDetailResponse,
    ExperimentListItem,
    ExperimentMetricsResponse,
    SplitFilter,
)


def _experiment_fields(experiment: Experiment) -> dict[str, object]:
    return {
        "id": experiment.id,
        "origin_id": experiment.origin_id,
        "platform": experiment.platform,
        "title": experiment.title,
        "description": experiment.description,
        "training_config": experiment.training_config,
        "dataset_version": experiment.training_config.get("dataset_version"),
        "status": experiment.status,
        "optional_parameters": experiment.optional_parameters,
        "is_model_available": experiment.is_model_available,
        "author": experiment.author,
    }


def build_experiment_detail(experiment: Experiment) -> ExperimentDetailResponse:
    return ExperimentDetailResponse.model_validate(
        {
            **_experiment_fields(experiment),
            "available_splits": list(
                dict.fromkeys(
                    EvaluationSplit.model_validate(evaluation).split
                    for evaluation in experiment.evaluations
                )
            ),
        }
    )


def build_experiment_list_item(experiment: Experiment) -> ExperimentListItem:
    return ExperimentListItem.model_validate(
        {**_experiment_fields(experiment), "evaluations": experiment.evaluations}
    )


def build_experiment_metrics(
    experiment: Experiment, split: SplitFilter
) -> ExperimentMetricsResponse:
    return ExperimentMetricsResponse.model_validate(
        {
            "id": experiment.id,
            "origin_id": experiment.origin_id,
            "platform": experiment.platform,
            "evaluations": [
                evaluation
                for evaluation in experiment.evaluations
                if split == "all" or evaluation.get("split") == split
            ],
        }
    )
