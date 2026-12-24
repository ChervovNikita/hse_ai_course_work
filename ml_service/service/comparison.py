from typing import Literal

from pydantic import JsonValue

from service.schemas import (
    DifferenceSide,
    EvaluationResponse,
    ExperimentComparisonResponse,
    ExperimentDifference,
    ExperimentListItem,
    Split,
    SplitFilter,
)

SPLITS: tuple[Split, ...] = ("train", "validation", "test")


class _Missing:
    """Distinguishes an absent key from an explicit JSON null."""


MISSING = _Missing()


def _side(value: JsonValue | _Missing) -> DifferenceSide:
    if isinstance(value, _Missing):
        return DifferenceSide(state="missing", value=None)
    if value is None:
        return DifferenceSide(state="null", value=None)
    return DifferenceSide(state="value", value=value)


def _compare_values(
    left: JsonValue | _Missing,
    right: JsonValue | _Missing,
    path: str,
    differences: list[ExperimentDifference],
) -> None:
    reason: Literal["different", "unknown", "missing"]
    if isinstance(left, _Missing) or isinstance(right, _Missing):
        reason = "missing"
    elif left is None or right is None:
        reason = "unknown"
    elif isinstance(left, dict) and isinstance(right, dict):
        for key in sorted(left.keys() | right.keys()):
            child_path = f"{path}.{key}" if path else key
            _compare_values(left.get(key, MISSING), right.get(key, MISSING), child_path, differences)
        return
    elif isinstance(left, list) and isinstance(right, list):
        for index in range(max(len(left), len(right))):
            _compare_values(
                left[index] if index < len(left) else MISSING,
                right[index] if index < len(right) else MISSING,
                f"{path}[{index}]",
                differences,
            )
        return
    elif type(left) is not type(right) or left != right:
        reason = "different"
    else:
        return
    differences.append(
        ExperimentDifference(path=path, reason=reason, left=_side(left), right=_side(right))
    )


def _evaluation_fields(evaluation: EvaluationResponse) -> dict[str, JsonValue]:
    fields: dict[str, JsonValue] = evaluation.model_dump(exclude={"metrics"}, exclude_unset=True)
    grouped_metrics: dict[str, list[JsonValue]] = {}
    for metric in evaluation.metrics:
        key = metric.name
        if metric.class_label is not None:
            key = f"{key}[{metric.class_label}]"
        grouped_metrics.setdefault(key, []).append(metric.model_dump(exclude_unset=True))
    fields["metrics"] = {
        key: values[0] if len(values) == 1 else values for key, values in grouped_metrics.items()
    }
    return fields


def compare_experiments(
    left: ExperimentListItem, right: ExperimentListItem, split: SplitFilter
) -> ExperimentComparisonResponse:
    differences: list[ExperimentDifference] = []
    _compare_values(
        left.model_dump(exclude={"evaluations"}, exclude_unset=True),
        right.model_dump(exclude={"evaluations"}, exclude_unset=True),
        "",
        differences,
    )
    selected_splits = SPLITS if split == "all" else (split,)
    for selection in selected_splits:
        left_rows: list[JsonValue] = [
            _evaluation_fields(row) for row in left.evaluations if row.split == selection
        ]
        right_rows: list[JsonValue] = [
            _evaluation_fields(row) for row in right.evaluations if row.split == selection
        ]
        _compare_values(
            left_rows if left_rows else MISSING,
            right_rows if right_rows else MISSING,
            f"evaluations.{selection}",
            differences,
        )

    return ExperimentComparisonResponse(left=left, right=right, split=split, differences=differences)
