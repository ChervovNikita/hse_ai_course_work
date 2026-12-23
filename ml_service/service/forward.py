from collections.abc import Mapping

from pydantic import JsonValue

from bd.models import Experiment


class MissingModelParameters(ValueError):
    def __init__(self, fields: list[str]) -> None:
        self.fields = fields
        super().__init__("Missing additional model inputs")


def validate_forward_parameters(
    experiment: Experiment,
    provided: Mapping[str, JsonValue] | None,
) -> None:
    """Require every input advertised by an experiment before calling its model."""
    values = provided or {}
    missing = sorted(name for name in (experiment.optional_parameters or {}) if values.get(name) is None)
    if missing:
        raise MissingModelParameters(missing)
