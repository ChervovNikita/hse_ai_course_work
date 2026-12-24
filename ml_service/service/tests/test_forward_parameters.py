import pytest

from bd.models import Experiment
from service.forward import MissingModelParameters, validate_forward_parameters


def test_forward_parameters_are_not_needed_if_not_configured() -> None:
    validate_forward_parameters(Experiment(optional_parameters=None), None)


def test_forward_reports_all_missing_and_null_parameters() -> None:
    experiment = Experiment(
        optional_parameters={"has_title": "Есть ли заголовок", "category": "Категория товара"}
    )

    with pytest.raises(MissingModelParameters) as error:
        validate_forward_parameters(experiment, {"has_title": None, "extra": "не используется"})

    assert error.value.fields == ["category", "has_title"]


def test_forward_accepts_false_zero_and_additional_keys() -> None:
    experiment = Experiment(
        optional_parameters={"has_title": "Есть ли заголовок", "count": "Количество полей"}
    )

    validate_forward_parameters(experiment, {"has_title": False, "count": 0, "extra": [1, 2]})
