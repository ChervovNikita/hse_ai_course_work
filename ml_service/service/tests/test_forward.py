from collections.abc import Iterator, Mapping

import pytest
from fastapi.testclient import TestClient
from pydantic import JsonValue

from bd.models import Experiment
from service.db.dependencies import DatabaseUnavailable
from service.db.repository import get_experiment_reader
from service.forward import get_model_predictor
from service.main import app
from service.schemas import Platform
from utils.part_a_inference import (
    ArtifactInputError,
    ArtifactUnavailable,
    PredictionFailed,
)


class ForwardStub:
    def __init__(self) -> None:
        self.experiment = Experiment(
            id="A2", origin_id="f02_word12", platform="wb", is_model_available=True
        )
        self.database_unavailable = False
        self.failure: Exception | None = None
        self.received: list[tuple[str, str, Mapping[str, JsonValue]]] = []

    def find_by_id(self, experiment_id: str) -> Experiment | None:
        if self.database_unavailable:
            raise DatabaseUnavailable
        return self.experiment if experiment_id == self.experiment.id else None

    def find_by_origin(self, origin_id: str, platform: Platform) -> list[Experiment]:
        return []

    def predict(self, experiment: Experiment, text: str, parameters: Mapping[str, JsonValue]) -> int:
        self.received.append((experiment.id, text, parameters))
        if self.failure:
            raise self.failure
        return 3


@pytest.fixture
def forward_stub() -> ForwardStub:
    return ForwardStub()


@pytest.fixture
def client(forward_stub: ForwardStub) -> Iterator[TestClient]:
    app.dependency_overrides[get_experiment_reader] = lambda: forward_stub
    app.dependency_overrides[get_model_predictor] = lambda: forward_stub.predict
    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        app.dependency_overrides.pop(get_experiment_reader)
        app.dependency_overrides.pop(get_model_predictor)


def test_forward_is_public_and_returns_prediction(client: TestClient, forward_stub: ForwardStub) -> None:
    response = client.post("/forward", json={"experiment_id": "A2", "text": "Хороший товар"})

    assert response.status_code == 200
    assert response.json() == {"experiment_id": "A2", "platform": "wb", "rating": 3}
    assert forward_stub.received == [("A2", "Хороший товар", {})]


def test_forward_accepts_published_part_b_model(client: TestClient, forward_stub: ForwardStub) -> None:
    forward_stub.experiment.id = "B1"
    response = client.post("/forward", json={"experiment_id": "B1", "text": "Хороший товар"})
    assert response.status_code == 200
    assert forward_stub.received == [("B1", "Хороший товар", {})]


def test_forward_passes_provided_parameters_to_model(client: TestClient, forward_stub: ForwardStub) -> None:
    forward_stub.experiment.optional_parameters = {"has_title": "Есть ли заголовок"}
    response = client.post(
        "/forward",
        json={"experiment_id": "A2", "text": "Отзыв", "optional_parameters": {"has_title": False}},
    )

    assert response.status_code == 200
    assert forward_stub.received == [("A2", "Отзыв", {"has_title": False})]


def test_forward_returns_404_for_unknown_experiment(client: TestClient) -> None:
    response = client.post("/forward", json={"experiment_id": "A3", "text": "Отзыв"})

    assert response.status_code == 404


def test_forward_returns_405_for_get(client: TestClient) -> None:
    assert client.get("/forward").status_code == 405


def test_forward_returns_409_when_model_is_unpublished(client: TestClient, forward_stub: ForwardStub) -> None:
    forward_stub.experiment.is_model_available = False
    response = client.post("/forward", json={"experiment_id": "A2", "text": "Отзыв"})

    assert response.status_code == 409
    assert forward_stub.received == []


@pytest.mark.parametrize(
    "body",
    [
        {"experiment_id": "A02", "text": "Отзыв"},
        {"experiment_id": "A2", "text": " \t "},
        {"experiment_id": "A2", "text": "а" * 10_001},
        {"experiment_id": "A2", "text": 45},
        {"experiment_id": "A2", "text": "Отзыв", "optional_parameters": None},
    ],
)
def test_forward_returns_422_for_invalid_body(client: TestClient, body: dict[str, object]) -> None:
    response = client.post("/forward", json=body)

    assert response.status_code == 422


@pytest.mark.parametrize("content", [b'{"experiment_id":', b'{"text":"\xff"}'])
def test_forward_returns_422_for_malformed_json(client: TestClient, content: bytes) -> None:
    response = client.post(
        "/forward", content=content, headers={"Content-Type": "application/json"}
    )

    assert response.status_code == 422


def test_forward_returns_422_for_missing_model_parameters(
    client: TestClient, forward_stub: ForwardStub
) -> None:
    forward_stub.experiment.optional_parameters = {"category": "Категория"}
    response = client.post(
        "/forward", json={"experiment_id": "A2", "text": "Отзыв", "optional_parameters": {"category": None}}
    )

    assert response.status_code == 422
    assert response.json()["detail"] == {"code": "missing_model_parameters", "fields": ["category"]}
    assert forward_stub.received == []


def test_forward_returns_422_for_invalid_parameter_type(client: TestClient, forward_stub: ForwardStub) -> None:
    forward_stub.failure = ArtifactInputError(missing=[], invalid=["has_title"])
    response = client.post(
        "/forward",
        json={"experiment_id": "A2", "text": "Отзыв", "optional_parameters": {"has_title": "yes"}},
    )

    assert response.status_code == 422
    assert response.json()["detail"] == {"code": "invalid_model_parameters", "fields": ["has_title"]}


@pytest.mark.parametrize(
    ("failure", "expected"), [(ArtifactUnavailable("private path"), 503), (PredictionFailed("internal"), 500)]
)
def test_forward_reports_inference_failures_without_internal_details(
    client: TestClient, forward_stub: ForwardStub, failure: Exception, expected: int
) -> None:
    forward_stub.failure = failure
    response = client.post("/forward", json={"experiment_id": "A2", "text": "Отзыв"})

    assert response.status_code == expected
    assert str(failure) not in response.text


def test_forward_returns_503_when_database_is_unavailable(client: TestClient, forward_stub: ForwardStub) -> None:
    forward_stub.database_unavailable = True
    response = client.post("/forward", json={"experiment_id": "A2", "text": "Отзыв"})

    assert response.status_code == 503
    assert forward_stub.received == []
