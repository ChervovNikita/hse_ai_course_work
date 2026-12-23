import json
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from secrets import token_urlsafe
from typing import Annotated

import jwt
import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from bd.models import Experiment
from service.auth import TOKEN_AUDIENCE, TOKEN_ISSUER, AccessClaims, require_note_writer
from service.db.repository import get_experiment_creator
from service.main import app


@dataclass(frozen=True)
class AuthFixture:
    password: str
    key: str


@pytest.fixture(scope="module")
def auth_fixture(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, AuthFixture]:
    from argon2 import PasswordHasher

    directory = tmp_path_factory.mktemp("auth")
    users_file = directory / "users.json"
    key_file = directory / "jwt_secret"
    settings = AuthFixture(password=token_urlsafe(24), key=token_urlsafe(32))
    password_hash = PasswordHasher().hash(settings.password)
    users_file.write_text(
        json.dumps(
            {
                "reader": {"password_hash": password_hash},
                "writer": {"password_hash": password_hash, "can_write_notes": True},
            }
        ),
        encoding="utf-8",
    )
    key_file.write_text(settings.key, encoding="utf-8")
    return users_file, key_file, settings


@pytest.fixture
def auth_settings(
    monkeypatch: pytest.MonkeyPatch, auth_fixture: tuple[Path, Path, AuthFixture]
) -> AuthFixture:
    users_file, key_file, settings = auth_fixture
    monkeypatch.setenv("ML_AUTH_USERS_FILE", str(users_file))
    monkeypatch.setenv("ML_JWT_SECRET_FILE", str(key_file))
    return settings


@pytest.fixture
def client() -> Iterator[TestClient]:
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def protected_client() -> Iterator[TestClient]:
    protected_app = FastAPI()

    @protected_app.get("/probe")
    def probe(user: Annotated[AccessClaims, Depends(require_note_writer)]) -> dict[str, str]:
        return {"username": user.sub}

    with TestClient(protected_app) as test_client:
        yield test_client


class ExperimentCreatorStub:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def create(self, template_id: str, author: str) -> Experiment | None:
        self.calls.append((template_id, author))
        if template_id != "A2":
            return None
        return Experiment(
            id="SERVICE1",
            origin_id="SERVICE1",
            platform="wb",
            title="f02_word12",
            training_config={},
            evaluations=[],
            status="running",
            is_model_available=False,
            author=author,
        )


@pytest.fixture
def experiment_creator() -> Iterator[ExperimentCreatorStub]:
    creator = ExperimentCreatorStub()
    app.dependency_overrides[get_experiment_creator] = lambda: creator
    try:
        yield creator
    finally:
        app.dependency_overrides.pop(get_experiment_creator)


@pytest.mark.parametrize(
    ("username", "body", "expected", "called"),
    [
        (None, {"template_id": "A2"}, 401, False),
        ("reader", {"template_id": "A2"}, 403, False),
        ("writer", {"template_id": "A2", "author": "other"}, 422, False),
        ("writer", {"template_id": "A02"}, 422, False),
        ("writer", {"template_id": "A999"}, 404, True),
        ("writer", {"template_id": "A2"}, 201, True),
    ],
)
def test_create_experiment_uses_verified_login(
    client: TestClient,
    auth_settings: AuthFixture,
    experiment_creator: ExperimentCreatorStub,
    username: str | None,
    body: dict[str, str],
    expected: int,
    called: bool,
) -> None:
    headers: dict[str, str] = {}
    if username is not None:
        login = client.post("/auth/token", json={"username": username, "password": auth_settings.password})
        assert login.status_code == 200
        headers["Authorization"] = f"Bearer {login.json()['access_token']}"
    response = client.post("/experiments", json=body, headers=headers)
    assert response.status_code == expected
    assert experiment_creator.calls == ([(body["template_id"], "writer")] if called else [])
    if expected == 201:
        assert response.headers["Location"] == "/experiments/SERVICE1"
        assert response.json()["author"] == "writer"
        assert response.json()["status"] == "running"


@pytest.mark.parametrize(("username", "can_write"), [("reader", False), ("writer", True)])
def test_auth_issues_signed_short_lived_token(
    client: TestClient, auth_settings: AuthFixture, username: str, can_write: bool
) -> None:
    response = client.post(
        "/auth/token", json={"username": username, "password": auth_settings.password}
    )

    assert response.status_code == 200
    assert response.headers["Cache-Control"] == "no-store"
    body = response.json()
    assert body["token_type"] == "bearer"
    assert body["expires_in"] == 1800
    claims = jwt.decode(
        body["access_token"],
        auth_settings.key,
        algorithms=["HS256"],
        issuer=TOKEN_ISSUER,
        audience=TOKEN_AUDIENCE,
    )
    assert claims["sub"] == username
    assert claims["can_write_notes"] is can_write
    assert claims["exp"] - claims["iat"] == 1800
    assert "password" not in claims


def test_auth_returns_same_401_for_unknown_user_and_wrong_password(
    client: TestClient, auth_settings: AuthFixture
) -> None:
    unknown = client.post(
        "/auth/token", json={"username": "unknown", "password": auth_settings.password}
    )
    wrong = client.post(
        "/auth/token", json={"username": "reader", "password": token_urlsafe(24)}
    )

    assert unknown.status_code == wrong.status_code == 401
    assert unknown.json() == wrong.json() == {"detail": "Неверный логин или пароль"}


def test_auth_returns_422_without_echoing_password(
    client: TestClient, auth_settings: AuthFixture
) -> None:
    response = client.post("/auth/token", json={"password": auth_settings.password})

    assert response.status_code == 422
    assert auth_settings.password not in response.text
    assert response.json() == {"detail": "Ожидается JSON с логином и паролем"}


def test_auth_returns_422_for_empty_password_or_malformed_json(client: TestClient) -> None:
    empty = client.post("/auth/token", json={"username": "reader", "password": ""})
    malformed = client.post(
        "/auth/token", content=b'{"username":', headers={"Content-Type": "application/json"}
    )

    assert empty.status_code == malformed.status_code == 422
    assert empty.json() == malformed.json()


def test_auth_returns_503_if_signing_key_is_not_configured(
    client: TestClient, auth_settings: AuthFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ML_JWT_SECRET_FILE")
    response = client.post(
        "/auth/token", json={"username": "reader", "password": auth_settings.password}
    )

    assert response.status_code == 503
    assert response.json() == {"detail": "Авторизация временно недоступна"}


def test_auth_returns_405_for_get(client: TestClient) -> None:
    assert client.get("/auth/token").status_code == 405


@pytest.mark.usefixtures("auth_settings")
def test_bearer_dependency_rejects_missing_and_invalid_tokens(protected_client: TestClient) -> None:
    no_token = protected_client.get("/probe")
    invalid = protected_client.get("/probe", headers={"Authorization": "Bearer invalid"})

    assert no_token.status_code == invalid.status_code == 401
    assert no_token.headers["WWW-Authenticate"] == invalid.headers["WWW-Authenticate"] == "Bearer"


def test_bearer_dependency_rejects_expired_token(
    protected_client: TestClient, auth_settings: AuthFixture
) -> None:
    now = datetime.now(timezone.utc)
    expired = jwt.encode(
        {
            "sub": "writer",
            "can_write_notes": True,
            "iss": TOKEN_ISSUER,
            "aud": TOKEN_AUDIENCE,
            "iat": now - timedelta(minutes=31),
            "exp": now - timedelta(minutes=1),
        },
        auth_settings.key,
        algorithm="HS256",
    )

    response = protected_client.get("/probe", headers={"Authorization": f"Bearer {expired}"})

    assert response.status_code == 401


@pytest.mark.parametrize(("username", "expected"), [("reader", 403), ("writer", 200)])
def test_write_dependency_checks_permission(
    client: TestClient, protected_client: TestClient, auth_settings: AuthFixture,
    username: str, expected: int,
) -> None:
    token_response = client.post(
        "/auth/token", json={"username": username, "password": auth_settings.password}
    )
    token = token_response.json()["access_token"]

    response = protected_client.get("/probe", headers={"Authorization": f"Bearer {token}"})

    assert response.status_code == expected
