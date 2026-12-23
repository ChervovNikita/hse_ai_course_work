import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from secrets import token_urlsafe

import pytest
from argon2 import PasswordHasher
from fastapi.testclient import TestClient

from service.db.auth import AuthUserRepository
from service.db.dependencies import open_session
from service.main import app


def test_auth_users_persist_hashes_and_roles(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    if not os.getenv("ML_DB_TEST_PROJECT", "").startswith("ml-service-db-check-"):
        pytest.skip("Run this write test only through the temporary database script")
    code = token_urlsafe(32)
    code_file = tmp_path / "register_code"
    code_file.write_text(code, encoding="utf-8")
    key_file = tmp_path / "jwt_key"
    key_file.write_text(token_urlsafe(32), encoding="utf-8")
    monkeypatch.setenv("ML_REGISTER_WRITE_CODE_FILE", str(code_file))
    monkeypatch.setenv("ML_JWT_SECRET_FILE", str(key_file))
    password = token_urlsafe(24)
    credentials = {"username": "postgres-writer", "password": password}
    with TestClient(app) as client:
        response = client.post("/auth/register", json={**credentials, "code": code})
        assert response.status_code == 201
        assert response.json() == {"username": "postgres-writer", "assess": "write"}
        assert client.post("/auth/token", json=credentials).status_code == 200
        assert client.post("/auth/register", json=credentials).status_code == 409

    repository = AuthUserRepository(open_session)
    account = repository.find("postgres-writer")
    assert account is not None
    assert account.assess == "write"
    assert account.password_hash.startswith("$argon2id$")
    assert PasswordHasher().verify(account.password_hash, password)

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(
            lambda _: repository.create("postgres-duplicate", account.password_hash, "read"),
            range(2),
        ))
    assert sorted(results) == [False, True]

    legacy_file = tmp_path / "legacy.json"
    legacy_file.write_text(
        json.dumps({
            "postgres-imported": {"password_hash": account.password_hash, "can_write_notes": True},
            "postgres-writer": {"password_hash": account.password_hash},
        }),
        encoding="utf-8",
    )
    subprocess.run(
        [sys.executable, "-m", "bd.import_auth_users", str(legacy_file)],
        cwd=Path(__file__).resolve().parents[2],
        check=True,
    )
    imported = repository.find("postgres-imported")
    original = repository.find("postgres-writer")
    assert imported is not None and imported.assess == "write"
    assert original is not None and original.assess == "write"
