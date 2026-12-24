import os
import sys
from pathlib import Path

import pytest

from utils import prepare_secrets


@pytest.fixture
def secret_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("HOME", str(tmp_path))
    for variable in ("POSTGRES_PASSWORD_FILE", "ML_JWT_SECRET_FILE", "ML_REGISTER_WRITE_CODE_FILE"):
        monkeypatch.delenv(variable, raising=False)
    return tmp_path / ".config" / "hse-ml-service"


def test_default_preparation_is_private_and_does_not_replace_secrets(
    secret_dir: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["prepare_secrets.py"])
    prepare_secrets.main()
    before = {path.name: path.read_text().strip() for path in secret_dir.iterdir()}
    assert set(before) == {"postgres_password", "jwt_secret"}
    assert all(len(value) >= 32 for value in before.values())
    assert all(path.stat().st_mode & 0o777 == 0o600 for path in secret_dir.iterdir())

    monkeypatch.setattr(sys, "argv", ["prepare_secrets.py", "--with-write"])
    prepare_secrets.main()
    after = {path.name: path.read_text().strip() for path in secret_dir.iterdir()}
    assert set(after) == {*before, "register_write_code"}
    assert {name: after[name] for name in before} == before
    printed = capsys.readouterr().out
    assert all(value not in printed for value in after.values())


def test_postgres_only_respects_absolute_override(
    secret_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = secret_dir.parent / "custom-postgres"
    monkeypatch.setenv("POSTGRES_PASSWORD_FILE", os.fspath(target))
    monkeypatch.setattr(sys, "argv", ["prepare_secrets.py", "--postgres-only"])
    prepare_secrets.main()
    assert target.is_file()
    assert not secret_dir.exists()
