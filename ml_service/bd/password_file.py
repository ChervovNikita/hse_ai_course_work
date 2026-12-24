import os
from pathlib import Path


def password_file_path() -> Path:
    default_path = Path.home() / ".config" / "hse-ml-service" / "postgres_password"
    path = Path(os.getenv("POSTGRES_PASSWORD_FILE") or default_path)
    if not path.is_absolute():
        raise ValueError("POSTGRES_PASSWORD_FILE must be an absolute path")
    return path


def validate_password(password: str) -> str:
    if not password or any(char in password for char in ("\n", "\r", "\0")):
        raise ValueError("The PostgreSQL password file must contain one non-empty line")
    return password


def read_password() -> str:
    return validate_password(password_file_path().read_bytes().decode("utf-8").rstrip("\n"))
