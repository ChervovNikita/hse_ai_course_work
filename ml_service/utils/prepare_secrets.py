"""Prepare local Docker secrets without printing their values."""

import argparse
import os
import warnings
from getpass import GetPassWarning, getpass
from pathlib import Path
from secrets import token_urlsafe


def prepare_secret(variable: str, filename: str, *, prompt: bool = False) -> None:
    directory = Path.home() / ".config" / "hse-ml-service"
    path = Path(os.getenv(variable) or directory / filename)
    if not path.is_absolute():
        raise ValueError(f"{variable} must be an absolute path")
    if path.exists():
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Expected a non-empty secret file: {path}")
        print(f"Kept existing secret file: {path}")
        return

    if prompt:
        with warnings.catch_warnings():
            warnings.simplefilter("error", GetPassWarning)
            value = getpass("Existing PostgreSQL password: ")
        if not value or any(char in value for char in ("\r", "\n", "\0")):
            raise ValueError("The PostgreSQL password must be one non-empty line")
    else:
        value = token_urlsafe(32)

    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        stream.write(value + "\n")
    print(f"Created secret file: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--with-write", action="store_true", help="Also prepare the write invitation code")
    group.add_argument("--postgres-only", action="store_true", help="Only prepare the PostgreSQL password")
    parser.add_argument("--prompt-postgres-password", action="store_true", help="Use an existing DB password")
    args = parser.parse_args()
    try:
        prepare_secret("POSTGRES_PASSWORD_FILE", "postgres_password", prompt=args.prompt_postgres_password)
        if not args.postgres_only:
            prepare_secret("ML_JWT_SECRET_FILE", "jwt_secret")
        if args.with_write:
            prepare_secret("ML_REGISTER_WRITE_CODE_FILE", "register_write_code")
    except GetPassWarning:
        parser.exit(1, "Cannot hide password input. Run this command in an interactive terminal.\n")
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
