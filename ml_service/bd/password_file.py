import os
import warnings
from getpass import GetPassWarning, getpass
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


def main() -> None:
    try:
        path = password_file_path()
        if path.exists():
            print(f"Password file already exists: {path}")
            return

        with warnings.catch_warnings():
            warnings.simplefilter("error", GetPassWarning)
            password = validate_password(getpass("PostgreSQL password: "))

        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(password + "\n")
    except GetPassWarning:
        raise SystemExit("Cannot hide password input. Run this command in an interactive terminal.") from None
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from None

    print(f"Created password file: {path}")


if __name__ == "__main__":
    main()
