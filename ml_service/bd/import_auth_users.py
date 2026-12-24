"""Import trusted account hashes from the previous JSON auth configuration."""

import argparse
from pathlib import Path

from argon2 import Type, extract_parameters
from argon2.exceptions import InvalidHashError
from pydantic import BaseModel, ConfigDict, RootModel, SecretStr, ValidationError
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from bd.auth_users import add_user
from bd.models import AccessLevel
from bd.settings import database_url
from service.schemas import Username


class LegacyAccount(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    password_hash: SecretStr
    can_write_notes: bool = False


class LegacyAccounts(RootModel[dict[Username, LegacyAccount]]):
    pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("accounts_file", type=Path)
    args = parser.parse_args()
    try:
        accounts = LegacyAccounts.model_validate_json(args.accounts_file.read_bytes()).root
        for account in accounts.values():
            if extract_parameters(account.password_hash.get_secret_value()).type is not Type.ID:
                raise ValueError("Expected an Argon2id hash")
    except (OSError, InvalidHashError, ValidationError, ValueError):
        parser.exit(1, "Could not read the file or validate its Argon2id account hashes.\n")

    created = 0
    engine = create_engine(database_url(), hide_parameters=True)
    try:
        with Session(engine) as session, session.begin():
            for username, account in accounts.items():
                assess: AccessLevel = "write" if account.can_write_notes else "read"
                created += add_user(session, username, account.password_hash.get_secret_value(), assess)
    finally:
        engine.dispose()
    print(f"Imported {created} accounts; skipped {len(accounts) - created} existing accounts.")


if __name__ == "__main__":
    main()
