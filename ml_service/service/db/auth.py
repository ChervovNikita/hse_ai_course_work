from typing import Annotated, Protocol

from fastapi import Depends
from sqlalchemy.exc import SQLAlchemyError

from bd.auth_users import add_user
from bd.models import AccessLevel, AuthUser
from service.db.dependencies import (
    DatabaseUnavailable,
    SessionFactory,
    get_session_factory,
)


class AuthUsers(Protocol):
    def find(self, username: str) -> AuthUser | None: ...

    def create(self, username: str, password_hash: str, assess: AccessLevel) -> bool: ...


class AuthUserRepository:
    def __init__(self, session_factory: SessionFactory) -> None:
        self._session_factory = session_factory

    def find(self, username: str) -> AuthUser | None:
        try:
            with self._session_factory() as session:
                return session.get(AuthUser, username)
        except SQLAlchemyError as error:
            raise DatabaseUnavailable from error

    def create(self, username: str, password_hash: str, assess: AccessLevel) -> bool:
        try:
            with self._session_factory() as session, session.begin():
                return add_user(session, username, password_hash, assess)
        except SQLAlchemyError as error:
            raise DatabaseUnavailable from error


def get_auth_users(
    session_factory: Annotated[SessionFactory, Depends(get_session_factory)],
) -> AuthUsers:
    return AuthUserRepository(session_factory)


AuthUsersDependency = Annotated[AuthUsers, Depends(get_auth_users)]
