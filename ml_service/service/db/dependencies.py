from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from functools import lru_cache

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from bd.settings import database_url

SessionFactory = Callable[[], AbstractContextManager[Session]]


class DatabaseUnavailable(RuntimeError):
    """The catalog database is unavailable or not ready."""


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    return create_engine(
        database_url(), pool_pre_ping=True, hide_parameters=True, connect_args={"connect_timeout": 3}
    )


@contextmanager
def open_session() -> Iterator[Session]:
    try:
        engine = get_engine()
    except (OSError, ValueError) as error:
        raise DatabaseUnavailable from error

    with Session(engine) as session:
        yield session


def get_session_factory() -> SessionFactory:
    return open_session
