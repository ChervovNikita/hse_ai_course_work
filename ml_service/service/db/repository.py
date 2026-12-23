from collections.abc import Callable
from functools import partial
from typing import Annotated, Literal, Protocol

from fastapi import Depends
from sqlalchemy import Select, select
from sqlalchemy.exc import DBAPIError, OperationalError, SQLAlchemyError

from bd.models import Experiment
from service.db.dependencies import DatabaseUnavailable, SessionFactory, get_session_factory
from service.schemas import HealthFailure, Platform

HealthState = Literal["ready"] | HealthFailure
HealthCheck = Callable[[], HealthState]


class ExperimentReader(Protocol):
    def find_by_id(self, experiment_id: str) -> Experiment | None: ...

    def find_by_origin(self, origin_id: str, platform: Platform) -> list[Experiment]: ...


class ExperimentRepository:
    def __init__(self, session_factory: SessionFactory) -> None:
        self._session_factory = session_factory

    def find_by_id(self, experiment_id: str) -> Experiment | None:
        rows = self._find(select(Experiment).where(Experiment.id == experiment_id))
        return rows[0] if rows else None

    def find_by_origin(self, origin_id: str, platform: Platform) -> list[Experiment]:
        return self._find(
            select(Experiment)
            .where(Experiment.origin_id == origin_id, Experiment.platform == platform)
            .limit(2)
        )

    def _find(self, query: Select[tuple[Experiment]]) -> list[Experiment]:
        try:
            with self._session_factory() as session:
                return list(session.scalars(query))
        except DBAPIError as error:
            sqlstate = getattr(error.orig, "sqlstate", None)
            if (
                isinstance(error, OperationalError)
                or error.connection_invalidated
                or sqlstate in {"42P01", "42703"}
            ):
                raise DatabaseUnavailable from error
            raise


def get_experiment_reader(
    session_factory: Annotated[SessionFactory, Depends(get_session_factory)],
) -> ExperimentReader:
    return ExperimentRepository(session_factory)


def check_health(session_factory: SessionFactory) -> HealthState:
    try:
        with session_factory() as session:
            session.execute(select(1))
            try:
                session.execute(select(Experiment).limit(0))
            except DBAPIError as error:
                if getattr(error.orig, "sqlstate", None) in {"42P01", "42703", "42501"}:
                    return "schema_not_ready"
                raise
    except (DatabaseUnavailable, SQLAlchemyError):
        return "database_unavailable"
    return "ready"


def get_health_check(
    session_factory: Annotated[SessionFactory, Depends(get_session_factory)],
) -> HealthCheck:
    return partial(check_health, session_factory)
