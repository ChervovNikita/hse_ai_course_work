from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import partial
from typing import Annotated, Literal, Protocol

from fastapi import Depends
from sqlalchemy import Select, func, select
from sqlalchemy.exc import DBAPIError, OperationalError, SQLAlchemyError, TimeoutError
from sqlalchemy.orm import Session

from bd.experiment_training import create_experiment
from bd.models import Experiment
from service.db.dependencies import (
    DatabaseUnavailable,
    SessionFactory,
    get_session_factory,
)
from service.schemas import HealthFailure, Platform

HealthState = Literal["ready"] | HealthFailure
HealthCheck = Callable[[], HealthState]


class ExperimentReader(Protocol):
    def find_by_id(self, experiment_id: str) -> Experiment | None: ...

    def find_by_origin(self, origin_id: str, platform: Platform) -> list[Experiment]: ...


class ExperimentLister(Protocol):
    def list_experiments(
        self, platform: Platform | None, limit: int, offset: int
    ) -> tuple[int, list[Experiment]]: ...


class ExperimentCreator(Protocol):
    def create(self, template_id: str, author: str) -> Experiment | None: ...


class ExperimentRepository:
    def __init__(self, session_factory: SessionFactory) -> None:
        self._session_factory = session_factory

    def find_by_id(self, experiment_id: str) -> Experiment | None:
        rows = self._find(select(Experiment).where(Experiment.id == experiment_id))
        return rows[0] if rows else None

    def create(self, template_id: str, author: str) -> Experiment | None:
        with self._catalog_session() as session, session.begin():
            experiment = create_experiment(session, template_id, author)
            if experiment is not None:
                session.flush()
                session.expunge(experiment)
            return experiment

    def find_by_origin(self, origin_id: str, platform: Platform) -> list[Experiment]:
        return self._find(
            select(Experiment)
            .where(Experiment.origin_id == origin_id, Experiment.platform == platform)
            .limit(2)
        )

    def list_experiments(
        self, platform: Platform | None, limit: int, offset: int
    ) -> tuple[int, list[Experiment]]:
        count_query = select(func.count()).select_from(Experiment)
        page_query = select(Experiment)
        if platform is not None:
            platform_filter = Experiment.platform == platform
            count_query = count_query.where(platform_filter)
            page_query = page_query.where(platform_filter)

        with self._catalog_session() as session:
            total = session.scalar(count_query) or 0
            if offset >= total:
                return total, []
            page_query = (
                page_query.order_by(func.length(Experiment.id), Experiment.id)
                .offset(offset)
                .limit(limit)
            )
            return total, list(session.scalars(page_query))

    def _find(self, query: Select[tuple[Experiment]]) -> list[Experiment]:
        with self._catalog_session() as session:
            return list(session.scalars(query))

    @contextmanager
    def _catalog_session(self) -> Iterator[Session]:
        try:
            with self._session_factory() as session:
                yield session
        except TimeoutError as error:
            raise DatabaseUnavailable from error
        except DBAPIError as error:
            sqlstate = getattr(error.orig, "sqlstate", None)
            if (
                isinstance(error, OperationalError)
                or error.connection_invalidated
                or sqlstate in {"42P01", "42703", "42501"}
            ):
                raise DatabaseUnavailable from error
            raise


def get_experiment_reader(
    session_factory: Annotated[SessionFactory, Depends(get_session_factory)],
) -> ExperimentReader:
    return ExperimentRepository(session_factory)


def get_experiment_lister(
    session_factory: Annotated[SessionFactory, Depends(get_session_factory)],
) -> ExperimentLister:
    return ExperimentRepository(session_factory)


def get_experiment_creator(
    session_factory: Annotated[SessionFactory, Depends(get_session_factory)],
) -> ExperimentCreator:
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
