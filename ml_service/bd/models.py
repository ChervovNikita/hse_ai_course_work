from typing import Literal

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    ForeignKey,
    Index,
    Sequence,
    String,
    Text,
    false,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

ExperimentStatus = Literal["draft", "running", "completed", "failed", "stopped"]
AccessLevel = Literal["read", "write"]


class Base(DeclarativeBase):
    pass


service_experiment_number = Sequence("service_experiment_number", metadata=Base.metadata)


class AuthUser(Base):
    __tablename__ = "auth_users"
    __table_args__ = (
        CheckConstraint("assess IN ('read', 'write')", name="ck_auth_users_assess"),
    )

    username: Mapped[str] = mapped_column(String(64), primary_key=True)
    password_hash: Mapped[str] = mapped_column(Text)
    assess: Mapped[AccessLevel] = mapped_column(Text, server_default=text("'read'"))


class Experiment(Base):
    __tablename__ = "experiments"
    __table_args__ = (
        CheckConstraint("platform IN ('wb', 'amazon')", name="ck_experiments_platform"),
        CheckConstraint(
            "status IN ('draft', 'running', 'completed', 'failed', 'stopped')",
            name="ck_experiments_status",
        ),
        CheckConstraint(
            "jsonb_typeof(training_config) = 'object'",
            name="ck_experiments_training_config_object",
        ),
        CheckConstraint(
            "jsonb_typeof(evaluations) = 'array'",
            name="ck_experiments_evaluations_array",
        ),
        CheckConstraint(
            "optional_parameters IS NULL OR (jsonb_typeof(optional_parameters) = 'object' "
            """AND NOT jsonb_path_exists(optional_parameters, '$.* ? (@.type() != "string")'))""",
            name="ck_experiments_optional_parameters",
        ),
        Index("ix_experiments_platform_id", "platform", "id"),
    )

    id: Mapped[str] = mapped_column(Text, primary_key=True)
    origin_id: Mapped[str] = mapped_column(Text)
    platform: Mapped[str] = mapped_column(Text)
    title: Mapped[str] = mapped_column(Text)
    description: Mapped[str | None] = mapped_column(Text)
    training_config: Mapped[dict[str, object]] = mapped_column(JSONB)
    evaluations: Mapped[list[dict[str, object]]] = mapped_column(
        JSONB, server_default=text("'[]'::jsonb")
    )
    status: Mapped[ExperimentStatus] = mapped_column(Text, server_default=text("'completed'"))
    optional_parameters: Mapped[dict[str, str] | None] = mapped_column(JSONB(none_as_null=True))
    is_model_available: Mapped[bool] = mapped_column(Boolean, server_default=false())
    author: Mapped[str | None] = mapped_column(Text)
    dataset_version: Mapped[str | None] = mapped_column(Text)


class ExperimentTrainingJob(Base):
    __tablename__ = "experiment_training_jobs"

    experiment_id: Mapped[str] = mapped_column(ForeignKey("experiments.id"), primary_key=True)
    template_id: Mapped[str] = mapped_column(ForeignKey("experiments.id"))
    finished: Mapped[bool] = mapped_column(Boolean, server_default=false())
