from sqlalchemy import CheckConstraint, Index, Text, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class Experiment(Base):
    __tablename__ = "experiments"
    __table_args__ = (
        CheckConstraint("platform IN ('wb', 'amazon')", name="ck_experiments_platform"),
        CheckConstraint(
            "jsonb_typeof(training_config) = 'object'",
            name="ck_experiments_training_config_object",
        ),
        CheckConstraint(
            "jsonb_typeof(evaluations) = 'array'",
            name="ck_experiments_evaluations_array",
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
