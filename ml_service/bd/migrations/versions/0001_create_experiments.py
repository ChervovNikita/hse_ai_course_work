"""Create the experiments catalog."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "experiments",
        sa.Column("id", sa.Text(), primary_key=True),
        sa.Column("origin_id", sa.Text(), nullable=False),
        sa.Column("platform", sa.Text(), nullable=False),
        sa.Column("title", sa.Text(), nullable=False),
        sa.Column("description", sa.Text(), nullable=True),
        sa.Column("training_config", JSONB(), nullable=False),
        sa.Column("evaluations", JSONB(), nullable=False, server_default=sa.text("'[]'::jsonb")),
        sa.CheckConstraint("platform IN ('wb', 'amazon')", name="ck_experiments_platform"),
        sa.CheckConstraint(
            "jsonb_typeof(training_config) = 'object'",
            name="ck_experiments_training_config_object",
        ),
        sa.CheckConstraint(
            "jsonb_typeof(evaluations) = 'array'",
            name="ck_experiments_evaluations_array",
        ),
    )
    op.create_index("ix_experiments_platform_id", "experiments", ["platform", "id"])


def downgrade() -> None:
    op.drop_index("ix_experiments_platform_id", table_name="experiments")
    op.drop_table("experiments")
