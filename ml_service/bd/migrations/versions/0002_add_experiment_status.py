"""Store the status of each experiment."""

import sqlalchemy as sa
from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "experiments",
        sa.Column("status", sa.Text(), nullable=False, server_default=sa.text("'completed'")),
    )
    op.create_check_constraint(
        "ck_experiments_status",
        "experiments",
        "status IN ('draft', 'running', 'completed', 'failed', 'stopped')",
    )


def downgrade() -> None:
    op.drop_constraint("ck_experiments_status", "experiments", type_="check")
    op.drop_column("experiments", "status")
