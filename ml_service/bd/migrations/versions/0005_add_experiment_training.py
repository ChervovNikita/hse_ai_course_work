"""Store experiment authors and server training jobs."""

import sqlalchemy as sa
from alembic import op

revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("experiments", sa.Column("author", sa.Text(), nullable=True))
    op.execute(
        "UPDATE experiments SET author = 'chervovn04' "
        "WHERE id ~ '^A([1-9][0-9]?|1[0-3][0-9]|140)$'"
    )
    op.execute("CREATE SEQUENCE service_experiment_number")
    op.create_table(
        "experiment_training_jobs",
        sa.Column("experiment_id", sa.Text(), sa.ForeignKey("experiments.id"), primary_key=True),
        sa.Column("template_id", sa.Text(), sa.ForeignKey("experiments.id"), nullable=False),
        sa.Column("finished", sa.Boolean(), server_default=sa.false(), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("experiment_training_jobs")
    op.execute("DROP SEQUENCE service_experiment_number")
    op.drop_column("experiments", "author")
