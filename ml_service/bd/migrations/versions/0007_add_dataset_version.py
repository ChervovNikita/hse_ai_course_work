"""Record the fixed Part A dataset snapshots for completed experiments."""

import sqlalchemy as sa
from alembic import op

revision = "0007"
down_revision = "0006"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("experiments", sa.Column("dataset_version", sa.Text(), nullable=True))
    op.execute(
        "UPDATE experiments SET dataset_version = "
        "CASE platform WHEN 'wb' THEN 'wb-v1' WHEN 'amazon' THEN 'amazon-v1' END "
        "WHERE status = 'completed' AND "
        "(id ~ '^A([1-9][0-9]?|1[0-3][0-9]|140)$' OR id ~ '^SERVICE[1-9][0-9]*$')"
    )


def downgrade() -> None:
    op.drop_column("experiments", "dataset_version")
