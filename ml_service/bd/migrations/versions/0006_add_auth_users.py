"""Store authentication accounts in PostgreSQL."""

import sqlalchemy as sa
from alembic import op

revision = "0006"
down_revision = "0005"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "auth_users",
        sa.Column("username", sa.String(64), primary_key=True),
        sa.Column("password_hash", sa.Text(), nullable=False),
        sa.Column("assess", sa.Text(), nullable=False, server_default="read"),
        sa.CheckConstraint("assess IN ('read', 'write')", name="ck_auth_users_assess"),
    )


def downgrade() -> None:
    op.drop_table("auth_users")
