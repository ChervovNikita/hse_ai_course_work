"""Store descriptions of additional inference inputs."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "experiments",
        sa.Column("optional_parameters", JSONB(none_as_null=True), nullable=True),
    )
    op.create_check_constraint(
        "ck_experiments_optional_parameters",
        "experiments",
        "optional_parameters IS NULL OR (jsonb_typeof(optional_parameters) = 'object' "
        """AND NOT jsonb_path_exists(optional_parameters, '$.* ? (@.type() != "string")'))""",
    )


def downgrade() -> None:
    op.drop_constraint("ck_experiments_optional_parameters", "experiments", type_="check")
    op.drop_column("experiments", "optional_parameters")
