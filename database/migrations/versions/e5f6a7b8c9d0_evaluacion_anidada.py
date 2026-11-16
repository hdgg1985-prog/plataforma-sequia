"""Fase 3: registro de evaluaciones de ejecuciones anidadas (aditiva)

Revision ID: e5f6a7b8c9d0
Revises: d4e5f6a7b8c9
"""
import os

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "e5f6a7b8c9d0"
down_revision = "d4e5f6a7b8c9"
branch_labels = None
depends_on = None

APP = os.environ.get("DB_APP_USER", "cds_app")
J = postgresql.JSONB()


def upgrade() -> None:
    op.create_table(
        "nested_evaluations",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("run_id", sa.String(36), sa.ForeignKey("nested_runs.run_id"), nullable=False, index=True),
        sa.Column("dataset_sha256", sa.String(64)),
        sa.Column("config", J, nullable=False, server_default="{}"),
        sa.Column("config_key", sa.String(64), nullable=False, index=True),
        sa.Column("results", J, nullable=False, server_default="{}"),
        sa.Column("statistical_methods", sa.Text),
        sa.Column("exploratory", sa.Boolean, nullable=False, server_default=sa.false()),
        sa.Column("is_synthetic", sa.Boolean, nullable=False, server_default=sa.false()),
        sa.Column("versions", J, nullable=False, server_default="{}"),
        sa.Column("user_id", sa.Integer, sa.ForeignKey("users.id")),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.execute(f"GRANT SELECT, INSERT ON nested_evaluations TO {APP}")       # registros inmutables para la aplicación
    op.execute(f"GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO {APP}")


def downgrade() -> None:
    op.drop_table("nested_evaluations")
