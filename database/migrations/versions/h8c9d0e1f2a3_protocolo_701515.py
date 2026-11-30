"""Protocolo 70/15/15: ejecuciones del protocolo de entrenamiento y evaluación (aditiva)

Revision ID: h8c9d0e1f2a3
Revises: g7b8c9d0e1f2
"""
import os

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "h8c9d0e1f2a3"
down_revision = "g7b8c9d0e1f2"
branch_labels = None
depends_on = None

APP = os.environ.get("DB_APP_USER", "cds_app")
J = postgresql.JSONB()


def upgrade() -> None:
    op.create_table(
        "protocol_runs",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("run_id", sa.String(36), nullable=False, unique=True, index=True),
        sa.Column("user_id", sa.Integer, sa.ForeignKey("users.id")),
        sa.Column("username", sa.String(60)),
        sa.Column("roles", sa.String(200)),
        sa.Column("input_version_id", sa.Integer, sa.ForeignKey("dataset_versions.id"), nullable=False),
        sa.Column("target_version_id", sa.Integer, sa.ForeignKey("dataset_versions.id")),
        sa.Column("data_sha256", sa.String(64)),
        sa.Column("horizon", sa.Integer, nullable=False),
        sa.Column("models", J, nullable=False, server_default="[]"),
        sa.Column("seed", sa.Integer, nullable=False, server_default="42"),
        sa.Column("config", J, nullable=False, server_default="{}"),
        sa.Column("config_hash", sa.String(64), nullable=False, index=True),
        sa.Column("status", sa.String(12), nullable=False, server_default="queued", index=True),
        sa.Column("summary", J, nullable=False, server_default="{}"),
        sa.Column("run_dir", sa.String(300)),
        sa.Column("versions", J, nullable=False, server_default="{}"),
        sa.Column("error", sa.Text),
        sa.Column("pid", sa.Integer),
        sa.Column("is_synthetic", sa.Boolean, nullable=False, server_default=sa.false()),
        sa.Column("is_smoke", sa.Boolean, nullable=False, server_default=sa.false()),
        sa.Column("model_version_id", sa.Integer, sa.ForeignKey("model_versions.id")),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True)),
        sa.Column("finished_at", sa.DateTime(timezone=True)),
        sa.CheckConstraint("status IN ('queued','running','completed','failed','cancelled')", name="ck_protocol_status"),
        sa.CheckConstraint("horizon BETWEEN 1 AND 12", name="ck_protocol_horizon"),
    )
    op.execute(f"GRANT SELECT, INSERT, UPDATE ON protocol_runs TO {APP}")
    op.execute(f"GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO {APP}")


def downgrade() -> None:
    op.drop_table("protocol_runs")
