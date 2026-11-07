"""Entrenamiento anidado 5×3: series hidrométricas y ejecuciones

Revision ID: d4e5f6a7b8c9
Revises: c3d4e5f6a7b8
"""
import os

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "d4e5f6a7b8c9"
down_revision = "c3d4e5f6a7b8"
branch_labels = None
depends_on = None

APP = os.environ.get("DB_APP_USER", "cds_app")
J = postgresql.JSONB()


def upgrade() -> None:
    op.create_table(
        "hydro_datasets",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("name", sa.String(200), nullable=False, unique=True),
        sa.Column("organization", sa.String(200)),
        sa.Column("url", sa.String(500)),
        sa.Column("license", sa.String(200)),
        sa.Column("frequency", sa.String(4), nullable=False),
        sa.Column("unit", sa.String(20), nullable=False, server_default="m3/s"),
        sa.Column("file_path", sa.String(300), nullable=False),
        sa.Column("sha256", sa.String(64), nullable=False),
        sa.Column("n_rows", sa.Integer, nullable=False),
        sa.Column("stations", J, nullable=False, server_default="[]"),
        sa.Column("date_start", sa.Date),
        sa.Column("date_end", sa.Date),
        sa.Column("is_synthetic", sa.Boolean, nullable=False, server_default=sa.false()),
        sa.Column("quality", J, nullable=False, server_default="{}"),
        sa.Column("created_by", sa.Integer, sa.ForeignKey("users.id")),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.CheckConstraint("frequency IN ('W','MS')", name="ck_hydro_freq"),
    )
    op.create_table(
        "nested_runs",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("run_id", sa.String(36), nullable=False, unique=True, index=True),
        sa.Column("user_id", sa.Integer, sa.ForeignKey("users.id")),
        sa.Column("username", sa.String(60)),
        sa.Column("roles", sa.String(200)),
        sa.Column("source", sa.String(10), nullable=False),
        sa.Column("dataset_id", sa.Integer, nullable=False),
        sa.Column("dataset_sha256", sa.String(64)),
        sa.Column("task", sa.String(20), nullable=False),
        sa.Column("target", sa.String(40), nullable=False),
        sa.Column("horizon", sa.Integer, nullable=False),
        sa.Column("models", J, nullable=False, server_default="[]"),
        sa.Column("seed", sa.Integer, nullable=False),
        sa.Column("trials", sa.Integer, nullable=False),
        sa.Column("outer_splits", sa.Integer, nullable=False, server_default="5"),
        sa.Column("inner_splits", sa.Integer, nullable=False, server_default="3"),
        sa.Column("primary_metric", sa.String(20), nullable=False),
        sa.Column("config", J, nullable=False, server_default="{}"),
        sa.Column("config_hash", sa.String(64), nullable=False, index=True),
        sa.Column("status", sa.String(12), nullable=False, server_default="queued", index=True),
        sa.Column("folds_done", sa.Integer, nullable=False, server_default="0"),
        sa.Column("summary", J, nullable=False, server_default="{}"),
        sa.Column("results_path", sa.String(300)),
        sa.Column("log_path", sa.String(300)),
        sa.Column("versions", J, nullable=False, server_default="{}"),
        sa.Column("error", sa.Text),
        sa.Column("pid", sa.Integer),
        sa.Column("is_synthetic", sa.Boolean, nullable=False, server_default=sa.false()),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True)),
        sa.Column("finished_at", sa.DateTime(timezone=True)),
        sa.CheckConstraint("status IN ('queued','running','completed','failed','cancelled')", name="ck_nested_status"),
        sa.CheckConstraint("task IN ('clasificacion','regresion')", name="ck_nested_task"),
    )
    for t in ("hydro_datasets", "nested_runs"):
        op.execute(f"GRANT SELECT, INSERT, UPDATE, DELETE ON {t} TO {APP}")
    op.execute(f"GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO {APP}")


def downgrade() -> None:
    op.drop_table("nested_runs")
    op.drop_table("hydro_datasets")
