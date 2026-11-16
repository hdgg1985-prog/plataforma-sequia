"""Fase 4: modelos de visión registrados, explicaciones de imágenes y máscaras de referencia (aditiva)

Revision ID: f6a7b8c9d0e1
Revises: e5f6a7b8c9d0
"""
import os

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "f6a7b8c9d0e1"
down_revision = "e5f6a7b8c9d0"
branch_labels = None
depends_on = None

APP = os.environ.get("DB_APP_USER", "cds_app")
J = postgresql.JSONB()


def upgrade() -> None:
    op.create_table(
        "vision_models",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("name", sa.String(160), nullable=False, unique=True),
        sa.Column("arch", sa.String(40), nullable=False),
        sa.Column("task", sa.String(20), nullable=False, server_default="clasificacion"),
        sa.Column("classes", J, nullable=False, server_default="[]"),
        sa.Column("transform", J, nullable=False, server_default="{}"),
        sa.Column("extra", J, nullable=False, server_default="{}"),
        sa.Column("file_path", sa.String(300), nullable=False),
        sa.Column("sha256", sa.String(64), nullable=False),
        sa.Column("provenance", J, nullable=False, server_default="{}"),
        sa.Column("is_synthetic", sa.Boolean, nullable=False, server_default=sa.false()),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_table(
        "image_explanations",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("explanation_id", sa.String(64), nullable=False, index=True),
        sa.Column("run_id", sa.String(64), nullable=False),
        sa.Column("image_uid", sa.String(36), nullable=False, index=True),
        sa.Column("model_id", sa.Integer, sa.ForeignKey("vision_models.id"), nullable=False),
        sa.Column("method", sa.String(20), nullable=False),
        sa.Column("target", sa.Integer, nullable=False),
        sa.Column("layer", sa.String(120)),
        sa.Column("status", sa.String(20), nullable=False),
        sa.Column("meta", J, nullable=False, server_default="{}"),
        sa.Column("user_id", sa.Integer, sa.ForeignKey("users.id")),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_table(
        "reference_masks",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("image_uid", sa.String(36), nullable=False, index=True),
        sa.Column("file_path", sa.String(300), nullable=False),
        sa.Column("sha256", sa.String(64), nullable=False),
        sa.Column("source", sa.String(300), nullable=False),
        sa.Column("license", sa.String(200)),
        sa.Column("classes", J, nullable=False, server_default="{}"),
        sa.Column("created_by", sa.Integer, sa.ForeignKey("users.id")),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.execute(f"GRANT SELECT ON vision_models TO {APP}")                 # los checkpoints sólo se registran por CLI del servidor
    op.execute(f"GRANT SELECT, INSERT ON image_explanations, reference_masks TO {APP}")
    op.execute(f"GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO {APP}")


def downgrade() -> None:
    op.drop_table("reference_masks")
    op.drop_table("image_explanations")
    op.drop_table("vision_models")
