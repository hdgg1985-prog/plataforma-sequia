"""Módulo «Datos e imágenes»: datasets de imágenes, ítems e historial de metadatos

Revision ID: c3d4e5f6a7b8
Revises: b2f1a0c3d4e5
"""
import os

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "c3d4e5f6a7b8"
down_revision = "b2f1a0c3d4e5"
branch_labels = None
depends_on = None

APP = os.environ.get("DB_APP_USER", "cds_app")
J = postgresql.JSONB()


def upgrade() -> None:
    op.create_table(
        "image_datasets",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("code", sa.String(40), nullable=False, unique=True, index=True),
        sa.Column("name", sa.String(200), nullable=False, unique=True),
        sa.Column("organization", sa.String(200), nullable=False),
        sa.Column("url", sa.String(500)),
        sa.Column("doi", sa.String(120)),
        sa.Column("license", sa.String(200), nullable=False),
        sa.Column("license_terms", sa.Text),
        sa.Column("citation", sa.Text),
        sa.Column("version", sa.String(60)),
        sa.Column("acquired_on", sa.Date, nullable=False),
        sa.Column("country", sa.String(80)),
        sa.Column("region", sa.String(120)),
        sa.Column("basin", sa.String(160)),
        sa.Column("purpose", sa.Text),
        sa.Column("description", sa.Text),
        sa.Column("limitations", sa.Text),
        sa.Column("notes", sa.Text),
        sa.Column("group_criterion", sa.Text),
        sa.Column("status", sa.String(20), nullable=False, server_default="borrador", index=True),
        sa.Column("package_sha256", sa.String(64)),
        sa.Column("last_validation", J, nullable=False, server_default="{}"),
        sa.Column("created_by", sa.Integer, sa.ForeignKey("users.id")),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.CheckConstraint("status IN ('borrador','validado','activo','archivado')", name="ck_imgds_status"),
    )
    op.create_table(
        "image_items",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("uid", sa.String(36), nullable=False, unique=True, index=True),
        sa.Column("dataset_id", sa.Integer, sa.ForeignKey("image_datasets.id", ondelete="CASCADE"), nullable=False, index=True),
        sa.Column("original_name", sa.String(255), nullable=False),
        sa.Column("internal_name", sa.String(80), nullable=False),
        sa.Column("storage_path", sa.String(300), nullable=False),
        sa.Column("sha256", sa.String(64), nullable=False, index=True),
        sa.Column("size_bytes", sa.BigInteger, nullable=False),
        sa.Column("fmt", sa.String(10), nullable=False),
        sa.Column("width", sa.Integer, nullable=False),
        sa.Column("height", sa.Integer, nullable=False),
        sa.Column("bands", sa.Integer, nullable=False),
        sa.Column("dtype", sa.String(20)),
        sa.Column("is_georef", sa.Boolean, nullable=False, server_default=sa.false()),
        sa.Column("crs", sa.Text),
        sa.Column("epsg", sa.Integer),
        sa.Column("computed", J, nullable=False, server_default="{}"),
        sa.Column("provided", J, nullable=False, server_default="{}"),
        sa.Column("group_id", sa.String(120), index=True),
        sa.Column("partition", sa.String(20)),
        sa.Column("label", sa.String(120), index=True),
        sa.Column("status", sa.String(20), nullable=False, server_default="activa"),
        sa.Column("uploaded_by", sa.Integer, sa.ForeignKey("users.id")),
        sa.Column("uploaded_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.UniqueConstraint("dataset_id", "sha256", name="uq_img_dataset_sha"),
        sa.CheckConstraint("status IN ('activa','excluida')", name="ck_img_status"),
        sa.CheckConstraint("partition IS NULL OR partition IN ('entrenamiento','validacion','prueba')", name="ck_img_partition"),
    )
    op.create_table(
        "metadata_changes",
        sa.Column("id", sa.BigInteger, primary_key=True),
        sa.Column("entity", sa.String(20), nullable=False, index=True),
        sa.Column("entity_id", sa.String(40), nullable=False, index=True),
        sa.Column("field", sa.String(60), nullable=False),
        sa.Column("old_value", sa.Text),
        sa.Column("new_value", sa.Text),
        sa.Column("reason", sa.Text),
        sa.Column("user_id", sa.Integer, sa.ForeignKey("users.id")),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False, index=True),
    )
    for t in ("image_datasets", "image_items", "metadata_changes"):
        op.execute(f"GRANT SELECT, INSERT, UPDATE, DELETE ON {t} TO {APP}")
    op.execute(f"GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO {APP}")
    # El historial de metadatos, igual que la bitácora, sólo admite inserciones para la aplicación
    op.execute(f"REVOKE UPDATE, DELETE ON metadata_changes FROM {APP}")


def downgrade() -> None:
    op.drop_table("metadata_changes")
    op.drop_table("image_items")
    op.drop_table("image_datasets")
