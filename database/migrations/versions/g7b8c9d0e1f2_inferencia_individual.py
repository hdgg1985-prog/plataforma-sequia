"""Fase 6: releases de modelos, reglas de severidad versionadas e inferencias individuales (aditiva)

Revision ID: g7b8c9d0e1f2
Revises: f6a7b8c9d0e1
"""
import os

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "g7b8c9d0e1f2"
down_revision = "f6a7b8c9d0e1"
branch_labels = None
depends_on = None

APP = os.environ.get("DB_APP_USER", "cds_app")
J = postgresql.JSONB()


def upgrade() -> None:
    op.create_table(
        "model_releases",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("code", sa.String(40), nullable=False, unique=True, index=True),
        sa.Column("model_version_id", sa.Integer, sa.ForeignKey("model_versions.id"), nullable=False),
        sa.Column("task", sa.String(20), nullable=False),
        sa.Column("target", sa.String(40), nullable=False),
        sa.Column("horizon", sa.Integer, nullable=False),
        sa.Column("status", sa.String(20), nullable=False, server_default="experimental", index=True),
        sa.Column("artifact_sha256", sa.String(64), nullable=False),
        sa.Column("signature", sa.String(64), nullable=False),
        sa.Column("dataset_version_id", sa.Integer, nullable=False),
        sa.Column("dataset_sha256", sa.String(64), nullable=False),
        sa.Column("is_synthetic", sa.Boolean, nullable=False, server_default=sa.false()),
        sa.Column("trained_at", sa.DateTime(timezone=True)),
        sa.Column("certification", J, nullable=False, server_default="{}"),
        sa.Column("notes", sa.Text),
        sa.Column("approved_by", sa.Integer, sa.ForeignKey("users.id")),
        sa.Column("approved_at", sa.DateTime(timezone=True)),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.CheckConstraint("status IN ('aprobado','experimental','obsoleto')", name="ck_release_status"),
    )
    op.create_table(
        "severity_rules",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("rule_set", sa.String(60), nullable=False, index=True),
        sa.Column("rule_id", sa.String(60), nullable=False),
        sa.Column("version", sa.String(20), nullable=False),
        sa.Column("task", sa.String(20), nullable=False),
        sa.Column("variable", sa.String(60), nullable=False),
        sa.Column("operator", sa.String(4), nullable=False),
        sa.Column("threshold", sa.Float, nullable=False),
        sa.Column("category", sa.String(40), nullable=False),
        sa.Column("rank", sa.Integer, nullable=False),
        sa.Column("unit", sa.String(30), nullable=False),
        sa.Column("scope", J, nullable=False, server_default="{}"),
        sa.Column("source", sa.Text, nullable=False),
        sa.Column("responsible", sa.String(160), nullable=False),
        sa.Column("approved_at", sa.Date),
        sa.Column("valid_from", sa.Date),
        sa.Column("valid_to", sa.Date),
        sa.Column("warnings", sa.Text),
        sa.UniqueConstraint("rule_set", "rule_id", "version", name="uq_rule_version"),
        sa.CheckConstraint("operator IN ('<=','<','>=','>')", name="ck_rule_op"),
    )
    op.create_table(
        "inference_records",
        sa.Column("id", sa.BigInteger, primary_key=True),
        sa.Column("inference_id", sa.String(36), nullable=False, unique=True, index=True),
        sa.Column("user_id", sa.Integer, sa.ForeignKey("users.id")),
        sa.Column("roles", sa.String(200)),
        sa.Column("release_id", sa.Integer, sa.ForeignKey("model_releases.id"), nullable=False),
        sa.Column("task", sa.String(20), nullable=False),
        sa.Column("target", sa.String(40), nullable=False),
        sa.Column("horizon", sa.Integer, nullable=False),
        sa.Column("station", sa.String(20), nullable=False),
        sa.Column("ref_date", sa.Date, nullable=False),
        sa.Column("input_hash", sa.String(64), nullable=False),
        sa.Column("status", sa.String(20), nullable=False),
        sa.Column("record", J, nullable=False, server_default="{}"),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False, index=True),
    )
    op.execute(f"GRANT SELECT, INSERT, UPDATE ON model_releases TO {APP}")
    op.execute(f"GRANT SELECT ON severity_rules TO {APP}")              # reglas: sólo lectura para la aplicación
    op.execute(f"GRANT SELECT, INSERT ON inference_records TO {APP}")   # inferencias: registro inmutable
    op.execute(f"GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO {APP}")
    # Regla documentada inicial: categorías SPI de McKee et al. (1993), recogidas en la Guía del usuario del SPI (OMM-N.º 1090, 2012).
    rules = [("spi_d1", -1.0, "Sequía moderada", 1), ("spi_d2", -1.5, "Sequía severa", 2), ("spi_d3", -2.0, "Sequía extrema", 3)]
    src = ("McKee, T.B., Doesken, N.J., Kleist, J. (1993) The relationship of drought frequency and duration to time scales; "
           "OMM (2012) Índice normalizado de precipitación – Guía del usuario, OMM-N.º 1090: SPI ≤ −1 moderada, ≤ −1,5 severa, ≤ −2 extrema.")
    for rid, thr, cat, rank in rules:
        op.execute(sa.text("INSERT INTO severity_rules (rule_set, rule_id, version, task, variable, operator, threshold, category, rank, unit, scope, "
                           "source, responsible, approved_at, valid_from, warnings) VALUES ('spi_mckee_omm', :rid, '1.0', 'regresion', 'spi3_pronosticado', "
                           "'<=', :thr, :cat, :rank, 'adimensional (SPI)', CAST(:scope AS jsonb), :src, 'Equipo de la plataforma (adopción de la clasificación publicada)', "
                           "DATE '2026-11-07', DATE '2026-11-07', :w)").bindparams(
            rid=rid, thr=thr, cat=cat, rank=rank, scope='{"territorio": "todas las estaciones de la plataforma", "temporada": "todas"}', src=src,
            w="Categoría de VISUALIZACIÓN de un índice de precipitación pronosticado; no es aviso oficial ni severidad hidrológica (caudal)."))


def downgrade() -> None:
    op.drop_table("inference_records")
    op.drop_table("severity_rules")
    op.drop_table("model_releases")
