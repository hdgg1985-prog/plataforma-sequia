"""Protección de la bitácora: trigger de inmutabilidad, función de retención y privilegios mínimos

Revision ID: b2f1a0c3d4e5
Revises: e707f762c89d
"""
import os

from alembic import op

revision = "b2f1a0c3d4e5"
down_revision = "e707f762c89d"
branch_labels = None
depends_on = None

APP = os.environ.get("DB_APP_USER", "cds_app")


def upgrade() -> None:
    op.execute("""
    CREATE OR REPLACE FUNCTION audit_log_inmutable() RETURNS trigger LANGUAGE plpgsql AS $$
    BEGIN
      IF TG_OP = 'DELETE' AND current_setting('app.audit_purge', true) = 'on' THEN
        RETURN OLD;
      END IF;
      RAISE EXCEPTION 'La bitácora de auditoría es inmutable (operación % rechazada)', TG_OP;
    END $$;
    """)
    op.execute("""
    CREATE TRIGGER trg_audit_log_inmutable BEFORE UPDATE OR DELETE ON audit_log
    FOR EACH ROW EXECUTE FUNCTION audit_log_inmutable();
    """)
    op.execute("CREATE TRIGGER trg_audit_log_no_truncate BEFORE TRUNCATE ON audit_log FOR EACH STATEMENT EXECUTE FUNCTION audit_log_inmutable();")
    op.execute("""
    CREATE OR REPLACE FUNCTION audit_purge(dias integer) RETURNS integer LANGUAGE plpgsql SECURITY DEFINER
    SET search_path = public AS $$
    DECLARE n integer;
    BEGIN
      IF dias < 365 THEN RAISE EXCEPTION 'La retención mínima es de 365 días'; END IF;
      PERFORM set_config('app.audit_purge', 'on', true);
      DELETE FROM audit_log WHERE ts < now() - make_interval(days => dias);
      GET DIAGNOSTICS n = ROW_COUNT;
      PERFORM set_config('app.audit_purge', 'off', true);
      RETURN n;
    END $$;
    """)
    op.execute("REVOKE ALL ON FUNCTION audit_purge(integer) FROM PUBLIC")
    op.execute(f"GRANT EXECUTE ON FUNCTION audit_purge(integer) TO {APP}")
    op.execute(f"GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA public TO {APP}")
    op.execute(f"GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO {APP}")
    op.execute(f"REVOKE UPDATE, DELETE, TRUNCATE ON audit_log FROM {APP}")
    op.execute(f"REVOKE ALL ON alembic_version FROM {APP}")
    op.execute(f"GRANT SELECT ON alembic_version TO {APP}")


def downgrade() -> None:
    op.execute("DROP TRIGGER IF EXISTS trg_audit_log_inmutable ON audit_log")
    op.execute("DROP TRIGGER IF EXISTS trg_audit_log_no_truncate ON audit_log")
    op.execute("DROP FUNCTION IF EXISTS audit_purge(integer)")
    op.execute("DROP FUNCTION IF EXISTS audit_log_inmutable()")
    op.execute(f"GRANT UPDATE, DELETE ON audit_log TO {APP}")
