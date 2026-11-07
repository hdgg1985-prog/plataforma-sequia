"""Crea el archivo .env con secretos aleatorios (sólo si no existe).

Uso:  python scripts/setup_env.py
Los secretos NUNCA se escriben en el código ni se muestran por pantalla."""
from __future__ import annotations

import secrets
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def pg_bin_dir() -> str:
    try:
        import pgserver  # binarios PostgreSQL 16 empaquetados (entorno sin instalación de PostgreSQL)
        return str(Path(pgserver.__file__).parent / "pginstall" / "bin")
    except ImportError:
        return ""


def main() -> None:
    env = ROOT / ".env"
    if env.exists():
        print(".env ya existe: no se modifica.")
        return
    from backend.security.passwords import generate_password
    owner_pw, app_pw, su_pw = (secrets.token_urlsafe(18) for _ in range(3))
    port = 5433
    content = f"""# Generado por scripts/setup_env.py – NO versionar este archivo
APP_ENV=desarrollo
LOG_LEVEL=INFO
SECRET_KEY={secrets.token_urlsafe(48)}
PG_BIN_DIR={pg_bin_dir()}
PG_PORT={port}
PG_SUPERUSER_PASSWORD={su_pw}
DB_NAME=cds_hidrico
DB_OWNER=cds_owner
DB_OWNER_PASSWORD={owner_pw}
DB_APP_USER=cds_app
DB_APP_PASSWORD={app_pw}
DATABASE_URL=postgresql+psycopg://cds_app:{app_pw}@127.0.0.1:{port}/cds_hidrico
DATABASE_OWNER_URL=postgresql+psycopg://cds_owner:{owner_pw}@127.0.0.1:{port}/cds_hidrico
INITIAL_ADMIN_USER=superadmin
INITIAL_ADMIN_PASSWORD={generate_password(18)}
API_URL=http://127.0.0.1:8000
CORS_ORIGINS=http://localhost:8501,http://127.0.0.1:8501
OPTUNA_TRIALS=15
CV_SPLITS=5
TEST_START=2015-01-01
SESSION_TTL_MINUTES=480
SESSION_IDLE_MINUTES=60
AUDIT_RETENTION_DAYS=1825
"""
    env.write_text(content, encoding="utf-8")
    print(f".env creado en {env}. La contraseña inicial del superadministrador está en INITIAL_ADMIN_PASSWORD.")


if __name__ == "__main__":
    main()
