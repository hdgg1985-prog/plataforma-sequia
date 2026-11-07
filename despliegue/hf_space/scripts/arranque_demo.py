"""Arranque de la DEMOSTRACIÓN PÚBLICA en un solo contenedor (Hugging Face Spaces u otro hosting).

1. Genera un .env con secretos aleatorios (si no existe) y GUEST_ACCESS=1.
2. Inicializa PostgreSQL 16 (binarios de pgserver) en un directorio temporal, crea roles y base.
3. Aplica las migraciones y carga ``database/demo/datos_demo.sql.gz`` (datos, experimentos y
   modelos de la instalación verificada, SIN bitácora, sesiones ni datos personales).
4. Inicia la API (127.0.0.1:8010) y deja el frontend Streamlit en primer plano en ``PORT`` (7860).

La base se reconstruye en cada arranque: lo que se haga en la demo no persiste.
Variables opcionales: ADMIN_PASSWORD (contraseña del superadministrador; si falta, es aleatoria
e inaccesible), PORT (por defecto 7860).
"""
from __future__ import annotations

import gzip
import os
import secrets
import string
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
DEMO_SQL = ROOT / "database" / "demo" / "datos_demo.sql.gz"
API_PORT = os.environ.get("API_PORT", "8010")
UI_PORT = os.environ.get("PORT", "7860")


def _secret(n: int = 32) -> str:
    return "".join(secrets.choice(string.ascii_letters + string.digits) for _ in range(n))


def _pg_bin() -> str:
    import pgserver
    for cand in (Path(pgserver.__file__).parent / "pginstall" / "bin", Path(pgserver.__file__).parent / "bin"):
        if cand.exists():
            return str(cand)
    raise SystemExit("No se encontraron los binarios de PostgreSQL de pgserver")


def write_env() -> None:
    env = ROOT / ".env"
    if env.exists():
        return
    pg_pw, own_pw, app_pw = _secret(), _secret(), _secret()
    admin = os.environ.get("ADMIN_PASSWORD") or (_secret(20) + "#9Aa")
    data_dir = Path(os.environ.get("DEMO_PG_DATA", Path(tempfile.gettempdir()) / "cds_pgdata"))
    pgp = os.environ.get("DEMO_PG_PORT", "5433")
    lines = {
        "APP_ENV": "demo", "LOG_LEVEL": "INFO", "SECRET_KEY": _secret(64),
        "PG_BIN_DIR": _pg_bin(), "PG_DATA_DIR": str(data_dir), "PG_PORT": pgp, "PG_SUPERUSER_PASSWORD": pg_pw,
        "DB_NAME": "cds_hidrico", "DB_OWNER": "cds_owner", "DB_OWNER_PASSWORD": own_pw,
        "DB_APP_USER": "cds_app", "DB_APP_PASSWORD": app_pw,
        "DATABASE_URL": f"postgresql+psycopg://cds_app:{app_pw}@127.0.0.1:{pgp}/cds_hidrico",
        "DATABASE_OWNER_URL": f"postgresql+psycopg://cds_owner:{own_pw}@127.0.0.1:{pgp}/cds_hidrico",
        "INITIAL_ADMIN_USER": "superadmin", "INITIAL_ADMIN_PASSWORD": admin,
        "API_URL": f"http://127.0.0.1:{API_PORT}", "MLFLOW_TRACKING_URI": "",
        "GUEST_ACCESS": "1", "SESSION_TTL_MINUTES": "480", "SESSION_IDLE_MINUTES": "120",
    }
    env.write_text("".join(f"{k}={v}\n" for k, v in lines.items()), encoding="utf-8")
    print("Configuración de demostración generada (.env con secretos aleatorios)")


def load_demo_data() -> None:
    from backend.core.config import _load_dotenv
    _load_dotenv(ROOT / ".env")
    sys.path.insert(0, str(ROOT / "scripts"))
    import pg_local
    pg_local.init()
    pg_local.start()
    pg_local.createdb()
    psql = [pg_local.exe("psql"), "-h", "127.0.0.1", "-p", pg_local.PORT, "-U", "postgres", "-d", os.environ["DB_NAME"],
            "-v", "ON_ERROR_STOP=1", "-q"]
    pgenv = {**os.environ, "PGPASSWORD": os.environ["PG_SUPERUSER_PASSWORD"]}
    r = subprocess.run(psql + ["-tAc", "SELECT count(*) FROM information_schema.tables WHERE table_name='users'"],
                       capture_output=True, text=True, env=pgenv)
    if r.stdout.strip() == "1":
        r2 = subprocess.run(psql + ["-tAc", "SELECT count(*) FROM users"], capture_output=True, text=True, env=pgenv)
        if r2.stdout.strip() not in ("", "0"):
            print("Base de demostración ya cargada")
            return
    import init_db
    init_db.migrate()
    sql = gzip.decompress(DEMO_SQL.read_bytes())  # bytes: evita la conversión de saltos de línea en Windows
    r = subprocess.run(psql + ["-1"], input=sql, capture_output=True, env=pgenv)
    if r.returncode != 0:
        raise SystemExit("Error cargando los datos de demostración:\n" + r.stderr.decode("utf-8", "replace")[-3000:])
    # contraseña del superadministrador de esta instancia (la del volcado fue reemplazada por una inutilizable)
    from sqlalchemy import select

    from backend.core.database import session_scope
    from backend.models.entities import User
    from backend.security.passwords import hash_password
    with session_scope() as db:
        u = db.execute(select(User).where(User.username == os.environ.get("INITIAL_ADMIN_USER", "superadmin"))).scalar()
        if u is not None:
            u.password_hash = hash_password(os.environ["INITIAL_ADMIN_PASSWORD"])
            u.is_active = True
    init_db.seed_guest()
    # En la demo pública el invitado usa el rol «analista» (lectura de datos, EDA, evaluación y monitoreo;
    # puede ejecutar predicciones y generar reportes; no modifica datos, usuarios ni configuración).
    from backend.models.entities import Role
    role_code = os.environ.get("DEMO_GUEST_ROLE", "analista")
    with session_scope() as db:
        g = db.execute(select(User).where(User.username == os.environ.get("GUEST_USERNAME", "invitado"))).scalar()
        r = db.execute(select(Role).where(Role.code == role_code)).scalar()
        if g is not None and r is not None:
            g.roles = [r]
            g.is_active = True
    print(f"Datos de demostración cargados (invitado con rol «{role_code}»)")


def main() -> None:
    write_env()
    load_demo_data()
    py = sys.executable
    api = subprocess.Popen([py, "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", API_PORT], cwd=ROOT)
    import urllib.request
    for _ in range(120):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{API_PORT}/api/v1/health", timeout=2)
            break
        except Exception:  # noqa: BLE001
            if api.poll() is not None:
                raise SystemExit("La API terminó durante el arranque")
            time.sleep(1)
    print(f"API lista en 127.0.0.1:{API_PORT}; iniciando frontend en 0.0.0.0:{UI_PORT}")
    ui = [py, "-m", "streamlit", "run", "frontend/app.py", "--server.port", UI_PORT, "--server.address", "0.0.0.0",
          "--server.headless", "true", "--browser.gatherUsageStats", "false", "--server.enableXsrfProtection", "true"]
    if os.environ.get("DEMO_NO_EXEC"):
        subprocess.Popen(ui, cwd=ROOT)
        return
    os.execv(py, ui)


if __name__ == "__main__":
    main()
