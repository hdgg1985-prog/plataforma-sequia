"""Administra una instancia local de PostgreSQL (initdb / start / stop / status / createdb).

Uso: python scripts/pg_local.py [init|start|stop|status|createdb]

En Docker Compose se usa el contenedor oficial postgres:16 y este script no es necesario.
Crea dos roles: el propietario del esquema (migraciones) y el rol de la aplicación con
privilegios mínimos (sin UPDATE/DELETE sobre la bitácora)."""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.core.config import _load_dotenv  # noqa: E402

_load_dotenv(ROOT / ".env")
BIN = Path(os.environ.get("PG_BIN_DIR", ""))
DATA = Path(os.environ.get("PG_DATA_DIR", ROOT / "database" / "pgdata"))
PORT = os.environ.get("PG_PORT", "5433")
LOG = ROOT / "database" / "postgres.log"


def exe(name: str) -> str:
    p = BIN / (name + ".exe") if (BIN / (name + ".exe")).exists() else BIN / name
    return str(p) if BIN.parts else name


def run(cmd: list[str], env: dict | None = None, check: bool = True) -> subprocess.CompletedProcess:
    e = {**os.environ, **(env or {})}
    r = subprocess.run(cmd, capture_output=True, text=True, env=e)
    if check and r.returncode != 0:
        raise SystemExit(f"Error ejecutando {Path(cmd[0]).name}: {r.stderr.strip() or r.stdout.strip()}")
    return r


def init() -> None:
    if (DATA / "PG_VERSION").exists():
        print("Clúster ya inicializado:", DATA)
        return
    DATA.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", delete=False, suffix=".pw", encoding="utf-8") as f:
        f.write(os.environ["PG_SUPERUSER_PASSWORD"])
        pwfile = f.name
    try:
        run([exe("initdb"), "-D", str(DATA), "-U", "postgres", "--pwfile", pwfile, "-A", "scram-sha-256", "-E", "UTF8",
             "--locale=C", "--no-instructions"])
    finally:
        os.unlink(pwfile)
    with open(DATA / "postgresql.conf", "a", encoding="utf-8") as f:
        # Los binarios empaquetados no incluyen la base tzdata: el servidor usa GMT (UTC),
        # y todas las columnas temporales son timestamptz.
        f.write(f"\nport = {PORT}\nlisten_addresses = '127.0.0.1'\n")
    print("Clúster inicializado en", DATA)


def start() -> None:
    if status(quiet=True):
        print("PostgreSQL ya está en ejecución")
        return
    # pg_ctl deja el servidor en segundo plano
    subprocess.Popen([exe("pg_ctl"), "-D", str(DATA), "-l", str(LOG), "-w", "start"], stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    for _ in range(60):
        if status(quiet=True):
            print(f"PostgreSQL en ejecución en 127.0.0.1:{PORT}")
            return
        time.sleep(1)
    raise SystemExit("PostgreSQL no inició; revise " + str(LOG))


def stop() -> None:
    r = run([exe("pg_ctl"), "-D", str(DATA), "-m", "fast", "stop"], check=False)
    print(r.stdout.strip() or r.stderr.strip())


def status(quiet: bool = False) -> bool:
    r = run([exe("pg_isready"), "-h", "127.0.0.1", "-p", PORT], check=False)
    if not quiet:
        print(r.stdout.strip())
    return r.returncode == 0


def psql(sql: str, db: str = "postgres") -> None:
    run([exe("psql"), "-h", "127.0.0.1", "-p", PORT, "-U", "postgres", "-d", db, "-v", "ON_ERROR_STOP=1", "-q", "-c", sql],
        env={"PGPASSWORD": os.environ["PG_SUPERUSER_PASSWORD"]})


def createdb() -> None:
    name, owner, app = os.environ["DB_NAME"], os.environ["DB_OWNER"], os.environ["DB_APP_USER"]
    q = lambda s: s.replace("'", "''")  # noqa: E731
    psql(f"""DO $$BEGIN
      IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname='{owner}') THEN
        CREATE ROLE {owner} LOGIN PASSWORD '{q(os.environ["DB_OWNER_PASSWORD"])}'; END IF;
      IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname='{app}') THEN
        CREATE ROLE {app} LOGIN PASSWORD '{q(os.environ["DB_APP_PASSWORD"])}'; END IF;
    END$$;""")
    r = run([exe("psql"), "-h", "127.0.0.1", "-p", PORT, "-U", "postgres", "-tAc", f"SELECT 1 FROM pg_database WHERE datname='{name}'"],
            env={"PGPASSWORD": os.environ["PG_SUPERUSER_PASSWORD"]})
    if r.stdout.strip() != "1":
        psql(f"CREATE DATABASE {name} OWNER {owner} ENCODING 'UTF8'")
    psql(f"""REVOKE ALL ON DATABASE {name} FROM PUBLIC;
             GRANT CONNECT ON DATABASE {name} TO {app};
             REVOKE CREATE ON SCHEMA public FROM PUBLIC;
             GRANT USAGE ON SCHEMA public TO {app};
             ALTER SCHEMA public OWNER TO {owner};
             ALTER DEFAULT PRIVILEGES FOR ROLE {owner} IN SCHEMA public GRANT SELECT, INSERT, UPDATE, DELETE ON TABLES TO {app};
             ALTER DEFAULT PRIVILEGES FOR ROLE {owner} IN SCHEMA public GRANT USAGE, SELECT ON SEQUENCES TO {app};""", db=name)
    print(f"Base {name} lista (propietario {owner}, aplicación {app})")


if __name__ == "__main__":
    action = sys.argv[1] if len(sys.argv) > 1 else "status"
    {"init": init, "start": start, "stop": stop, "status": status, "createdb": createdb}[action]()
