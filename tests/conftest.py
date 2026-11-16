"""Configuración de pruebas.

Las pruebas de integración/API usan una base PostgreSQL SEPARADA (``<DB_NAME>_test``) que
se crea y migra automáticamente; requieren el servidor PostgreSQL en ejecución
(``python scripts/pg_local.py start``). Si no está disponible, se omiten con aviso."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ["ALLOW_SYNTHETIC"] = "1"      # las pruebas usan datos semilla sintéticos en la BD de prueba

from backend.core.config import _load_dotenv  # noqa: E402

_load_dotenv(ROOT / ".env")
if os.environ.get("DATABASE_URL") and not os.environ.get("DB_NAME", "").endswith("_test"):
    base = os.environ.get("DB_NAME", "cds_hidrico")
    test_db = base + "_test"
    os.environ["DB_NAME"] = test_db
    for k in ("DATABASE_URL", "DATABASE_OWNER_URL"):
        if os.environ.get(k):
            os.environ[k] = os.environ[k].rsplit("/", 1)[0] + "/" + test_db
    os.environ["ARTIFACTS_DIR"] = str(ROOT / "artifacts" / "_pruebas")
    os.environ["REPORTS_DIR"] = str(ROOT / "reports" / "_pruebas")
    os.environ["BACKUPS_DIR"] = str(ROOT / "backups" / "_pruebas")  # nunca mezclar respaldos de prueba con los reales
    os.environ["DATASETS_DIR"] = str(ROOT / "datasets" / "_pruebas")
    os.environ["MLFLOW_TRACKING_URI"] = ""


def _db_available() -> bool:
    try:
        import psycopg
        url = os.environ["DATABASE_OWNER_URL"].replace("postgresql+psycopg", "postgresql").rsplit("/", 1)[0] + "/postgres"
        url = url.replace(os.environ.get("DB_OWNER", "cds_owner") + ":" + os.environ.get("DB_OWNER_PASSWORD", ""), "postgres:" + os.environ.get("PG_SUPERUSER_PASSWORD", ""))
        psycopg.connect(url, connect_timeout=3).close()
        return True
    except Exception:  # noqa: BLE001
        return False


@pytest.fixture(scope="session")
def database():
    if not os.environ.get("DATABASE_URL") or not _db_available():
        pytest.skip("PostgreSQL no disponible para pruebas de integración")
    sys.path.insert(0, str(ROOT / "scripts"))
    import init_db
    import pg_local
    pg_local.createdb()
    store = ROOT / "artifacts" / "_pruebas" / "optuna" / "estudios.db"     # estudios Optuna de la BD de prueba anterior
    if store.exists():
        store.unlink()
    init_db.migrate()
    init_db.seed_reference()
    init_db.seed_admin()
    init_db.seed_demo_users("usuarios_demo_pruebas.txt")
    init_db.seed_data()
    return True


@pytest.fixture(scope="session")
def client(database):
    from fastapi.testclient import TestClient

    from backend.main import app
    with TestClient(app) as c:  # ejecuta el ciclo de vida (recuperación de procesos huérfanos)
        yield c


def _demo_password(user: str) -> str:
    pwd = None
    for line in (ROOT / "secrets" / "usuarios_demo_pruebas.txt").read_text(encoding="utf-8").splitlines():
        if line.startswith(user + "\t"):
            pwd = line.split("\t")[1]
    return pwd


@pytest.fixture(scope="session")
def tokens(client):
    out = {}
    r = client.post("/api/v1/auth/login", json={"username": "superadmin", "password": os.environ["INITIAL_ADMIN_PASSWORD"]})
    assert r.status_code == 200, r.text
    out["superadmin"] = r.json()["access_token"]
    for role in ("analista", "operador", "auditor", "consulta", "cientifico_datos"):
        r = client.post("/api/v1/auth/login", json={"username": f"demo_{role}", "password": _demo_password(f"demo_{role}")})
        assert r.status_code == 200, r.text
        out[role] = r.json()["access_token"]
    return out


def H(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}
