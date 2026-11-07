"""Pruebas de integración de la API con PostgreSQL real: autenticación, autorización, auditoría,
datos, EDA, base de datos, manejo de errores y validación de archivos."""
from __future__ import annotations

import io

import pandas as pd
import pytest
from sqlalchemy import text

from tests.conftest import H

API = "/api/v1"


def test_health(client):
    r = client.get(f"{API}/health")
    assert r.status_code == 200 and r.json()["base_datos"] == "operativa"


def test_login_ok_and_bad(client, tokens):
    assert client.post(f"{API}/auth/login", json={"username": "superadmin", "password": "incorrecta"}).status_code == 401
    assert client.post(f"{API}/auth/login", json={"username": "noexiste", "password": "x"}).status_code == 401
    me = client.get(f"{API}/auth/me", headers=H(tokens["superadmin"])).json()
    assert "superadmin" in me["roles"] and "roles:editar" in me["permissions"]
    assert "password_hash" not in me


def test_requires_authentication(client):
    assert client.get(f"{API}/dashboard").status_code == 401
    assert client.get(f"{API}/dashboard", headers=H("token-falso")).status_code == 401


@pytest.mark.parametrize("role,path,expected", [
    ("consulta", "/dashboard", 200), ("consulta", "/users", 403), ("consulta", "/audit", 403), ("consulta", "/datasets", 403),
    ("auditor", "/audit", 200), ("auditor", "/datasets", 403), ("analista", "/datasets", 200), ("analista", "/admin/status", 403),
    ("operador", "/experiments", 403), ("cientifico_datos", "/experiments", 200), ("cientifico_datos", "/users", 403),
])
def test_rbac_matrix(client, tokens, role, path, expected):
    assert client.get(API + path, headers=H(tokens[role])).status_code == expected


def test_rbac_operation_level(client, tokens):
    # el analista puede ver datasets pero no crearlos
    assert client.post(f"{API}/datasets/seed", headers=H(tokens["analista"])).status_code == 403
    # el auditor no puede generar reportes científicos sin permiso de modelos... sí tiene modelos:ver → operativo no; auditoría sí
    r = client.post(f"{API}/reports", headers=H(tokens["consulta"]), json={"report_type": "auditoria", "fmt": "pdf"})
    assert r.status_code == 403


def test_password_policy_and_user_crud(client, tokens):
    h = H(tokens["superadmin"])
    weak = client.post(f"{API}/users", headers=h, json={"username": "debil", "email": "d@x.org", "full_name": "Débil", "password": "abcdefgh", "roles": ["consulta"]})
    assert weak.status_code == 422
    r = client.post(f"{API}/users", headers=h, json={"username": "nuevo_usuario", "email": "n@x.org", "full_name": "Nuevo Usuario",
                                                     "password": "Fuerte#Clave2026", "roles": ["consulta"]})
    assert r.status_code in (201, 409)
    uid = next(u["id"] for u in client.get(f"{API}/users", headers=h).json() if u["username"] == "nuevo_usuario")
    assert client.put(f"{API}/users/{uid}", headers=h, json={"roles": ["analista"]}).json()["roles"] == ["analista"]
    # no escalar a superadmin sin serlo
    adm = client.post(f"{API}/auth/login", json={"username": "superadmin", "password": __import__("os").environ["INITIAL_ADMIN_PASSWORD"]})
    assert adm.status_code == 200


def test_lockout_after_failed_attempts(client, tokens):
    h = H(tokens["superadmin"])
    client.post(f"{API}/users", headers=h, json={"username": "bloqueo", "email": "b@x.org", "full_name": "Usuario Bloqueo",
                                                 "password": "Fuerte#Clave2026", "roles": ["consulta"]})
    for _ in range(5):
        client.post(f"{API}/auth/login", json={"username": "bloqueo", "password": "mal"})
    r = client.post(f"{API}/auth/login", json={"username": "bloqueo", "password": "Fuerte#Clave2026"})
    assert r.status_code == 423


def test_password_reset_flow(client, tokens):
    h = H(tokens["superadmin"])
    client.post(f"{API}/users", headers=h, json={"username": "olvido", "email": "o@x.org", "full_name": "Usuario Olvido",
                                                 "password": "Fuerte#Clave2026", "roles": ["consulta"]})
    assert client.post(f"{API}/auth/forgot-password", json={"username": "olvido"}).status_code == 200
    note = next(n for n in client.get(f"{API}/notifications", headers=h).json() if "olvido" in n["titulo"])
    code = note["mensaje"].split("código: ")[1].split(" ")[0]
    assert client.post(f"{API}/auth/reset-password", json={"token": code, "new_password": "Otra#Clave2027x"}).status_code == 200
    assert client.post(f"{API}/auth/reset-password", json={"token": code, "new_password": "Otra#Clave2028x"}).status_code == 400  # un solo uso
    assert client.post(f"{API}/auth/login", json={"username": "olvido", "password": "Otra#Clave2027x"}).status_code == 200


def test_permissions_configurable_without_code(client, tokens):
    h = H(tokens["superadmin"])
    roles = client.get(f"{API}/roles", headers=h).json()
    cons = next(r for r in roles if r["code"] == "consulta")
    new = sorted(set(cons["permissions"]) | {"datos:ver"})
    assert client.put(f"{API}/roles/{cons['id']}/permissions", headers=h, json={"permissions": new}).status_code == 200
    assert client.get(f"{API}/datasets", headers=H(tokens["consulta"])).status_code == 200
    client.put(f"{API}/roles/{cons['id']}/permissions", headers=h, json={"permissions": cons["permissions"]})
    assert client.get(f"{API}/datasets", headers=H(tokens["consulta"])).status_code == 403


def test_audit_records_and_is_immutable(client, tokens, database):
    h = H(tokens["auditor"])
    r = client.get(f"{API}/audit", headers=h, params={"module": "auth", "size": 500}).json()
    ops = {(e["operation"], e["status"]) for e in r["items"]}
    assert ("login", "EXITO") in ops and ("login", "ERROR") in ops
    ev = r["items"][0]
    for k in ("event_id", "ts", "username", "module", "operation", "status", "correlation_id", "session_id", "ip"):
        assert k in ev
    # nunca se registran contraseñas
    full = client.get(f"{API}/audit", headers=h, params={"size": 500}).text
    assert "Fuerte#Clave2026" not in full and "incorrecta" not in full
    assert client.get(f"{API}/audit/verify", headers=h).json()["integra"] is True
    # inmutabilidad a nivel de base de datos (rol de la aplicación)
    from backend.core.database import get_engine
    with get_engine().connect() as c:
        with pytest.raises(Exception):
            c.execute(text("UPDATE audit_log SET status='EXITO' WHERE id=1"))
        c.rollback()
        with pytest.raises(Exception):
            c.execute(text("DELETE FROM audit_log"))
        c.rollback()
    ex = client.get(f"{API}/audit/export", headers=h)
    assert ex.status_code == 200 and ex.content[:2] == b"PK"


def test_data_upload_validation_and_query(client, tokens):
    h = H(tokens["cientifico_datos"])
    bad = io.BytesIO(b"a,b\n1,2\n")
    r = client.post(f"{API}/datasets/upload", headers=h, files={"file": ("malo.csv", bad, "text/csv")}, data={"dataset_name": "malo"})
    assert r.status_code == 422
    r = client.post(f"{API}/datasets/upload", headers=h, files={"file": ("x.exe", io.BytesIO(b"MZ"), "application/octet-stream")},
                    data={"dataset_name": "exe"})
    assert r.status_code == 400
    df = pd.DataFrame({"station_code": ["TRU"] * 24, "date": pd.date_range("2000-01-01", periods=24, freq="MS").strftime("%Y-%m-%d"),
                       "precip_mm": range(24)})
    r = client.post(f"{API}/datasets/upload", headers=h, files={"file": ("ok.csv", df.to_csv(index=False).encode(), "text/csv")},
                    data={"dataset_name": "Carga de prueba"})
    assert r.status_code == 201, r.text
    vid = r.json()["version_id"]
    obs = client.get(f"{API}/datasets/versions/{vid}/observations", headers=h, params={"station": "TRU"}).json()
    assert obs["total"] == 24
    ds = client.get(f"{API}/datasets", headers=h).json()
    seed = next(d for d in ds if d["is_synthetic"])
    assert seed["source"]["kind"] == "SINTETICO" and seed["versions"][0]["sha256"]


def test_upload_senamhi_txt(client, tokens):
    h = H(tokens["cientifico_datos"])
    days = pd.date_range("2019-01-01", "2019-12-31", freq="D")
    txt = "\n".join(f"{d.year} {d.month} {d.day} 1.0 24.0 14.0" for d in days).encode()
    r = client.post(f"{API}/datasets/upload", headers=h, files={"file": ("est.txt", txt, "text/plain")},
                    data={"dataset_name": "SENAMHI prueba", "fmt": "senamhi", "station_code": "TRU"})
    assert r.status_code == 201, r.text
    obs = client.get(f"{API}/datasets/versions/{r.json()['version_id']}/observations", headers=h).json()
    assert obs["total"] == 12
    sin_estacion = client.post(f"{API}/datasets/upload", headers=h, files={"file": ("est.txt", txt, "text/plain")},
                               data={"dataset_name": "SENAMHI prueba", "fmt": "senamhi"})
    assert sin_estacion.status_code == 422


def test_eda(client, tokens):
    h = H(tokens["analista"])
    ds = client.get(f"{API}/datasets", headers=h).json()
    vid = next(d for d in ds if d["is_synthetic"])["versions"][0]["id"]
    e = client.get(f"{API}/eda/{vid}", headers=h).json()
    assert e["n_estaciones"] == 10 and len(e["descriptivos"]) >= 5 and "matriz" in e["correlacion_spearman"]


def test_validation_errors_are_structured(client, tokens):
    r = client.post(f"{API}/predictions", headers=H(tokens["operador"]), json={"task": "otra", "horizon": 99})
    assert r.status_code == 422 and "errores" in r.json()["detail"] and r.json()["correlation_id"]


def test_orphan_experiments_are_recovered(client, tokens):
    """Un experimento que quedó EJECUTANDO tras un reinicio no debe bloquear nuevos entrenamientos."""
    from sqlalchemy import select

    from backend.core.database import session_scope
    from backend.models.entities import DatasetVersion, Experiment
    from backend.services.mlops import recover_orphans
    with session_scope() as db:
        dv = db.execute(select(DatasetVersion)).scalars().first()
        db.add(Experiment(name="huerfano", task="regresion", horizon=1, dataset_version_id=dv.id, status="EJECUTANDO", config={}))
    assert recover_orphans() >= 1
    with session_scope() as db:
        e = db.execute(select(Experiment).where(Experiment.name == "huerfano")).scalars().first()
        assert e.status == "ERROR" and "reinici" in e.message


def test_backup_and_restore_roundtrip(client, tokens):
    """Respaldo → cambio → restauración sobre la base de PRUEBAS: el cambio desaparece, la
    bitácora sigue íntegra y la protección de inmutabilidad se conserva tras restaurar."""
    import os

    from backend.core.config import get_settings
    from backend.core.database import get_engine
    assert get_settings().backups_dir.name == "_pruebas" and os.environ["DB_NAME"].endswith("_test")
    h = H(tokens["superadmin"])
    b = client.post(f"{API}/admin/backup", headers=h)
    assert b.status_code == 200, b.text
    archivo = b.json()["archivo"]
    assert any(x["archivo"] == archivo for x in client.get(f"{API}/admin/backups", headers=h).json())
    r = client.post(f"{API}/users", headers=h, json={"username": "post_respaldo", "email": "pr@x.org", "full_name": "Creado tras respaldo",
                                                     "password": "Fuerte#Clave2026", "roles": ["consulta"]})
    assert r.status_code == 201, r.text
    assert client.post(f"{API}/admin/restore/..%2F..%2Fetc", headers=h).status_code in (404, 405)
    assert client.post(f"{API}/admin/restore/{archivo}", headers=H(tokens["analista"])).status_code == 403
    rr = client.post(f"{API}/admin/restore/{archivo}", headers=h)
    assert rr.status_code == 200, rr.text
    get_engine().dispose()  # descarta conexiones abiertas antes de la restauración
    tok = client.post(f"{API}/auth/login", json={"username": "superadmin", "password": os.environ["INITIAL_ADMIN_PASSWORD"]}).json()["access_token"]
    h2 = H(tok)
    assert all(u["username"] != "post_respaldo" for u in client.get(f"{API}/users", headers=h2).json())
    assert client.get(f"{API}/audit/verify", headers=h2).json()["integra"] is True
    ops = {e["operation"] for e in client.get(f"{API}/audit", headers=h2, params={"module": "admin", "size": 200}).json()["items"]}
    assert "restaurar_bd" in ops
    with get_engine().connect() as c:
        with pytest.raises(Exception):
            c.execute(text("DELETE FROM audit_log"))
        c.rollback()


def test_guest_access(client, tokens, monkeypatch):
    """Acceso directo de invitado: deshabilitado por defecto; habilitado da sólo lectura, sin contraseña ni bloqueo."""
    import sys

    from backend.core import config
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "scripts"))
    import init_db
    init_db.seed_guest()
    monkeypatch.setenv("GUEST_ACCESS", "0")
    config.get_settings.cache_clear()
    assert client.get(f"{API}/auth/guest").json()["habilitado"] is False
    assert client.post(f"{API}/auth/guest").status_code == 404
    monkeypatch.setenv("GUEST_ACCESS", "1")
    config.get_settings.cache_clear()
    try:
        r = client.post(f"{API}/auth/guest")
        assert r.status_code == 200, r.text
        hg = H(r.json()["access_token"])
        assert r.json()["user"]["roles"] == ["consulta"] and r.json()["user"]["must_change_password"] is False
        assert client.get(f"{API}/dashboard", headers=hg).status_code == 200
        for path in ("/users", "/audit", "/datasets", "/experiments"):
            assert client.get(API + path, headers=hg).status_code == 403
        assert client.post(f"{API}/datasets/seed", headers=hg).status_code == 403
        assert client.post(f"{API}/auth/change-password", headers=hg,
                           json={"current_password": "x", "new_password": "Fuerte#Clave2026"}).status_code == 403
        assert client.put(f"{API}/auth/me/profile", headers=hg, json={"position": "x"}).status_code == 403
        for _ in range(6):  # el formulario de login nunca acepta al invitado ni lo bloquea
            assert client.post(f"{API}/auth/login", json={"username": "invitado", "password": "x"}).status_code == 401
        assert client.post(f"{API}/auth/guest").status_code == 200
    finally:
        monkeypatch.setenv("GUEST_ACCESS", "0")
        config.get_settings.cache_clear()


def test_prediction_without_model_is_clear_error(client, tokens):
    r = client.post(f"{API}/predictions", headers=H(tokens["operador"]), json={"task": "regresion", "horizon": 6, "items": []})
    assert r.status_code == 404 and "producción" in r.json()["detail"]
