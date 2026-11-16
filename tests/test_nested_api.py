"""Integración del entrenamiento anidado: RBAC, subproceso real con JSON Lines, persistencia y bitácora (PostgreSQL de prueba)."""
from __future__ import annotations

import io
import time
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from tests.conftest import H

API = "/api/v1"


def test_selector_blocks_unauthorized_users(client, tokens):
    assert client.get(f"{API}/nested/options", headers=H(tokens["consulta"])).status_code == 403
    assert client.get(f"{API}/nested/options", headers=H(tokens["auditor"])).status_code == 200          # sólo lectura
    body = {"source": "caudal", "dataset_id": 1, "task": "regresion", "horizon": 2, "target": "caudal_m3s", "models": ["ridge"],
            "primary_metric": "rmse", "trials": 1}
    assert client.post(f"{API}/nested/runs", json=body, headers=H(tokens["auditor"])).status_code == 403
    assert client.post(f"{API}/nested/runs", json=body, headers=H(tokens["consulta"])).status_code == 403
    assert client.post(f"{API}/nested/runs/xyz/cancel", headers=H(tokens["auditor"])).status_code == 403
    from backend.api.nested import _no_guest
    from backend.core.config import get_settings
    with pytest.raises(HTTPException) as e:
        _no_guest(SimpleNamespace(user=SimpleNamespace(username=get_settings().guest_username)))
    assert e.value.status_code == 403


def test_sensibilidad_solo_lectura_y_oculta_al_invitado(client, tokens):
    import json as _json

    from backend.api.nested import sensibilidad
    from backend.core.config import get_settings
    d = get_settings().artifacts_dir / "sensibilidad_pluviometros"
    d.mkdir(parents=True, exist_ok=True)
    (d / "resumen.json").write_text(_json.dumps({"descripcion": "prueba", "tareas": {}}), encoding="utf-8")
    assert client.get(f"{API}/nested/sensibilidad", headers=H(tokens["consulta"])).status_code == 403
    r = client.get(f"{API}/nested/sensibilidad", headers=H(tokens["auditor"]))
    assert r.status_code == 200 and r.json()["mismo_punto"]["descripcion"] == "prueba" and set(r.json()) == {"distancia", "mismo_punto"}
    assert client.get(f"{API}/nested/sensibilidad", params={"ruta": "../../.env"}, headers=H(tokens["auditor"])).json() == r.json()
    with pytest.raises(HTTPException) as e:
        sensibilidad(SimpleNamespace(user=SimpleNamespace(username=get_settings().guest_username)))
    assert e.value.status_code == 403


def test_boton_sensibilidad_permisos_y_validaciones(client, tokens):
    import json as _json
    import os as _os

    from backend.core.config import get_settings
    from backend.core.database import session_scope
    from backend.models.entities import Dataset
    d = get_settings().artifacts_dir / "sensibilidad"
    d.mkdir(parents=True, exist_ok=True)
    (d / "ejecucion.json").unlink(missing_ok=True)
    est = client.get(f"{API}/nested/sensibilidad/estado", headers=H(tokens["auditor"]))
    assert est.status_code == 200 and {"A", "B", "C"} <= set(est.json()["escenarios"])
    cands = client.get(f"{API}/nested/sensibilidad/candidatos", headers=H(tokens["superadmin"])).json()
    with session_scope() as db:
        synth = {v.id for x in db.query(Dataset).filter(Dataset.is_synthetic.is_(True)) for v in x.versions}
    assert not ({c["version_id"] for c in cands} & synth)                                  # nunca sintéticos
    assert client.post(f"{API}/nested/sensibilidad/ejecutar", json={"version_id": 1}, headers=H(tokens["auditor"])).status_code == 403
    if synth:
        r = client.post(f"{API}/nested/sensibilidad/ejecutar", json={"version_id": min(synth)}, headers=H(tokens["superadmin"]))
        assert r.status_code == 409 and "SINTÉTICOS" in r.json()["detail"]
    assert client.post(f"{API}/nested/sensibilidad/ejecutar", json={"version_id": 999999}, headers=H(tokens["superadmin"])).status_code == 404
    assert client.post(f"{API}/nested/sensibilidad/ejecutar", json={"version_id": 1, "ensayos": 99}, headers=H(tokens["superadmin"])).status_code == 422
    (d / "ejecucion.json").write_text(_json.dumps({"estado": "en_curso", "pid": _os.getpid(), "dataset": "X"}), encoding="utf-8")
    try:
        r = client.post(f"{API}/nested/sensibilidad/ejecutar", json={"version_id": 1}, headers=H(tokens["superadmin"]))
        assert r.status_code == 409 and "en curso" in r.json()["detail"]                    # una ejecución a la vez
    finally:
        (d / "ejecucion.json").unlink(missing_ok=True)


def test_full_run_through_subprocess(client, tokens):
    h = H(tokens["analista"])                       # el Analista puede iniciar entrenamientos según el RBAC
    sd = client.post(f"{API}/nested/hydro/seed", headers=H(tokens["superadmin"]))
    assert sd.status_code == 201, sd.text
    ds_id, sha = sd.json()["id"], sd.json()["sha256"]
    chk = client.post(f"{API}/nested/check", json={"source": "caudal", "dataset_id": ds_id, "task": "regresion", "horizon": 2}, headers=h).json()
    assert chk["evaluable"] and len(chk["externos"]) == 5 and all(len(v) == 3 for v in chk["internos"].values())
    body = {"source": "caudal", "dataset_id": ds_id, "task": "regresion", "horizon": 2, "target": "caudal_m3s", "models": ["ridge"],
            "primary_metric": "rmse", "trials": 1, "seed": 5}
    assert client.post(f"{API}/nested/runs", json={**body, "nested_5x3": False}, headers=h).status_code == 422
    assert client.post(f"{API}/nested/runs", json={**body, "trials": 4}, headers=h).status_code == 422
    assert client.post(f"{API}/nested/runs", json={**body, "target": "spi3"}, headers=h).status_code == 422
    r = client.post(f"{API}/nested/runs", json=body, headers=h)
    assert r.status_code == 202, r.text
    rid = r.json()["run_id"]
    assert client.post(f"{API}/nested/runs", json=body, headers=h).status_code == 409          # duplicado accidental bloqueado
    t0, st = time.time(), None
    while time.time() - t0 < 600:
        st = client.get(f"{API}/nested/runs/{rid}", headers=h).json()
        if st["estado"] in ("completed", "failed", "cancelled"):
            break
        time.sleep(2)
    assert st["estado"] == "completed", st.get("error")
    assert st["pliegues_completados"] == 5 and st["dataset_sha256"] == sha and st["externos"] == 5 and st["internos"] == 3
    assert st["resumen"]["modelos"]["ridge"]["resumen"]["valido"] is True
    assert st["versiones"]["python"] and st["usuario"] == "demo_analista"
    full = client.get(f"{API}/nested/runs/{rid}", params={"resultados": True}, headers=h).json()["resultados"]
    assert full["run_id"] == rid and full["datos"]["sha256"] == sha and len(full["modelos"]["ridge"]["pliegues"]) == 5
    assert any("SINTÉTICOS" in w for w in full["advertencias"])
    x = client.get(f"{API}/nested/runs/{rid}/report.xlsx", headers=h)
    assert x.status_code == 200 and x.content[:2] == b"PK"
    from openpyxl import load_workbook
    assert "Validacion_5x3" in load_workbook(io.BytesIO(x.content)).sheetnames
    r2 = client.post(f"{API}/nested/runs", json=body, headers=h)
    assert r2.status_code == 409 and r2.json()["detail"]["run_id"] == rid                     # ya completada: exige «repetir»
    ops = {e["operation"] for e in client.get(f"{API}/audit", params={"module": "anidado", "size": 200}, headers=H(tokens["superadmin"])).json()["items"]}
    assert {"crear_semilla_caudal", "entrenamiento_anidado_iniciado", "entrenamiento_anidado_finalizado", "exportar_reporte_anidado"} <= ops
    # ---- Fase 3: evaluación de la ejecución guardada (sin reentrenar), RBAC, registro y exportación
    ev = client.post(f"{API}/nested/evaluation/{rid}", json={}, headers=H(tokens["auditor"]))       # sólo lectura: permitido
    assert ev.status_code == 200, ev.text
    e = ev.json()
    assert e["integridad"]["pliegues_evaluables"] == 0 or e["run_id"] == rid
    assert len(e["por_pliegue"]["ridge"]) == 5 and e["sintetico"] is True
    assert client.post(f"{API}/nested/evaluation/{rid}", json={}, headers=H(tokens["consulta"])).status_code == 403
    assert client.post(f"{API}/nested/evaluation/{rid}/save", json={}, headers=H(tokens["auditor"])).status_code == 403
    assert client.post(f"{API}/nested/evaluation/{rid}/report.xlsx", json={}, headers=H(tokens["auditor"])).status_code == 403
    assert client.post(f"{API}/nested/evaluation/{rid}", json={"threshold_mode": "sensibilidad", "threshold": 0.5}, headers=h).status_code == 422
    sv = client.post(f"{API}/nested/evaluation/{rid}/save", json={}, headers=h)
    assert sv.status_code == 201
    lst = client.get(f"{API}/nested/evaluations", params={"run_id": rid}, headers=h).json()
    assert lst[0]["dataset_sha256"] == sha and lst[0]["sintetico"] is True
    rx = client.post(f"{API}/nested/evaluation/{rid}/report.xlsx", json={}, headers=h)
    assert rx.status_code == 200 and rx.content[:2] == b"PK"
    st2 = client.get(f"{API}/nested/runs/{rid}", headers=h).json()
    assert st2["estado"] == "completed" and st2["pliegues_completados"] == 5                  # la ejecución no se modificó
    ops = {x["operation"] for x in client.get(f"{API}/audit", params={"module": "anidado", "size": 200}, headers=H(tokens["superadmin"])).json()["items"]}
    assert {"evaluacion_iniciada", "evaluacion_guardada", "exportar_reporte_evaluacion"} <= ops
    items = client.get(f"{API}/audit", params={"module": "anidado", "operation": f"GET /api/v1/nested/runs/{rid}", "size": 50},
                       headers=H(tokens["superadmin"])).json()["items"]
    assert not [e for e in items if e["operation"] == f"GET /api/v1/nested/runs/{rid}"]       # el sondeo no satura la bitácora
    assert [e for e in items if e["operation"].endswith("report.xlsx")]                        # la descarga sí se registra
