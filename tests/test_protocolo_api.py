"""Integración del protocolo 70/15/15: RBAC, vista previa, subproceso real, resultados, registro y bitácora.

Usa la base PostgreSQL de prueba con la semilla sintética (ALLOW_SYNTHETIC=1 en conftest): las métricas no significan nada.
"""
from __future__ import annotations

import time

from tests.conftest import H

API = "/api/v1/protocolo"


def _version_semilla(client, token) -> int:
    vs = client.get(f"{API}/opciones", headers=H(token)).json()["versiones"]
    return vs[0]["id"]


def _cuerpo(vid: int, **extra) -> dict:
    return {"version_entrada": vid, "version_objetivo": None, "fin_periodo": "2024-12-01",
            "particion": {"modo": "anclado", "inicio_prueba": "2015-01-01", "horizonte": 1, "embargo": 2},
            "cv": {"n_pliegues": 3, "frac_inicial": 0.4}, **extra}


def test_permisos(client, tokens):
    assert client.get(f"{API}/opciones", headers=H(tokens["consulta"])).status_code == 403
    assert client.get(f"{API}/opciones", headers=H(tokens["operador"])).status_code == 403
    assert client.get(f"{API}/opciones", headers=H(tokens["auditor"])).status_code == 200
    vid = _version_semilla(client, tokens["superadmin"])
    body = _cuerpo(vid, modelos=["random_forest"], ensayos={"random_forest": 2})
    assert client.post(f"{API}/ejecuciones", json=body, headers=H(tokens["auditor"])).status_code == 403
    assert client.post(f"{API}/ejecuciones", json=body, headers=H(tokens["analista"])).status_code == 403
    assert client.post(f"{API}/ejecuciones/xyz/cancelar", headers=H(tokens["auditor"])).status_code == 403


def test_vista_previa_y_validaciones(client, tokens):
    t = H(tokens["cientifico_datos"])
    vid = _version_semilla(client, tokens["cientifico_datos"])
    r = client.post(f"{API}/vista-previa", json=_cuerpo(vid), headers=t)
    assert r.status_code == 200, r.text
    v = r.json()
    p = v["particion"]
    assert p["prueba"]["inicio"] == "2015-01-01" and p["brecha_meses"] == 3 and len(v["pliegues"]) == 3
    assert p["entrenamiento"]["objetivo_fin"] < p["validacion"]["inicio"]          # sin fuga
    assert v["tabla"]["fin_ajuste_spi"] == p["validacion"]["inicio"]               # SPI ajustado solo con entrenamiento
    malo = _cuerpo(vid)
    malo["particion"]["frac_prueba"] = 0.30
    assert client.post(f"{API}/vista-previa", json=malo, headers=t).status_code == 422
    assert client.post(f"{API}/ejecuciones", json=_cuerpo(vid, modelos=["voting", "svm"]), headers=t).status_code == 422


def test_ejecucion_completa_registro_y_bitacora(client, tokens):
    t = H(tokens["cientifico_datos"])
    vid = _version_semilla(client, tokens["cientifico_datos"])
    body = _cuerpo(vid, modelos=["random_forest", "svm"], ensayos={"random_forest": 2, "svm": 2}, n_bootstrap=50, shap=False,
                   etiqueta="prueba_api", repetir=True, version_juez=vid)
    r = client.post(f"{API}/ejecuciones", json=body, headers=t)
    assert r.status_code == 202, r.text
    run = r.json()
    assert run["humo"] is True
    rid = run["run_id"]
    for _ in range(300):
        d = client.get(f"{API}/ejecuciones/{rid}", headers=t).json()
        if d["estado"] not in ("queued", "running"):
            break
        assert d["resumen"] is None                                  # sin métricas mientras corre
        time.sleep(2)
    assert d["estado"] == "completed", d.get("error")
    assert d["resumen"]["ganador"] in ("random_forest", "svm")
    assert d["resumen"]["adopcion_base"] == "juez" and d["resumen"]["n_pares_juez"] > 0
    mj = client.get(f"{API}/ejecuciones/{rid}/archivo/metricas_prueba_juez.csv", headers=t).json()
    assert "ss_climatologia" in mj["columns"]
    cv = client.get(f"{API}/ejecuciones/{rid}/archivo/cv_rmse_pliegues.csv", headers=t).json()
    assert set(cv["columns"]) >= {"random_forest", "svm"} and len(cv["data"]) == 3
    assert client.get(f"{API}/ejecuciones/{rid}/archivo/..%2F..%2F.env", headers=t).status_code == 404
    z = client.get(f"{API}/ejecuciones/{rid}/zip", headers=t)
    assert z.status_code == 200 and z.content[:2] == b"PK"
    reg = client.post(f"{API}/ejecuciones/{rid}/registrar", json={}, headers=t)
    assert reg.status_code == 201, reg.text
    assert reg.json()["etapa"] == "candidato" and "humo" in reg.json()["aviso"]
    # El artefacto registrado es compatible con la inferencia de la plataforma
    from backend.core.database import session_scope
    from backend.models.entities import AuditLog, ModelVersion
    from backend.services.datasets import load_observations
    from ml.inference.predictor import build_rows, load_bundle, predict_rows
    with session_scope() as db:
        mv = db.get(ModelVersion, reg.json()["model_version_id"])
        bundle = load_bundle(mv.artifact_path, mv.sha256)
        obs = load_observations(db, vid)
        ops = {a.operation for a in db.query(AuditLog).filter(AuditLog.module == "protocolo").all()}
    last = obs["date"].max()
    rows = build_rows(bundle, obs, [(s, last) for s in sorted(obs["station_code"].unique())[:2]])
    out = predict_rows(bundle, rows, explain=False)
    assert any(o["ok"] for o in out) and all("probability" in o for o in out if o["ok"])
    assert {"protocolo_iniciado", "protocolo_finalizado", "protocolo_modelo_registrado"} <= ops
    # una configuración idéntica ya completada exige marcar «repetir»
    body["repetir"] = False
    assert client.post(f"{API}/ejecuciones", json=body, headers=t).status_code == 409
