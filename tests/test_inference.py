"""Pruebas obligatorias de la Fase 6 (inferencia individual). Unitarias con un artefacto pequeño determinista;
integración con los modelos de la BD de prueba (entrenados con semilla SINTÉTICA → sólo demostración)."""
from __future__ import annotations

import io
import json
from datetime import date

import numpy as np
import pandas as pd
import pytest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml.data.synthetic import generate
from ml.inference import individual as IND
from ml.preprocessing.features import FEATURES, FeatureBuilder
from tests.conftest import H

API = "/api/v1"
RULES = [{"rule_set": "spi_mckee_omm", "rule_id": f"d{k}", "version": "1.0", "task": "regresion", "variable": "spi3_pronosticado", "operator": "<=",
          "threshold": t, "category": c, "rank": k, "unit": "SPI", "source": "McKee et al. (1993); OMM-N.º 1090", "responsible": "equipo",
          "warnings": "visualización", "valid_from": None, "valid_to": None}
         for k, (t, c) in enumerate([(-1.0, "Sequía moderada"), (-1.5, "Sequía severa"), (-2.0, "Sequía extrema")], 1)]


def _bundle(task: str, conformal=True):
    obs = generate(seed=7)
    fb = FeatureBuilder(horizon=1, reference_end="2010-01-01").fit(obs)
    tab = fb.transform(obs).dropna(subset=["y_spi3", "spi3"])
    tr = tab[tab["date"] < "2010-01-01"]
    X, y = tr[FEATURES], (tr["y_drought"] if task == "clasificacion" else tr["y_spi3"])
    est = LogisticRegression(max_iter=2000) if task == "clasificacion" else Ridge()
    model = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("m", est)]).fit(X, y)
    rs = {f: {"q": np.nanquantile(X[f], np.linspace(0, 1, 11)).tolist()} for f in FEATURES}
    b = {"task": task, "horizon": 1, "features": FEATURES, "feature_builder": fb, "model": model, "background": X.sample(200, random_state=0),
         "reference_stats": rs, "test_start": "2010-01-01", "threshold": 0.3 if task == "clasificacion" else None,
         "conformal": {"q80": 0.6, "q95": 1.1, "metodo": "Conformal dividido con residuos OOF", "cobertura_prueba_80": 0.78, "cobertura_prueba_95": 0.94}
         if (conformal and task == "regresion") else None}
    return b, obs


@pytest.fixture(scope="module")
def reg():
    return _bundle("regresion")


@pytest.fixture(scope="module")
def cls():
    return _bundle("clasificacion")


# 1 y 2 ---------------------------------------------------------------------------------------
def test_contract_and_schema_validation(reg):
    b, obs = reg
    c = IND.contract(b)
    assert c["tarea"] == "regresion" and c["horizonte"] == 1 and c["variables"] == FEATURES and "TRU" in c["estaciones"]
    with pytest.raises(IND.ContractError, match="no espera"):
        IND.build_case(b, obs, "TRU", "2015-06-01", {"humedad_suelo": 0.3})
    with pytest.raises(IND.ContractError, match="no numérico"):
        IND.build_case(b, obs, "TRU", "2015-06-01", {"oni": "alto"})


# 3 -------------------------------------------------------------------------------------------
def test_future_predictors_and_target_rejected(reg):
    b, obs = reg
    for bad in ({"y_spi3": -1.2}, {"target_date": 1}):
        with pytest.raises(IND.ContractError, match="objetivo o información futura"):
            IND.build_case(b, obs, "TRU", "2015-06-01", bad)
    row1, _ = IND.build_case(b, obs, "TRU", "2015-06-01")
    future = obs.copy()
    future.loc[(future["station_code"] == "TRU") & (future["date"] > "2015-06-01"), "precip_mm"] = 999.0
    row2, _ = IND.build_case(b, future, "TRU", "2015-06-01")
    assert np.allclose(row1[FEATURES].astype(float).fillna(-9), row2[FEATURES].astype(float).fillna(-9))   # el futuro no entra
    with pytest.raises(IND.ContractError, match="No hay observaciones"):
        IND.build_case(b, obs, "TRU", "2031-01-01")


# 4, 5 y 9 ------------------------------------------------------------------------------------
def test_uses_fitted_pipeline_only_reproducible_and_no_interval_without_calibration(reg, monkeypatch):
    b, obs = reg
    row, _ = IND.build_case(b, obs, "HUA", "2016-03-01")
    monkeypatch.setattr(Pipeline, "fit", lambda *a, **k: (_ for _ in ()).throw(AssertionError("reajuste en inferencia")))
    r1 = IND.predict_case(b, row, RULES, {}, "HUA", "2016-03-01")
    r2 = IND.predict_case(b, row, RULES, {}, "HUA", "2016-03-01")
    assert r1["resultado"] == r2["resultado"] and r1["explicacion"]["contribuciones"] == r2["explicacion"]["contribuciones"]
    assert IND.input_hash("R", "a", "HUA", "2016-03-01", row, FEATURES) == IND.input_hash("R", "a", "HUA", "2016-03-01", row, FEATURES)
    assert r1["incertidumbre"]["tipo"].startswith("intervalo de PREDICCIÓN") and "no garantizada" in r1["incertidumbre"]["advertencia"]
    lo, hi = r1["incertidumbre"]["nivel_80"]
    assert lo < r1["resultado"]["valor"] < hi
    b2 = {**b, "conformal": None}
    r3 = IND.predict_case(b2, row, RULES, {}, "HUA", "2016-03-01", explain=False)
    assert r3["incertidumbre"]["tipo"] == "no disponible"                                   # sin calibración no hay intervalo


# 6 y 16 --------------------------------------------------------------------------------------
def test_applicability_out_of_range_unknown_station_and_demo(reg):
    b, obs = reg
    row, notes = IND.build_case(b, obs, "TRU", "2015-06-01", {"oni": 9.5})
    a = IND.applicability(row, b, synthetic=False, ref_date="2015-06-01")
    assert a["estado"].startswith("Precaución") and any(x["variable"].startswith("ONI actual") for x in a["fuera_de_rango"])
    assert "MARGINALES" in a["alcance"] and notes and "exploratorio" in notes[0]
    assert IND.applicability(row, b, synthetic=True, ref_date="2015-06-01")["estado"] == "No utilizable para operación: dataset de demostración"
    with pytest.raises(IND.ContractError, match="No evaluable: la estación"):
        IND.build_case(b, obs, "ZZZ", "2015-06-01")


# 7 y 12 --------------------------------------------------------------------------------------
def test_probabilities_valid_and_score_threshold_class_separated(cls):
    b, obs = cls
    row, _ = IND.build_case(b, obs, "BOL", "2016-08-01")
    r = IND.predict_case(b, row, RULES, {"calibracion": {"tipo": "probabilidad logística", "metodo": "regresión logística", "ece": 0.05}}, "BOL", "2016-08-01")
    res = r["resultado"]
    p = list(res["probabilidades"].values())
    assert all(0 <= v <= 1 for v in p) and sum(p) == pytest.approx(1.0)
    assert {"clase_positiva", "score_clase_positiva", "umbral", "origen_umbral", "clase_predicha", "tipo_score"} <= set(res)
    assert res["clase_predicha"] == int(res["score_clase_positiva"] >= res["umbral"]) and "OOF" in res["origen_umbral"]


# 8 -------------------------------------------------------------------------------------------
def test_severity_only_from_documented_rules():
    s = IND.apply_severity(RULES, "regresion", -1.7, "TRU", date(2025, 1, 1))
    assert s["categoria"] == "Sequía severa" and s["regla"]["rule_set"] == "spi_mckee_omm" and "McKee" in s["regla"]["source"]
    assert IND.apply_severity(RULES, "regresion", -0.3, "TRU", date(2025, 1, 1))["categoria"].startswith("Sin categoría")
    assert IND.apply_severity(RULES, "clasificacion", 0.9, "TRU", date(2025, 1, 1))["categoria"] == IND.SEVERITY_NONE
    assert IND.apply_severity([], "regresion", -3, "TRU", date(2025, 1, 1))["categoria"] == IND.SEVERITY_NONE
    expired = [{**RULES[0], "valid_to": date(2020, 1, 1)}]
    assert IND.apply_severity(expired, "regresion", -1.2, "TRU", date(2025, 1, 1))["categoria"] == IND.SEVERITY_NONE   # regla vencida
    dated = [{**r, "valid_from": date.today()} for r in RULES]                              # regla vigente desde hoy
    b, obs = _bundle("regresion")
    row, _ = IND.build_case(b, obs, "TRU", "2012-03-01")                                    # fecha de emisión pasada
    sev = IND.predict_case(b, row, dated, {}, "TRU", "2012-03-01", explain=False)["severidad"]
    assert sev["categoria"] != IND.SEVERITY_NONE                                             # la vigencia se evalúa al aplicar la regla
    from ml.inference.predictor import alert_level
    assert alert_level("clasificacion", 0.95, 0.3) == "ALERTA UMBRAL" and alert_level("regresion", -0.7) == "NORMAL"


# 11 ------------------------------------------------------------------------------------------
def test_visual_explanation_disabled_for_tabular(reg):
    from ml.vision.compat import capabilities
    c = capabilities(reg[0]["model"])
    assert not c["gradcampp"] and not c["atencion"]


# 10, 13, 14, 15 y 16 (API con la BD de prueba) -----------------------------------------------
def _prod(client, tokens):
    from sqlalchemy import select

    from backend.core.database import session_scope
    from backend.models.entities import ModelVersion
    with session_scope() as db:
        mv = db.execute(select(ModelVersion).where(ModelVersion.stage == "produccion")).scalars().first()
        if mv is None:
            pytest.skip("La BD de prueba no tiene modelos en producción (ejecute las pruebas «lento»)")
        return mv.id


def test_api_release_inference_audit_rbac_and_card(client, tokens):
    from docx import Document as Docx
    mvid = _prod(client, tokens)
    h = H(tokens["superadmin"])
    assert client.post(f"{API}/inference/releases", json={"model_version_id": mvid}, headers=H(tokens["analista"])).status_code == 403
    rel = client.post(f"{API}/inference/releases", json={"model_version_id": mvid}, headers=h).json()
    assert rel["estado"] == "experimental" and rel["sintetico"] and rel["certificacion"]["prueba"]
    ap = client.post(f"{API}/inference/releases/{rel['id']}/estado", json={"estado": "aprobado", "motivo": "intento de aprobar"}, headers=h)
    assert ap.status_code == 409 and "SINTÉTICOS" in ap.json()["detail"]                    # semilla nunca se aprueba
    st = client.get(f"{API}/inference/status", headers=H(tokens["analista"])).json()
    img = next(t for t in st["tareas"] if t["tarea"] == "imagen")
    assert img["disponible"] is False and "no disponible" in img["motivo"].lower()
    station = rel["certificacion"]["estaciones"][0]
    case = {"release_id": rel["id"], "station": station, "ref_date": "2018-06-01"}
    v = client.post(f"{API}/inference/validate", json=case, headers=H(tokens["analista"])).json()
    assert v["aplicabilidad"]["estado"] == "No utilizable para operación: dataset de demostración"
    assert client.post(f"{API}/inference/predict", json=case, headers=h).status_code == 422                       # requiere confirmación
    assert client.post(f"{API}/inference/predict", json={**case, "confirmar": True}, headers=H(tokens["consulta"])).status_code == 403
    assert client.post(f"{API}/inference/predict", json={**case, "confirmar": True, "overrides": {"y_spi3": 0}}, headers=h).status_code == 422
    r = client.post(f"{API}/inference/predict", json={**case, "confirmar": True}, headers=h)
    assert r.status_code == 201, r.text
    rec = r.json()
    assert rec["release"]["codigo"] == rel["codigo"] and rec["estado"] == "demostracion" and rec["advertencias"][0] == "DEMOSTRACIÓN — DATOS SINTÉTICOS"
    assert rec["explicacion"]["contribuciones"] and rec["hash_entrada"] and rec["inferencia_id"]
    assert client.get(f"{API}/inference/records/{rec['inferencia_id']}", headers=H(tokens["analista"])).json()["hash_entrada"] == rec["hash_entrada"]
    ev = client.get(f"{API}/audit", params={"module": "prediccion", "operation": "inferencia_individual", "size": 3}, headers=h).json()["items"]
    txt = json.dumps(ev)
    assert ev and rec["inferencia_id"] in txt and "Authorization" not in txt and "password" not in txt.lower() and len(txt) < 20000
    d = client.get(f"{API}/inference/records/{rec['inferencia_id']}/ficha.docx", headers=h)
    assert d.status_code == 200
    body = "\n".join(p.text for p in Docx(io.BytesIO(d.content)).paragraphs)
    assert "DEMOSTRACIÓN" in body and "Valores de entrada" in body and "Severidad" in body and "Límite:" in body and "Advertencias" in body
    assert client.get(f"{API}/inference/records/{rec['inferencia_id']}/ficha.pdf", headers=H(tokens["consulta"])).status_code == 403
    # artefacto alterado → no se carga
    from sqlalchemy import update

    from backend.core.config import get_settings
    from backend.models.entities import ModelRelease
    from sqlalchemy import create_engine
    eng = create_engine(get_settings().database_owner_url)
    with eng.begin() as cx:
        cx.execute(update(ModelRelease).where(ModelRelease.id == rel["id"]).values(signature="0" * 64))
    bad = client.post(f"{API}/inference/validate", json=case, headers=h)
    assert bad.status_code == 409 and "Firma" in bad.json()["detail"]
    _ = pd
