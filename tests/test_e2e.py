"""Flujo de extremo a extremo: entrenar 5 modelos → selección → predicción con explicación →
registro → reportes PDF/Word/Excel válidos → deriva → promoción y reversión de versiones."""
from __future__ import annotations

import io
import time
import zipfile

import pytest

from tests.conftest import H

API = "/api/v1"
pytestmark = pytest.mark.lento


def _train(client, tok, task):
    r = client.post(f"{API}/experiments", headers=H(tok), json={"task": task, "horizon": 1, "n_trials": 2, "cv_splits": 3, "loso": False,
                                                                 "name": f"e2e-{task}"})
    assert r.status_code == 202, r.text
    eid = r.json()["id"]
    for _ in range(900):
        e = client.get(f"{API}/experiments/{eid}", headers=H(tok)).json()
        if e["status"] in ("FINALIZADO", "ERROR"):
            break
        time.sleep(2)
    assert e["status"] == "FINALIZADO", e["message"]
    return eid


@pytest.fixture(scope="module")
def trained(client, tokens):
    tok = tokens["cientifico_datos"]
    return {"regresion": _train(client, tok, "regresion"), "clasificacion": _train(client, tok, "clasificacion")}


def test_experiment_results_complete(client, tokens, trained):
    for task, eid in trained.items():
        res = client.get(f"{API}/experiments/{eid}/results", headers=H(tokens["analista"])).json()
        assert set(res["modelos"]) == {"random_forest", "xgboost", "svm", "stacking", "voting"}
        assert res["seleccion"]["ganador"] in res["modelos"]
        assert "friedman" in res["pruebas_estadisticas"] and res["pruebas_estadisticas"]["diebold_mariano_cv"]
        assert res["explicabilidad"]["shap_global"]["importancia"]
        if task == "clasificacion":
            m = res["modelos"]["xgboost"]["prueba_metricas"]
            for k in ("accuracy", "precision", "recall", "especificidad", "f1", "balanced_accuracy", "mcc", "auc_roc", "average_precision", "brier"):
                assert k in m
            assert "mcnemar_cv" in res["pruebas_estadisticas"]
        else:
            assert "skill_vs_persistencia" in res["modelos"]["svm"]["prueba_metricas"]
            assert res["intervalos_conformales"]["q80"] > 0
    reg = client.get(f"{API}/models", headers=H(tokens["analista"])).json()
    assert sum(m["stage"] == "produccion" for m in reg) == 2  # un ganador desplegado por tarea


def test_predictions_with_explanation(client, tokens, trained):
    h = H(tokens["operador"])
    r = client.post(f"{API}/predictions", headers=h, json={"task": "regresion", "horizon": 1, "explain": True,
                                                           "items": [{"station_code": "HUA", "ref_date": "2020-03-01"}]})
    assert r.status_code == 200, r.text
    x = r.json()["resultados"][0]
    assert x["ok"] and x["interval_low"] < x["value"] < x["interval_high"]
    assert "causalidad" in x["explicacion"]["texto"] and x["advertencias"]
    det = client.get(f"{API}/predictions/{x['prediction_id']}", headers=H(tokens["consulta"])).json()
    assert det["explicacion"]["contribuciones"]["items"]
    assert det["observado"] is not None  # el mes objetivo ya existe en los datos → monitoreo con etiquetas reales
    lote = client.post(f"{API}/predictions", headers=h, json={"task": "clasificacion", "horizon": 1, "items": [], "explain": False}).json()
    assert len(lote["resultados"]) == 10 and all(0 <= r_["value"] <= 1 for r_ in lote["resultados"] if r_["ok"])
    bad = client.post(f"{API}/predictions", headers=h, json={"task": "regresion", "horizon": 1, "items": [{"station_code": "TRU", "ref_date": "1950-01-01"}]})
    assert bad.json()["resultados"][0]["ok"] is False
    ex = client.get(f"{API}/predictions-export", headers=h)
    assert ex.content[:2] == b"PK"


@pytest.mark.parametrize("rtype,user", [("operacional", "operador"), ("gestion", "analista"), ("cientifico", "cientifico_datos"),
                                        ("auditoria", "auditor")])
@pytest.mark.parametrize("fmt", ["pdf", "docx", "xlsx"])
def test_reports_valid_files(client, tokens, trained, rtype, user, fmt):
    h = H(tokens[user])
    r = client.post(f"{API}/reports", headers=h, json={"report_type": rtype, "fmt": fmt})
    assert r.status_code == 201, r.text
    b = client.get(f"{API}/reports/{r.json()['id']}/download", headers=h).content
    if fmt == "pdf":
        from pypdf import PdfReader
        text = "".join(p.extract_text() for p in PdfReader(io.BytesIO(b)).pages)
        assert "Fuente de datos" in text and "Conclusiones" in text
    elif fmt == "docx":
        from docx import Document
        assert "Responsable" in "\n".join(c.text for t in Document(io.BytesIO(b)).tables for row in t.rows for c in row.cells)
    else:
        from openpyxl import load_workbook
        assert zipfile.is_zipfile(io.BytesIO(b)) and "Portada" in load_workbook(io.BytesIO(b)).sheetnames


def test_drift_promote_rollback(client, tokens, trained):
    h = H(tokens["cientifico_datos"])
    d = client.post(f"{API}/monitoring/drift", headers=h, json={"task": "regresion", "horizon": 1}).json()
    assert len(d["variables"]) > 20 and "degradacion" in d
    reg = client.get(f"{API}/models", headers=h).json()
    cand = next(m for m in reg if m["task"] == "regresion" and m["stage"] == "candidato")
    assert client.post(f"{API}/models/{cand['id']}/promote", headers=h, json={"reason": "prueba"}).status_code == 200
    r = client.post(f"{API}/models/rollback", headers=h, json={"task": "regresion", "horizon": 1, "reason": "prueba"})
    assert r.status_code == 200
    prod = [m for m in client.get(f"{API}/models", headers=h).json() if m["task"] == "regresion" and m["stage"] == "produccion"]
    assert len(prod) == 1 and prod[0]["is_winner"]
    deps = client.get(f"{API}/deployments", headers=h).json()
    assert {"promover", "revertir"} <= {x["accion"] for x in deps}


def test_dashboard_real_data(client, tokens, trained):
    d = client.get(f"{API}/dashboard", headers=H(tokens["superadmin"])).json()
    assert d["predicciones"]["total"] > 0 and d["modelos_produccion"] and d["estado_actual"]
    c = client.get(f"{API}/dashboard", headers=H(tokens["consulta"])).json()
    assert "auditoria" not in c and "modelos_produccion" not in c  # dashboard diferenciado por rol


def test_backup(client, tokens, trained):
    r = client.post(f"{API}/admin/backup", headers=H(tokens["superadmin"]))
    assert r.status_code == 200, r.text
    assert r.json()["bytes"] > 10000
