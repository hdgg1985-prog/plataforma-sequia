"""Pruebas obligatorias de la Fase 3 (evaluación) con resultados deterministas pequeños; sin entrenamiento."""
from __future__ import annotations

import copy
import io

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score, precision_score, recall_score

from ml.evaluation import nested_eval as NE
from ml.evaluation.eval_outputs import document, figures, tables


def make_res(task="clasificacion", models=("a", "b", "c"), n_per=40, synthetic=True, seed=0, drop_fold=None):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-06", periods=5 * n_per // 2, freq="W-MON")
    out = {"run_id": "aaaaaaaa-0000-0000-0000-000000000001", "estado": "completado",
           "configuracion": {"task": task, "target": "riesgo_caudal_bajo" if task == "clasificacion" else "caudal_m3s", "horizon": 2,
                             "model": ",".join(models), "trials": 20, "seed": 1, "primary_metric": "roc_auc" if task == "clasificacion" else "rmse"},
           "datos": {"sha256": "f" * 64, "sintetico": synthetic, "nombre": "fixture", "unidad": "m³/s" if task == "regresion" else "clase", "periodo": "semana(s)"},
           "modelos": {}}
    y_all = {}
    for k in range(1, 6):
        ds = dates[(k - 1) * n_per // 2: k * n_per // 2]
        rows = [(st, d) for d in ds for st in ("S1", "S2")]
        y_all[k] = (rng.random(len(rows)) < 0.3).astype(int) if task == "clasificacion" else rng.gamma(3, 4, len(rows))
        y_all[k] = (y_all[k], rows)
    for j, m in enumerate(models):
        folds = []
        for k in range(1, 6):
            if drop_fold and m == drop_fold[0] and k == drop_fold[1]:
                continue
            y, rows = y_all[k]
            preds = []
            for (st, d), yy in zip(rows, y):
                if task == "clasificacion":
                    s = float(np.clip(0.2 + 0.5 * yy + rng.normal(0, 0.25 + 0.05 * j), 0, 1))
                    preds.append({"fecha": str(d.date()), "fecha_objetivo": str((d + pd.DateOffset(weeks=2)).date()), "estacion": st, "y": int(yy),
                                  "puntaje": s, "prediccion": int(s >= 0.45), "persistencia": float(yy * 0.6 + rng.random() * 0.4), "climatologia": 0.3})
                else:
                    preds.append({"fecha": str(d.date()), "fecha_objetivo": str((d + pd.DateOffset(weeks=2)).date()), "estacion": st, "y": float(yy),
                                  "prediccion": float(yy + rng.normal(0.5 * j, 2)), "persistencia": float(yy + rng.normal(0, 4)), "climatologia": 12.0})
            dfp = pd.DataFrame(preds)
            met = ({"roc_auc": float(__import__("sklearn.metrics", fromlist=["roc_auc_score"]).roc_auc_score(dfp["y"], dfp["puntaje"])), "brier": 0.1}
                   if task == "clasificacion" else {"rmse": float(np.sqrt(((dfp["prediccion"] - dfp["y"]) ** 2).mean()))})
            folds.append({"pliegue": k, "validacion_desde": str(rows[0][1].date()), "validacion_hasta": str(rows[-1][1].date()), "umbral": 0.45 if task == "clasificacion" else None,
                          "probabilidad_calibrada": task == "clasificacion", "tipo_puntaje": "probabilidad" if task == "clasificacion" else None,
                          "origen_umbral": "predicciones OOF internas", "horizonte": 2, "mejor_valor_interno": 0.9, "mejores_parametros": {"C": 1.0},
                          "metricas": met, "referencias": {}, "predicciones": preds})
        out["modelos"][m] = {"etiqueta": m, "estado": "completado" if len(folds) == 5 else "incompleto", "pliegues": folds}
    return out


# 1 y 2 ---------------------------------------------------------------------------------------
def test_consumes_only_saved_external_results_and_never_refits(monkeypatch):
    import optuna

    import ml.nested.models as MM
    monkeypatch.setattr(MM, "make", lambda *a, **k: (_ for _ in ()).throw(AssertionError("reentrenó")))
    monkeypatch.setattr(optuna, "create_study", lambda *a, **k: (_ for _ in ()).throw(AssertionError("Optuna")))
    res = make_res()
    out = NE.evaluate(res)
    for m in out["por_pliegue"]:
        for r in out["por_pliegue"][m]:
            assert r["umbral"] == 0.45                                   # umbral registrado (OOF interno), no reoptimizado
            assert "Fase 2" in r["origen_umbral"] or "OOF" in r["origen_umbral"]
            assert "mejor_valor_interno (Optuna, no externo)" in r      # lo interno se rotula como tal
    assert not out["sensibilidad_exploratoria"]
    sens = NE.evaluate(res, threshold_mode="sensibilidad", threshold=0.7)
    assert sens["sensibilidad_exploratoria"] and any("SENSIBILIDAD" in w for w in sens["advertencias"])
    assert sens["configuracion_fase2"] == out["configuracion_fase2"]      # la configuración registrada se conserva


# 3 y 4 ---------------------------------------------------------------------------------------
def test_provenance_and_completed_fold_count():
    res = make_res(drop_fold=("b", 3))
    df = NE.tidy(res)
    assert {"run_id", "modelo", "pliegue", "horizonte", "estacion", "fecha", "fecha_objetivo"} <= set(df.columns)
    assert df["run_id"].eq(res["run_id"]).all() and df["horizonte"].eq(2).all() and df[["estacion", "fecha"]].notna().all().all()
    out = NE.evaluate(res)
    comp = {r["modelo"]: r for r in out["completitud"]}
    assert comp["a"]["pliegues_guardados"] == 5 and comp["b"]["pliegues_guardados"] == 4
    ctl = {c["control"]: c for c in out["integridad"]["controles"]}
    assert ctl["b: pliegues externos completos"]["estado"] == "advertencia" and "4 de 5" in ctl["b: pliegues externos completos"]["detalle"]


# 5 -------------------------------------------------------------------------------------------
def test_binary_metrics_reference_example():
    y = [1, 1, 1, 0, 0, 0, 0, 0]
    s = [0.9, 0.8, 0.3, 0.7, 0.2, 0.1, 0.4, 0.05]
    m = NE.binary_metrics(y, s, 0.5, calibrated=True)
    assert m["confusion"] == {"tn": 4, "fp": 1, "fn": 1, "tp": 2}
    assert m["precision"] == pytest.approx(2 / 3) and m["recall"] == pytest.approx(2 / 3) and m["specificity"] == pytest.approx(0.8)
    assert m["balanced_accuracy"] == pytest.approx((2 / 3 + 0.8) / 2) and m["accuracy"] == pytest.approx(6 / 8)
    assert m["roc_auc"] == pytest.approx(13 / 15) and m["prevalencia"] == pytest.approx(3 / 8)
    assert m["brier"] is not None and m["log_loss"] is not None
    assert NE.binary_metrics(y, s, 0.5, calibrated=False)["brier"] is None   # sin calibración documentada no hay Brier


# 6 -------------------------------------------------------------------------------------------
def test_multiclass_metrics_and_averages():
    y = np.array(["normal", "moderada", "severa", "normal", "moderada", "normal", "severa", "normal"])
    p = np.array(["normal", "normal", "severa", "normal", "moderada", "moderada", "severa", "normal"])
    m = NE.multiclass_metrics(y, p)
    for a in ("macro", "micro", "weighted"):
        assert m["promedios"][a]["f1"] == pytest.approx(f1_score(y, p, average=a))
        assert m["promedios"][a]["precision"] == pytest.approx(precision_score(y, p, average=a))
        assert m["promedios"][a]["recall"] == pytest.approx(recall_score(y, p, average=a))
    sup = {r["clase"]: r["soporte"] for r in m["por_clase"]}
    assert sup == {"moderada": 2, "normal": 4, "severa": 2}
    assert "one-vs-rest" in m["metodo"]


# 7 -------------------------------------------------------------------------------------------
def test_confusion_counts_and_row_normalization():
    c = NE.confusion([0, 0, 0, 1, 1], [0, 1, 0, 1, 0])
    assert c["conteos"] == [[2, 1], [1, 1]] and c["soporte"] == [3, 2]
    assert c["normalizada_fila"] == [[pytest.approx(0.6667, abs=1e-4), pytest.approx(0.3333, abs=1e-4)], [0.5, 0.5]]


# 8 y 9 ---------------------------------------------------------------------------------------
def test_single_class_fold_is_skipped_and_pr_baseline_is_prevalence():
    assert NE.curves([0, 0, 0], [0.1, 0.2, 0.3])["calculable"] is False
    bm = NE.binary_metrics([0, 0, 0], [0.1, 0.2, 0.3], 0.5, True)
    assert bm["roc_auc"] is None and "no se asigna 0,5" in bm["motivo_auc"]
    res = make_res()
    for p in res["modelos"]["a"]["pliegues"][1]["predicciones"]:
        p["y"] = 0
    out = NE.evaluate(res)
    r = next(x for x in out["por_pliegue"]["a"] if x["pliegue"] == 2)
    assert r["evaluable"] is False and "una sola clase" in r["motivo"] and r["roc_auc"] is None
    assert out["resumen"]["a"]["roc_auc"]["n_pliegues"] == 4                  # no se inventa el quinto valor
    c = NE.curves([1, 0, 0, 0], [0.9, 0.2, 0.3, 0.4])
    assert c["prevalencia"] == pytest.approx(0.25)
    fig = dict(figures(NE.evaluate(make_res())))["rocpr_a"].fig
    assert any("prevalencia" in str(getattr(t, "hovertemplate", "")) for t in fig.data)


# 10 ------------------------------------------------------------------------------------------
def test_regression_units_and_bias_sign():
    y = np.array([10.0, 12.0, 8.0, 15.0])
    m = NE.regression_metrics(y, y + 2.0, pers=y + 4.0)
    assert m["sesgo"] == pytest.approx(2.0) and m["mae"] == pytest.approx(2.0) and m["rmse"] == pytest.approx(2.0)
    assert m["skill_rmse_persistencia"] == pytest.approx(0.5) and m["mediana_error_abs"] == pytest.approx(2.0)
    assert NE.regression_metrics(y, y - 3.0)["sesgo"] == pytest.approx(-3.0)
    out = NE.evaluate(make_res("regresion", models=("a", "b")))
    t = dict(tables(out))["pliegue_a"]
    assert t.unidades == "m³/s" and "sesgo = predicción − observación" in t.interpretacion


# 11 y 14 -------------------------------------------------------------------------------------
def test_same_folds_required_and_no_row_level_inference():
    res = make_res()
    out = NE.evaluate(res)
    ctl = {c["control"]: c["estado"] for c in out["integridad"]["controles"]}
    assert ctl["Mismos pliegues y poblaciones entre modelos"] == "correcto"
    st = out["estadistica"]["pliegues"]
    assert st["n_pliegues_completos"] == 5                                   # unidad = pliegue, no filas
    bad = copy.deepcopy(res)
    bad["modelos"]["c"]["pliegues"][0]["predicciones"] = bad["modelos"]["c"]["pliegues"][0]["predicciones"][:-2]
    ctl2 = {c["control"]: c["estado"] for c in NE.evaluate(bad)["integridad"]["controles"]}
    assert ctl2["Mismos pliegues y poblaciones entre modelos"] == "error"
    dm = [r for r in out["estadistica"]["pronosticos"] if r.get("estado") == "evaluado"]
    n_dates = NE.tidy(res)["fecha"].nunique()
    assert dm and all(r["n_fechas"] == n_dates for r in dm)                 # DM agrega por fecha, no por fila
    assert n_dates < len(NE.tidy(res)) / len(res["modelos"])


# 12 ------------------------------------------------------------------------------------------
def test_friedman_wilcoxon_holm_ties_small_n_and_missing():
    tie = pd.DataFrame({"a": [0.8] * 5, "b": [0.8] * 5, "c": [0.8] * 5}, index=range(1, 6))
    r = NE.fold_tests(tie, True)
    assert r["friedman"]["estado"] == "no evaluable" and all(p["estado"] == "no evaluable" for p in r["wilcoxon_holm"])
    m = pd.DataFrame({"a": [0.8, 0.82, 0.79, 0.85, np.nan], "b": [0.7, 0.75, 0.71, 0.74, 0.72], "c": [0.6, 0.62, 0.64, 0.61, 0.63]}, index=range(1, 6))
    r = NE.fold_tests(m, True)
    assert r["n_pliegues_completos"] == 4 and r["excluidos"] == [5]
    assert r["friedman"]["estado"] == "exploratorio"
    assert all(p["estado"] == "exploratorio" and p["n_pares"] == 4 for p in r["wilcoxon_holm"])
    assert "0,0625" in r["advertencia"]
    adj = NE.holm({"x": 0.01, "y": 0.04, "z": 0.03, "w": None})
    assert adj["x"] == pytest.approx(0.03) and adj["z"] == pytest.approx(0.06) and adj["y"] == pytest.approx(0.06) and adj["w"] is None


# 13 ------------------------------------------------------------------------------------------
def test_block_bootstrap_respects_temporal_blocks():
    rng = np.random.default_rng(0)
    idx = NE.block_bootstrap_indices(50, 5, rng)
    assert len(idx) == 50
    for start in range(0, 50, 5):
        blk = idx[start:start + 5]
        assert np.all(np.diff(blk) == 1)                                     # bloques contiguos de la serie temporal
    s = pd.Series(np.random.default_rng(1).normal(0.2, 1, 60), index=pd.date_range("2020-01-01", periods=60, freq="W"))
    ci = NE.block_bootstrap_ci(s, horizon=2)
    assert ci["estado"] == "evaluado" and ci["longitud_bloque"] >= 2 and ci["ic95"][0] < ci["media"] < ci["ic95"][1]


# 15 y 16 -------------------------------------------------------------------------------------
def test_tables_figures_and_exports_carry_captions_and_warnings():
    from docx import Document as Docx
    from openpyxl import load_workbook
    from pypdf import PdfReader

    from reporting.builder import render_docx, render_pdf, render_xlsx
    out = NE.evaluate(make_res(models=("a", "b")))
    for _, t in tables(out):
        assert all(s in t.interpretacion for s in ("Qué representa", "Método", "Interpretación permitida", "Advertencia"))
    for _, f in figures(out):
        assert all(s in f.interpretacion for s in ("Qué representa", "Método", "Advertencia"))
    doc = document(out, "Prueba", "1.0")
    txt = "\n".join(p.text for p in Docx(io.BytesIO(render_docx(doc))).paragraphs)
    assert "Advertencia" in txt and "EXPLORATORIA" in txt and "SINTÉTICOS" in txt
    wb = load_workbook(io.BytesIO(render_xlsx(doc)))
    cells = " ".join(str(c.value) for ws in wb.worksheets for row in ws.iter_rows() for c in row if c.value)
    assert "Interpretación" in cells and "Método" in cells
    pdf = " ".join(p.extract_text() or "" for p in PdfReader(io.BytesIO(render_pdf(doc))).pages)
    assert "Advertencia" in pdf and "anidada" in pdf


# 17 y 18 -------------------------------------------------------------------------------------
def test_cache_invalidation_and_synthetic_label():
    NE._CACHE.clear()
    res = make_res()
    assert NE.evaluate_cached(res)["cache"] == "calculada"
    assert NE.evaluate_cached(res)["cache"] == "reutilizada"
    r2 = copy.deepcopy(res)
    r2["datos"]["sha256"] = "0" * 64
    assert NE.evaluate_cached(r2)["cache"] == "calculada"                    # nuevo hash → recalcula
    r3 = copy.deepcopy(res)
    r3["run_id"] = "bbbbbbbb-0000-0000-0000-000000000002"
    assert NE.evaluate_cached(r3)["cache"] == "calculada"                    # nuevo run_id → recalcula
    assert NE.evaluate_cached(res, threshold_mode="sensibilidad", threshold=0.6)["cache"] == "calculada"
    out = NE.evaluate(res)
    assert out["sintetico"] and any("SINTÉTICOS" in w for w in out["advertencias"])
    assert not NE.evaluate(make_res(synthetic=False))["sintetico"]


def test_phase2_now_stores_rowwise_baselines_for_paired_tests(tmp_path):
    """Integración Fase 2 → Fase 3: con las referencias por fila, DM y bootstrap contra persistencia son evaluables."""
    from argparse import Namespace

    from ml.nested import data as D
    from ml.nested.cli import train_nested
    obs = D.synthetic_hydro(seed=7, years=8, stations=("QA", "QB"))
    a = Namespace(cmd="train-nested", source="caudal", dataset_id=0, task="regresion", target="caudal_m3s", horizon=2, model="ridge", outer_splits=5,
                  inner_splits=3, trials=1, seed=3, primary_metric="rmse", threshold_rule="balanced_accuracy", recall_min=0.7, n_jobs=1, time_budget_min=None,
                  run_id="77777777-2222-3333-4444-555555555555", out_dir=str(tmp_path))
    assert train_nested(a, obs=obs, sha="s", freq="W", synthetic=True, name="s") == 0
    import json
    res = json.loads((tmp_path / a.run_id / "results.json").read_text(encoding="utf-8"))
    f = res["modelos"]["ridge"]["pliegues"][0]
    assert {"persistencia", "climatologia", "fecha_objetivo"} <= set(f["predicciones"][0])
    out = NE.evaluate(res)
    vs = [r for r in out["estadistica"]["pronosticos"] if r["par"] == "ridge vs persistencia"]
    assert vs and vs[0]["estado"] == "evaluado" and vs[0]["bootstrap_bloques"]["estado"] == "evaluado"
    assert out["por_pliegue"]["ridge"][0]["rmse_persistencia"] > 0
