"""Resumen de ganadores en Evaluación: excluye experimentos sintéticos, toma el más reciente por tarea y horizonte,
marca ganador (CV) y mejor en prueba, y la vista se renderiza sin excepciones (API simulada)."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _res(task, vals, win):
    m = "rmse" if task == "regresion" else "average_precision"
    return {"tarea": task, "metrica_principal": m, "seleccion": {"ganador": win, "etiqueta_ganador": win},
            "datos": {"periodo_prueba": ["2015-01-01", "2024-06-01"]},
            "modelos": {k: {"cv_media": v + 0.01, "prueba_metricas": {m: v}, "prueba_ic95": {m: [v - 0.05, v + 0.05]}} for k, v in vals.items()}}


EXPS = [{"id": 9, "task": "clasificacion", "horizon": 6, "status": "FINALIZADO", "sintetico": True, "dataset_nombre": "Sintético v1", "dataset_version_id": 1},
        {"id": 8, "task": "clasificacion", "horizon": 1, "status": "FINALIZADO", "sintetico": False, "dataset_nombre": "NASA v2", "dataset_version_id": 3},
        {"id": 6, "task": "clasificacion", "horizon": 1, "status": "FINALIZADO", "sintetico": False, "dataset_nombre": "NASA v2", "dataset_version_id": 3},
        {"id": 5, "task": "regresion", "horizon": 1, "status": "FINALIZADO", "sintetico": False, "dataset_nombre": "NASA v2", "dataset_version_id": 3},
        {"id": 2, "task": "clasificacion", "horizon": 1, "status": "ERROR", "sintetico": False, "dataset_nombre": "NASA v2", "dataset_version_id": 3}]
RESULTS = {8: _res("clasificacion", {"svm": 0.563, "voting": 0.564, "random_forest": 0.476}, "svm"),
           5: _res("regresion", {"svm": 0.617, "stacking": 0.604, "xgboost": 0.624}, "svm")}


def test_ultimo_real_por_tarea_y_marcas():
    from frontend.views.evaluacion import latest_real, winners_table
    g = latest_real(EXPS)
    assert list(g) == [("regresion", 1), ("clasificacion", 1)] and g[("clasificacion", 1)]["id"] == 8     # sin sintético ni ERROR
    prod = [dict(e, en_produccion=e["id"] == 6) for e in EXPS]
    assert latest_real(prod)[("clasificacion", 1)]["id"] == 6                                             # prioriza el de producción
    t = winners_table(RESULTS[5]).set_index("Modelo")
    assert "Ganador" in t.filter(like="SVM", axis=0).iloc[0]["Resultado"] or any("Ganador" in r for r in t["Resultado"])
    assert sum("Mejor en prueba" in r for r in t["Resultado"]) == 1
    best = [i for i, r in t["Resultado"].items() if "Mejor en prueba" in r][0]
    assert "Stacking" in best or "stacking" in best.lower()                                            # RMSE: menor es mejor
    c = winners_table(RESULTS[8])
    assert any("Votación" in m or "voting" in m.lower() for m in c.loc[c["Resultado"].str.contains("Mejor"), "Modelo"])  # AP: mayor


def _page(root, exps, results):
    import sys
    sys.path.insert(0, root)
    import streamlit as st

    from frontend.components import api
    api.get = lambda path, **kw: results[int(path.split("/")[2])]
    st.session_state["token"] = "x"
    from frontend.views import evaluacion
    evaluacion.render_summary(exps)


def test_vista_resumen_renderiza():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_function(_page, args=(str(ROOT), EXPS, RESULTS), default_timeout=120)
    at.run()
    assert not at.exception, [e.message for e in at.exception]
    assert len(at.metric) == 2 and len(at.dataframe) == 2
