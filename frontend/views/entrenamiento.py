"""Entrenamiento de modelos: configuración, ejecución, progreso y comparación de experimentos."""
from __future__ import annotations

import time

import pandas as pd
import streamlit as st

from frontend.components import api, ui
from reporting.builder import Tabla

ALGORITMOS = [
    ("Random Forest", "individual"),
    ("XGBoost", "individual"),
    ("Máquina de vectores de soporte (SVM, RBF)", "individual"),
    ("Stacking temporal", "híbrido"),
    ("Votación ponderada", "híbrido"),
]
ALGORITMOS_MD = ("**Se entrenan automáticamente los 5 algoritmos** y se elige un ganador por validación cruzada:\n\n"
                 + "\n".join(f"{i}. {n} ({t})" for i, (n, t) in enumerate(ALGORITMOS, 1)))


def render() -> None:
    ui.reset_counters("entrenamiento")
    ui.header("🧠 Entrenamiento de modelos", "Tres algoritmos individuales (RF, XGBoost, SVM) y dos híbridos (stacking temporal, votación ponderada)",
              "Cada experimento: construye el SPI-3 con el periodo de entrenamiento como referencia, separa una **prueba independiente** "
              "(fechas ≥ corte), optimiza hiperparámetros con **Optuna** usando validación de **origen móvil** con brecha de h meses, "
              "aplica pruebas estadísticas y selecciona un ganador multicriterio sin usar la prueba. Variables predictoras: lluvia "
              "acumulada y rezagada, SPI 1/3/6/12, temperatura y humedad (y sus anomalías), viento, radiación, ONI y sus rezagos, "
              "estacionalidad y geografía.")
    try:
        exps = api.get("/experiments")
        dss = api.get("/datasets")
    except api.ApiError as e:
        api.show_error(e)
        return
    running = [e for e in exps if e["status"] in ("PENDIENTE", "EJECUTANDO")]
    if api.can("modelos:ejecutar"):
        with st.form("exp"):
            st.subheader("Nuevo experimento")
            st.markdown(ALGORITMOS_MD)
            c1, c2, c3 = st.columns(3)
            task = c1.selectbox("Tarea", ["regresion", "clasificacion"],
                                format_func=lambda x: {"regresion": "Regresión: pronóstico de SPI-3", "clasificacion": "Clasificación: sequía (SPI-3 ≤ −1)"}[x])
            h = c2.selectbox("Horizonte (meses)", [1, 2, 3, 6])
            vers = [(d, v) for d in dss for v in d["versions"]]
            act = next((i for i, (d, v) in enumerate(vers) if d["is_active"] and v == d["versions"][-1]), 0)
            dv = c3.selectbox("Dataset", vers, index=act, format_func=lambda x: f"{x[0]['name']} v{x[1]['version']}") if vers else None
            c1, c2, c3, c4 = st.columns(4)
            trials = c1.number_input("Ensayos Optuna por modelo", 2, 200, 15)
            folds = c2.number_input("Pliegues de origen móvil", 3, 10, 5)
            test_start = c3.date_input("Inicio de la prueba independiente", pd.Timestamp("2015-01-01"))
            loso = c4.checkbox("Transferencia entre estaciones (LOSO)", True)
            nested = st.checkbox("Validación cruzada anidada (más lenta; estima el sesgo de la sintonización)", False)
            name = st.text_input("Nombre (opcional)")
            go = st.form_submit_button("▶ Ejecutar entrenamiento", type="primary", disabled=bool(running) or dv is None)
        if go:
            try:
                r = api.post("/experiments", json={"task": task, "horizon": int(h), "dataset_version_id": dv[1]["id"], "n_trials": int(trials),
                                                   "cv_splits": int(folds), "test_start": str(test_start), "loso": loso, "nested_cv": nested,
                                                   "name": name or None})
                st.success(f"Experimento {r['id']} en cola")
                st.rerun()
            except api.ApiError as e:
                api.show_error(e)
    if running:
        e = running[0]
        st.info(f"Experimento en curso: **{e['name']}**")
        st.progress(float(e["progress"] or 0), e["message"] or "En cola")
        c1, c2 = st.columns(2)
        c1.button("↻ Actualizar progreso")
        if c2.toggle("Actualizar automáticamente cada 5 s", False, key="follow_exp"):
            time.sleep(5)
            st.rerun()
    st.subheader("Historial y comparación de experimentos")
    if not exps:
        st.info("Aún no hay experimentos.")
        return
    rows = []
    for e in exps:
        s = e.get("summary") or {}
        rows.append({"ID": e["id"], "Nombre": e["name"], "Tarea": e["task"], "h": e["horizon"], "Estado": e["status"],
                     "Ganador": s.get("etiqueta"), "Métrica": s.get("metrica"), "CV": s.get("cv"), "Prueba": s.get("prueba"),
                     "Duración (min)": round(s["duracion_s"] / 60, 1) if s.get("duracion_s") else None,
                     "Ensayos": e["config"].get("n_trials"), "Creado": str(e["created_at"])[:16]})
    df = pd.DataFrame(rows)
    ui.tabla(Tabla(df.round(4), "Experimentos ejecutados", "métrica principal: RMSE (regresión) o precisión promedio (clasificación)",
                   "Tabla experiments", f"{(df['Estado'] == 'FINALIZADO').sum()} experimento(s) finalizado(s).",
                   observaciones="Detalle completo en «Evaluación y explicabilidad»."), "exp_hist")
    err = [e for e in exps if e["status"] == "ERROR"]
    for e in err[:3]:
        st.error(f"Experimento {e['id']}: {e['message']}")
    st.subheader("Versiones anteriores de modelos")
    try:
        reg = pd.DataFrame(api.get("/models"))
        if len(reg):
            st.dataframe(reg[["id", "model", "task", "horizon", "version", "stage", "is_winner", "selection_score", "experiment_id",
                              "train_time_s", "created_at"]], hide_index=True, use_container_width=True)
            st.caption("Cada versión conserva artefacto (SHA-256), hiperparámetros y métricas; puede recuperarse/promoverse en «Monitoreo y MLOps».")
    except api.ApiError as e:
        api.show_error(e)
