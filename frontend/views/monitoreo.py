"""Monitoreo y MLOps: registro de modelos, despliegues, reversión, deriva y reentrenamiento."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from frontend.components import api, ui
from reporting.builder import Tabla


def render() -> None:
    ui.reset_counters("monitoreo")
    ui.header("📈 Monitoreo y MLOps", "Registro y versionado de modelos, despliegue, reversión, deriva de datos y degradación",
              "**Procedimiento de reentrenamiento:** 1) ejecutar «Analizar deriva»; 2) si hay alerta, lanzar «Reentrenar»; 3) revisar "
              "el nuevo experimento en «Evaluación»; 4) promover la nueva versión; 5) si empeora, «Revertir» a la versión anterior.")
    try:
        reg = pd.DataFrame(api.get("/models"))
        deps = pd.DataFrame(api.get("/deployments"))
    except api.ApiError as e:
        api.show_error(e)
        return
    if reg.empty:
        st.info("No hay modelos registrados.")
        return
    reg["métrica_prueba"] = reg.apply(lambda r: r["metrics"].get("prueba_rmse", r["metrics"].get("prueba_average_precision")), axis=1)
    view = reg[["id", "model", "task", "horizon", "version", "stage", "is_winner", "selection_score", "métrica_prueba", "sha256",
                "mlflow_run_id", "created_at"]].copy()
    view["sha256"] = view["sha256"].str[:12] + "…"
    ui.tabla(Tabla(view.round(4), "Registro de modelos (versionado)", "métrica de prueba: RMSE o AP", "Tablas models / model_versions",
                   f"{(reg['stage'] == 'produccion').sum()} versión(es) en producción de {len(reg)} registradas.",
                   observaciones="Los artefactos se guardan en disco con huella SHA-256 verificada al cargar; los experimentos se registran en MLflow."),
             "mon_reg")
    if api.can("modelos:editar") and api.can("monitoreo:ejecutar"):
        c1, c2 = st.columns(2)
        with c1, st.form("promote"):
            st.markdown("**Promover a producción**")
            cand = reg[reg["stage"] != "produccion"]
            mv = st.selectbox("Versión", cand["id"].tolist(), format_func=lambda i: f"{i} – {reg.set_index('id').loc[i, 'model']} "
                                                                                     f"({reg.set_index('id').loc[i, 'task']}, h={reg.set_index('id').loc[i, 'horizon']}) v{reg.set_index('id').loc[i, 'version']}")
            why = st.text_input("Motivo")
            if st.form_submit_button("Promover") and mv:
                try:
                    st.success(api.post(f"/models/{mv}/promote", json={"reason": why or None})["mensaje"])
                except api.ApiError as e:
                    api.show_error(e)
        with c2, st.form("rollback"):
            st.markdown("**Revertir a la versión anterior**")
            t = st.selectbox("Tarea", ["regresion", "clasificacion"])
            h = st.selectbox("Horizonte", [1, 2, 3, 6])
            why2 = st.text_input("Motivo", key="why2")
            if st.form_submit_button("Revertir"):
                try:
                    st.success(api.post("/models/rollback", json={"task": t, "horizon": int(h), "reason": why2 or None})["mensaje"])
                except api.ApiError as e:
                    api.show_error(e)
    if len(deps):
        ui.tabla(Tabla(deps, "Historial de despliegues", "—", "Tabla deployments", f"{len(deps)} acción(es) de despliegue registradas."), "mon_dep")
    st.subheader("Deriva de datos y degradación predictiva")
    c1, c2, c3 = st.columns(3)
    t = c1.selectbox("Tarea", ["regresion", "clasificacion"], key="dt")
    h = c2.selectbox("Horizonte", [1, 2, 3, 6], key="dh")
    if api.can("monitoreo:ejecutar") and c3.button("Analizar deriva", type="primary"):
        try:
            with st.spinner("Calculando PSI y Kolmogorov–Smirnov…"):
                st.session_state["drift"] = api.post("/monitoring/drift", json={"task": t, "horizon": int(h)})
        except api.ApiError as e:
            api.show_error(e)
    dr = st.session_state.get("drift")
    if dr:
        (st.error if dr["alerta"] else st.success)(f"{'ALERTA de deriva' if dr['alerta'] else 'Sin alerta'}: {dr['n_importante']} variable(s) con cambio "
                                                   f"importante y {dr['n_moderado']} moderado; periodo {dr['periodo_actual']}.")
        dv = pd.DataFrame(dr["variables"]).round(4).sort_values("psi", ascending=False)
        ui.tabla(Tabla(dv, "Índice de estabilidad poblacional (PSI) y KS por variable", "PSI adimensional; KS 0–1", "Monitoreo",
                       f"Variable con mayor deriva: {dv.iloc[0]['variable']} (PSI = {dv.iloc[0]['psi']:.3f}). PSI < 0,1 estable; 0,1–0,25 moderado; > 0,25 importante.",
                       limitaciones=dr["nota"]), "mon_drift")
        st.json(dr["degradacion"])
    try:
        perf = pd.DataFrame(api.get("/monitoring/performance"))
        if len(perf):
            ui.tabla(Tabla(perf.round(4), "Desempeño operacional: predicciones con valor observado", "SPI", "predictions",
                           "El MAE operacional se compara con el MAE de validación (alerta si supera 1,25×)."), "mon_perf")
        hist = pd.DataFrame(api.get("/monitoring/drift"))
        if len(hist):
            st.dataframe(hist, hide_index=True, use_container_width=True)
    except api.ApiError as e:
        api.show_error(e)
    if api.can("modelos:ejecutar") and api.can("monitoreo:ejecutar"):
        if st.button("🔁 Reentrenar con el dataset activo (mismo diseño experimental)"):
            try:
                r = api.post("/monitoring/retrain", json={"task": t, "horizon": int(h)})
                st.success(f"Experimento {r['id']} en cola; revíselo en «Entrenamiento».")
            except api.ApiError as e:
                api.show_error(e)
