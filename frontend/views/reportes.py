"""Generación y descarga de reportes PDF, Word y Excel."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from frontend.components import api, ui

TYPES = {"operacional": "Operacional (actividad, predicciones, incidencias, indicadores)",
         "gestion": "Gestión (KPI, tendencias, comparaciones, recomendaciones)",
         "cientifico": "Científico (EDA, metodología, evaluación, validación, explicabilidad)",
         "auditoria": "Auditoría (accesos, acciones, cambios, integridad)"}


def render() -> None:
    ui.reset_counters("reportes")
    ui.header("📄 Reportes", "PDF, Word (.docx) y Excel (.xlsx) con título, fecha, responsable, fuente, versión y conclusiones",
              "Las figuras se insertan en alta resolución y cada tabla/figura lleva número, fuente e interpretación calculada.")
    if api.can("reportes:crear"):
        with st.form("rep"):
            c1, c2, c3 = st.columns([2, 1, 1])
            t = c1.selectbox("Tipo", list(TYPES), format_func=TYPES.get)
            fmt = c2.selectbox("Formato", ["pdf", "docx", "xlsx"])
            days = c3.number_input("Periodo (días)", 1, 3650, 30)
            exp_id = None
            try:
                exps = [e for e in api.get("/experiments") if e["status"] == "FINALIZADO"] if api.can("modelos:ver") else []
            except api.ApiError:
                exps = []
            if exps:
                exp_id = st.selectbox("Experimento (reporte científico)", [e["id"] for e in exps],
                                      format_func=lambda i: next(f"{e['id']} – {e['name']}" for e in exps if e["id"] == i))
            go = st.form_submit_button("Generar reporte", type="primary")
        if go:
            try:
                with st.spinner("Generando documento (incluye figuras de alta resolución)…"):
                    r = api.post("/reports", json={"report_type": t, "fmt": fmt, "days": int(days), "experiment_id": exp_id}, timeout=600)
                st.success(f"Reporte {r['id']} generado ({r['bytes'] / 1024:.0f} KB)")
                st.session_state["last_report"] = r
            except api.ApiError as e:
                api.show_error(e)
    try:
        reps = pd.DataFrame(api.get("/reports"))
    except api.ApiError as e:
        api.show_error(e)
        return
    if reps.empty:
        st.info("Aún no hay reportes.")
        return
    st.dataframe(reps, hide_index=True, use_container_width=True)
    rid = st.selectbox("Descargar reporte", reps["id"].tolist(),
                       format_func=lambda i: f"{i} – {reps.set_index('id').loc[i, 'titulo']} ({reps.set_index('id').loc[i, 'formato']})")
    row = reps.set_index("id").loc[rid]
    mime = {"pdf": "application/pdf", "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"}[row["formato"]]
    if st.button("Preparar descarga"):
        try:
            st.download_button(f"⬇ Descargar {row['formato'].upper()}", api.get(f"/reports/{rid}/download", raw=True),
                               f"reporte_{rid}_{row['tipo']}.{row['formato']}", mime)
        except api.ApiError as e:
            api.show_error(e)
