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
    if api.can("anidado:ver"):
        kind = st.radio("Origen", ["v2", "v1"], horizontal=True, key="rep_kind",
                        format_func={"v2": "Ejecuciones anidadas 5×3 (operacional, gestión, técnico – v2, figuras 600 ppp)",
                                     "v1": "Reportes generales (v1)"}.get)
        if kind == "v2":
            _v2()
            return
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


# --------------------------------------------------------------------------- v2 (Fase 5)
MIME = {"pdf": "application/pdf", "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"}


def _v2() -> None:
    try:
        runs = [r for r in api.get("/nested/runs") if r["estado"] in ("completed", "cancelled")]
    except api.ApiError as e:
        api.show_error(e)
        return
    if not runs:
        st.info("No hay ejecuciones anidadas finalizadas: no hay resultados para reportar. Ejecute una en «Entrenamiento anidado 5×3».")
        return
    c1, c2, c3 = st.columns([2, 1, 1])
    run = c1.selectbox("Ejecución", runs, key="r2_run", format_func=lambda r: f"{r['run_id'][:8]} · {r['tarea']} · {r['objetivo']} · h={r['horizonte']} · "
                       f"{', '.join(r['modelos'])}" + (" · SINTÉTICO" if r["sintetico"] else ""))
    tipo = c2.selectbox("Tipo de reporte", ["operacional", "gestion", "tecnico"], key="r2_tipo",
                        format_func={"operacional": "Operacional", "gestion": "Gestión", "tecnico": "Técnico/científico"}.get)
    fmt = c3.selectbox("Formato", ["pdf", "docx", "xlsx"], key="r2_fmt")
    base = {"run_id": run["run_id"], "tipo": tipo, "formato": fmt}
    try:
        pv0 = api.post("/reports/v2/preview", json=base)
    except api.ApiError as e:
        api.show_error(e)
        return
    c1, c2, c3, c4 = st.columns(4)
    est = c1.multiselect("Estaciones (presentación)", pv0["estaciones_disponibles"], key=f"r2_est_{run['run_id']}")
    desde = c2.text_input("Desde (AAAA-MM-DD)", key="r2_desde", placeholder=pv0["periodo"][0])
    hasta = c3.text_input("Hasta (AAAA-MM-DD)", key="r2_hasta", placeholder=pv0["periodo"][1])
    pag = c4.selectbox("Página", ["A4 vertical", "A4 horizontal", "Carta vertical", "Carta horizontal"], key="r2_pag")
    body = {**base, "estaciones": est or None, "desde": desde or None, "hasta": hasta or None, "pagina": pag.split()[0],
            "orientacion": "horizontal" if "horizontal" in pag else "vertical"}
    st.caption("Los filtros sólo afectan a tablas y figuras descriptivas (observado vs. pronosticado); las métricas comparativas usan siempre "
               "la población completa que produjo el resultado guardado.")
    try:
        pv = api.post("/reports/v2/preview", json=body) if (est or desde or hasta) else pv0
    except api.ApiError as e:
        api.show_error(e)
        return
    st.markdown(f"**{pv['titulo']}**  \nProcedencia: **{pv['procedencia']}**  \nDataset: {pv['dataset']} · SHA-256 `{pv['sha256'][:16]}…` · run_id `{pv['run_id'][:8]}`")
    a, b = st.columns(2)
    with a:
        st.markdown("**Contenido**")
        for t in pv["contenido"]:
            st.markdown(f"- {t}")
        st.caption(f"{pv['tablas']} tablas · {pv['figuras']} figuras (PNG 600 ppp efectivos)")
    with b:
        st.markdown("**Advertencias**")
        for w in pv["advertencias"]:
            st.warning(w)
        for n in pv["no_disponibles"]:
            st.info(f"No disponible – {n['seccion']}: {n['motivo']}")
    if not api.can("reportes:crear"):
        st.info("Su rol permite previsualizar, pero no generar reportes.")
        return
    if st.button("Generar reporte", type="primary", key="r2_go"):
        try:
            with st.spinner("Generando (figuras a 600 ppp)…"):
                st.session_state.r2_last = api.post("/reports/v2", json=body, timeout=900)
        except api.ApiError as e:
            api.show_error(e)
    r = st.session_state.get("r2_last")
    if r:
        st.success(f"{r['archivo']} · {r['cache']} · SHA-256 {r['sha256'][:16]}…")
        figs = r["parametros"].get("figuras_png", [])
        if figs:
            st.caption("Figuras verificadas: " + "; ".join(f"{f['ancho_px']}×{f['alto_px']} px a {f['dpi'][0]} ppp" for f in figs[:6]))
        if st.button("Preparar descarga", key="r2_dl_prep"):
            try:
                st.download_button(f"⬇ {r['formato'].upper()}", api.get(f"/reports/{r['id']}/download", raw=True), r["archivo"], MIME[r["formato"]], key="r2_dl")
            except api.ApiError as e:
                api.show_error(e)
