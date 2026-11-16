"""Fase 3 – Evaluación de ejecuciones anidadas 5×3 (lee resultados guardados; no reentrena)."""
from __future__ import annotations

import functools
import json

import pandas as pd
import streamlit as st

from frontend.components import api, ui
from ml.evaluation.eval_outputs import figures, tables
from ml.evaluation.nested_eval import NESTED_NOTE, SELECTION_WARNING

MIME = {"pdf": "application/pdf", "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"}


@st.cache_data(ttl=900, show_spinner="Evaluando desde resultados guardados…", max_entries=64)
def _eval(run_id: str, sha: str, body_json: str, _tok: str) -> dict:
    """Caché por run_id + SHA-256 + configuración: si cambia cualquiera, se recalcula."""
    return api.post(f"/nested/evaluation/{run_id}", json=json.loads(body_json))


def _export(run_id: str, tipo: str, nombre: str, formato: str) -> None:
    try:
        api.post("/nested/audit-export", json={"run_id": run_id, "tipo": tipo, "nombre": nombre[:200], "formato": formato})
    except api.ApiError:
        pass


def render() -> None:
    try:
        runs = [r for r in api.get("/nested/runs") if r["estado"] in ("completed", "cancelled")]
    except api.ApiError as e:
        api.show_error(e)
        return
    if not runs:
        st.info("No hay ejecuciones anidadas finalizadas. Ejecute una en «Entrenamiento anidado 5×3».")
        return
    st.info(NESTED_NOTE)
    c1, c2, c3 = st.columns([2, 1, 1])
    run = c1.selectbox("Ejecución (run_id)", runs, key="ev3_run",
                       format_func=lambda r: f"{r['run_id'][:8]} · {r['tarea']} · {r['objetivo']} · h={r['horizonte']} · {', '.join(r['modelos'])}"
                                             + (" · SINTÉTICO" if r["sintetico"] else "") + ("" if r["estado"] == "completed" else " · CANCELADA (parcial)"))
    c2.text_input("Dataset (SHA-256)", f"{run['fuente']} #{run['dataset_id']} · {str(run['dataset_sha256'])[:12]}…", disabled=True)
    c3.text_input("Tarea / objetivo / horizonte", f"{run['tarea']} · {run['objetivo']} · {run['horizonte']}", disabled=True)
    task = run["tarea"]
    c1, c2, c3, c4 = st.columns(4)
    models = c1.multiselect("Modelos comparables", run["modelos"], default=run["modelos"], key=f"ev3_models_{run['run_id']}")
    summary = c2.selectbox("Modo de resumen", ["pliegue", "estacion", "temporada", "agregado"], key="ev3_sum",
                           format_func={"pliegue": "Por pliegue", "estacion": "Por estación", "temporada": "Por temporada (mes objetivo)",
                                        "agregado": "Descriptivo agregado"}.get)
    positive, average, mode, thr = 1, "macro", "registrado", None
    if task == "clasificacion":
        positive = c3.selectbox("Clase positiva", [1, 0], key="ev3_pos", format_func={1: "1 = riesgo (sequía/caudal bajo)", 0: "0 = sin riesgo"}.get)
        average = c4.selectbox("Promedio multiclase", ["macro", "micro", "weighted"], key="ev3_avg",
                               help="El objetivo actual es binario: el promedio sólo se usa si hubiera más de dos clases.")
        m1, m2 = st.columns(2)
        mode = m1.radio("Umbral", ["registrado", "sensibilidad"], horizontal=True, key="ev3_mode",
                        format_func={"registrado": "Registrado en Fase 2 (OOF interno)", "sensibilidad": "Sensibilidad exploratoria"}.get)
        if mode == "sensibilidad":
            thr = m2.number_input("Umbral alternativo", value=0.5, step=0.05, key="ev3_thr")
            st.warning("Análisis de SENSIBILIDAD EXPLORATORIA: la configuración registrada de Fase 2 se conserva y este resultado no es preregistrado.")
    if not models:
        st.warning("Seleccione al menos un modelo.")
        return
    body = {"threshold_mode": mode, "threshold": thr, "positive": positive, "average": average, "summary": summary, "models": models}
    try:
        out = _eval(run["run_id"], str(run["dataset_sha256"]), json.dumps(body, sort_keys=True), st.session_state.get("token", ""))
    except api.ApiError as e:
        api.show_error(e)
        return
    for w in out["advertencias"]:
        st.warning(w)
    if set(models) != set(run["modelos"]):
        st.caption("Filtro de presentación: la población y los pliegues de cada modelo no cambian; sólo se ocultan modelos en esta vista.")
    rid = run["run_id"]
    et, ef = functools.partial(_export, rid, "tabla"), functools.partial(_export, rid, "figura")
    tabs = st.tabs(["Integridad y configuración", "Métricas por pliegue", "Curvas y matrices", "Comparación estadística", "Exportar"])
    tb = dict(tables(out))
    fg = dict(figures(out))
    with tabs[0]:
        for k in ("integridad", "completitud", "configuracion"):
            ui.tabla(tb[k], f"ev3_{k}", on_export=et)
    with tabs[1]:
        for m in models:
            st.subheader(m)
            for k in (f"pliegue_{m}", f"resumen_{m}", f"hiper_{m}"):
                if k in tb:
                    ui.tabla(tb[k], f"ev3_{k}", on_export=et)
        if "grupos" in tb:
            ui.tabla(tb["grupos"], "ev3_grupos", on_export=et)
        for k in ("metrica_pliegue", "dispersion", "baselines"):
            ui.figura(fg[k], f"ev3_f_{k}", on_export=ef)
        _plain(out, models)
    with tabs[2]:
        for k, f in fg.items():
            if k.startswith(("rocpr_", "cm_", "err_")):
                ui.figura(f, f"ev3_f_{k}", on_export=ef)
        st.caption("Intervalos de predicción: no disponibles (la Fase 2 no los almacenó; no se reconstruyen con outer_val). "
                   "Curvas de calibración: sólo aplicarían a modelos con probabilidades calibradas documentadas.")
    with tabs[3]:
        st.warning(SELECTION_WARNING)
        for k in ("wilcoxon", "dm", "ranking"):
            if k in tb:
                ui.tabla(tb[k], f"ev3_{k}", on_export=et)
        fr = out["estadistica"]["pliegues"].get("friedman", {})
        st.markdown(f"**Friedman:** {fr.get('estado')}" + (f" · χ² = {fr['estadistico']:.3f}, p = {fr['p']:.3f}" if fr.get("p") is not None else "")
                    + (f" · {fr.get('motivo')}" if fr.get("motivo") else ""))
    with tabs[4]:
        if not api.can("anidado:exportar"):
            st.info("Su rol no permite exportar reportes.")
        else:
            fmt = st.selectbox("Formato", ["pdf", "docx", "xlsx"], key="ev3_fmt")
            if st.toggle("Preparar reporte (configuración, resultados por pliegue, resumen, métodos, captions y advertencias)", key="ev3_prep"):
                try:
                    data = api.post(f"/nested/evaluation/{rid}/report.{fmt}", json=body, raw=True)
                    st.download_button(f"⬇ Reporte de evaluación ({fmt.upper()})", data, f"evaluacion_{rid[:8]}.{fmt}", MIME[fmt], key="ev3_dl")
                except api.ApiError as e:
                    api.show_error(e)
        if api.can("anidado:crear") and not st.session_state.get("invitado"):
            if st.button("Guardar registro de evaluación (ligado al run_id)", key="ev3_save"):
                try:
                    st.success(f"Evaluación guardada (id {api.post(f'/nested/evaluation/{rid}/save', json=body)['id']}).")
                except api.ApiError as e:
                    api.show_error(e)


def _plain(out: dict, models: list[str]) -> None:
    """Bloque accesible para no especialistas: Resultado / Interpretación / Límite."""
    task = out["tarea"]
    key = "roc_auc" if task == "clasificacion" else "rmse"
    unit = out.get("datos", {}).get("unidad", "")
    with st.expander("📘 Lectura para no especialistas", expanded=True):
        for m in models:
            s = out["resumen"][m].get(key, {})
            if not s.get("n_pliegues"):
                continue
            if task == "clasificacion":
                res = f"{m}: ROC-AUC entre {s['minimo']:.2f} y {s['maximo']:.2f} en {s['n_pliegues']} periodos futuros (media {s['media']:.2f})."
                inter = "Valores cercanos a 1 indican que el modelo ordena bien los casos de riesgo; 0,5 equivale a azar."
            else:
                res = f"{m}: error cuadrático medio (RMSE) entre {s['minimo']:.3g} y {s['maximo']:.3g} {unit} según el periodo (media {s['media']:.3g})."
                inter = "Indica el tamaño típico del error del pronóstico en las unidades del objetivo."
            st.markdown(f"**Resultado.** {res}  \n**Interpretación.** {inter}  \n**Límite.** Son 5 periodos relacionados entre sí; no prueba "
                        "desempeño futuro ni en otras cuencas, y no es una alerta oficial."
                        + (" Datos sintéticos: sólo demostración." if out.get("sintetico") else ""))
    _ = pd
