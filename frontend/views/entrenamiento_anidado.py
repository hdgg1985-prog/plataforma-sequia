"""Entrenamiento con validación cruzada anidada temporal 5 × 3 (configuración, monitoreo y resultados)."""
from __future__ import annotations

import functools

import pandas as pd
import streamlit as st

from frontend.components import api, ui
from ml.nested import report as R
from ml.viz import nested_figures as NF
from reporting.builder import Tabla

STATE_ICON = {"queued": "⏳ en cola", "running": "▶️ en ejecución", "completed": "✅ completada", "failed": "❌ fallida", "cancelled": "⏹️ cancelada"}


def _export(run_id: str, tipo: str, nombre: str, formato: str) -> None:
    try:
        api.post("/nested/audit-export", json={"run_id": run_id, "tipo": tipo, "nombre": nombre[:200], "formato": formato})
    except api.ApiError:
        pass


def _guest() -> bool:
    return bool(st.session_state.get("invitado"))


def render() -> None:
    ui.reset_counters("anidado")
    ui.header("🧮 Entrenamiento anidado 5 × 3", "Validación cruzada anidada temporal estricta: 5 pliegues externos × 3 internos, con purga por horizonte",
              "**Objetivo de generalización:** periodos FUTUROS de estaciones ya observadas.\n\n"
              "* Externo: 5 ventanas futuras (origen móvil, entrenamiento expansivo).\n"
              "* Interno: 3 ventanas cronológicas dentro de cada entrenamiento externo, sólo para Optuna.\n"
              "* Purga: una fila entrena sólo si su fecha objetivo es anterior al inicio de la validación.\n"
              "* La validación externa se predice una única vez por modelo y nunca ajusta hiperparámetros, umbrales ni variables.\n\n"
              "No se usa KFold aleatoria. La transferencia a cuencas no vistas sería un protocolo espacial distinto (no incluido).")
    try:
        opts = api.get("/nested/options")
        dss = api.get("/nested/datasets")
    except api.ApiError as e:
        api.show_error(e)
        return
    tabs = st.tabs(["⚙️ Configurar y ejecutar", "📡 Monitoreo", "📊 Resultados", "🗂️ Historial"])
    with tabs[0]:
        _configure(opts, dss)
    with tabs[1]:
        _monitor()
    with tabs[2]:
        _results()
    with tabs[3]:
        _history()


# --------------------------------------------------------------------------- configuración
def _configure(opts: dict, dss: dict) -> None:
    can_run = api.can("anidado:ejecutar") and not _guest()
    if not can_run:
        st.info("Su rol (o el acceso de invitado) permite consultar resultados, pero no iniciar entrenamientos.")
    c1, c2 = st.columns(2)
    source = c1.radio("Fuente de datos", ["spi", "caudal"], horizontal=True, key="nx_src",
                      format_func={"spi": "Datos mensuales (SPI)", "caudal": "Series de caudal (m³/s)"}.get)
    lst = dss[source]
    if source == "caudal" and api.can("anidado:crear") and not _guest():
        with c2.expander("Cargar serie de caudal o crear semilla sintética"):
            with st.form("nx_hydro"):
                f = st.file_uploader("CSV/Excel con station_code, date, caudal_m3s (m³/s); opcional precip_mm, t2m_c", type=["csv", "xlsx"])
                name = st.text_input("Nombre de la serie *")
                org = st.text_input("Institución (p. ej., ANA)")
                url = st.text_input("URL de la fuente")
                lic = st.text_input("Licencia / condiciones")
                if st.form_submit_button("Registrar serie") and f and name:
                    try:
                        r = api.post("/nested/hydro", files={"file": (f.name, f.getvalue())},
                                     data={"name": name, "organization": org, "url": url, "license": lic})
                        st.success(f"Serie registrada (SHA-256 {r['sha256'][:12]}…)")
                        st.rerun()
                    except api.ApiError as e:
                        api.show_error(e)
            if st.button("Crear semilla SINTÉTICA de caudal semanal (sólo prueba de flujo)"):
                try:
                    api.post("/nested/hydro/seed")
                    st.rerun()
                except api.ApiError as e:
                    api.show_error(e)
    if not lst:
        st.warning("No hay datasets para esta fuente." + (" Registre una serie de caudal o cree la semilla sintética." if source == "caudal" else ""))
        return
    ds = st.selectbox("Dataset", lst, key=f"nx_ds_{source}",
                      format_func=lambda d: f"{d['nombre']} · {d['frecuencia']} · SHA-256 {d['sha256'][:10]}…" + (" · ⚠ SINTÉTICO" if d["sintetico"] else ""))
    if ds["sintetico"]:
        st.warning("Dataset SINTÉTICO: los resultados sólo comprueban el flujo y no son evidencia científica sobre La Libertad.")
    period = "semana(s)" if ds["frecuencia"] == "semanal" else "mes(es)"
    c1, c2, c3 = st.columns(3)
    task = c1.radio("Tarea", ["clasificacion", "regresion"], key="nx_task", format_func={"clasificacion": "Clasificación del riesgo", "regresion": "Regresión"}.get)
    target, tlabel, unit = opts["objetivos"][source][task]
    c2.text_input("Variable objetivo", f"{tlabel} [{unit}]", disabled=True)
    horizon = c3.selectbox(f"Horizonte ({period})", opts["horizontes"], key="nx_h")
    if source == "spi" and task == "regresion":
        st.info("Este dataset no contiene caudales: la regresión se hace sobre el SPI-3 (adimensional) y NO se presenta como pronóstico de caudal.")
    models = opts["modelos"][task]
    c1, c2 = st.columns(2)
    mode = c1.radio("Modo", ["individual", "comparativo"], horizontal=True, key="nx_mode")
    if mode == "individual":
        sel = [c2.selectbox("Modelo", [m["id"] for m in models], key=f"nx_m_{task}", format_func={m["id"]: m["etiqueta"] for m in models}.get)]
    else:
        sel = c2.multiselect("Modelos a comparar (mismas 5 particiones)", [m["id"] for m in models], default=[m["id"] for m in models], key=f"nx_ms_{task}",
                             format_func={m["id"]: m["etiqueta"] for m in models}.get)
    with st.expander("Espacios de búsqueda de Optuna (documentación)"):
        for m in models:
            if m["id"] in sel:
                st.markdown(f"**{m['etiqueta']}**")
                st.dataframe(pd.DataFrame(list(m["espacio"].items()), columns=["Hiperparámetro", "Rango"]), hide_index=True, width="stretch")
    c1, c2, c3, c4 = st.columns(4)
    metrics = opts["metricas"][task]
    metric = c1.selectbox("Métrica primaria (Optuna)", list(metrics), format_func=metrics.get, key=f"nx_met_{task}")
    budget = c2.selectbox("Ensayos por modelo y pliegue", ["evaluacion", "rapida", "personalizado"], key="nx_budget",
                          format_func={"evaluacion": "Evaluación (20)", "rapida": "Prueba rápida (2) – NO científica", "personalizado": "Personalizado (5–50)"}.get)
    trials = 20 if budget == "evaluacion" else 2 if budget == "rapida" else c2.number_input("Ensayos", 5, 50, 20, key="nx_tr")
    seed = c3.number_input("Semilla", 0, 2**31 - 1, 42, key="nx_seed")
    njobs = c4.number_input("Hilos de CPU", 1, 8, 1, key="nx_jobs")
    c1, c2, c3 = st.columns(3)
    rule, rmin = "balanced_accuracy", 0.7
    if task == "clasificacion":
        rule = c1.selectbox("Criterio de umbral (OOF interno)", ["balanced_accuracy", "recall_min"], key="nx_rule",
                            format_func={"balanced_accuracy": "Máxima exactitud balanceada", "recall_min": "Recall mínimo de riesgo"}.get)
        if rule == "recall_min":
            rmin = c2.slider("Recall mínimo", 0.3, 0.95, 0.7, 0.05, key="nx_rmin")
    tb = c3.number_input("Presupuesto de tiempo (min; 0 = sin límite)", 0, 1440, 0, key="nx_tb")
    st.checkbox("Evaluación temporal anidada 5 × 3 (obligatoria para resultados científicos)", value=True, disabled=True, key="nx_5x3")
    fits = len(sel) * 5 * (int(trials) * 3 + (3 if task == "clasificacion" else 0) + 1)
    heavy = any(m in ("stacking_rf_lgbm", "svc", "svr") for m in sel)
    st.caption(f"Costo estimado: {len(sel)} modelo(s) × 5 externos × (3 internos × {trials} ensayos + reentrenamientos) ≈ **{fits} ajustes**"
               + (". El stacking (5 ajustes internos por ajuste) y SVM son los más lentos." if heavy else ".")
               + (" Prueba rápida: el resultado se etiquetará como NO científico." if int(trials) < 5 else ""))
    if metric != list(metrics)[0]:
        st.warning(f"Métrica primaria distinta de la predeterminada: los resultados no son comparables con ejecuciones que usaron {list(metrics)[0]}.")
    if st.button("🔎 Verificar datos para 5 × 3", key="nx_check"):
        try:
            st.session_state.nx_chk = api.post("/nested/check", json={"source": source, "dataset_id": ds["id"], "task": task, "horizon": int(horizon)})
        except api.ApiError as e:
            api.show_error(e)
    chk = st.session_state.get("nx_chk")
    if chk:
        if chk["evaluable"]:
            st.success(f"Evaluable: {chk['filas']} filas · objetivo {chk['objetivo_etiqueta']} [{chk['unidad']}] · referencia sin fuga hasta {chk['referencia_hasta']}"
                       + (f" · prevalencia {chk['prevalencia']:.1%}" if chk.get("prevalencia") is not None else ""))
            st.dataframe(pd.DataFrame(chk["externos"]), hide_index=True, width="stretch")
            for n in chk.get("notas", []):
                st.caption(f"• {n}")
        else:
            st.error("No evaluable con el esquema 5 × 3 (no se reducen pliegues ni se usa partición aleatoria):")
            for pmsg in chk["problemas"][:15]:
                st.caption(f"• {pmsg}")
    rep = st.checkbox("Repetir aunque exista una ejecución idéntica completada", key="nx_rep")
    if st.button("▶️ Iniciar entrenamiento anidado", type="primary", disabled=not can_run or not sel, key="nx_go"):
        body = {"source": source, "dataset_id": ds["id"], "task": task, "horizon": int(horizon), "target": target, "models": sel, "primary_metric": metric,
                "trials": int(trials), "seed": int(seed), "threshold_rule": rule, "recall_min": float(rmin), "n_jobs": int(njobs),
                "time_budget_min": float(tb) if tb else None, "nested_5x3": True, "repetir": rep}
        try:
            r = api.post("/nested/runs", json=body)
            st.session_state.nx_run = r["run_id"]
            st.success(f"Ejecución {r['run_id']} {STATE_ICON.get(r['estado'], r['estado'])}. Vea el progreso en «📡 Monitoreo».")
        except api.ApiError as e:
            api.show_error(e)


# --------------------------------------------------------------------------- monitoreo
def _pick(runs: list[dict], key: str, states: tuple | None = None) -> dict | None:
    lst = [r for r in runs if states is None or r["estado"] in states]
    if not lst:
        return None
    ids = [r["run_id"] for r in lst]
    cur = st.session_state.get("nx_run")
    rid = st.selectbox("Ejecución", ids, index=ids.index(cur) if cur in ids else 0, key=key,
                       format_func=lambda i: next(f"{STATE_ICON.get(r['estado'], r['estado'])} · {i[:8]} · {r['tarea']} · h={r['horizonte']} · "
                                                  f"{', '.join(r['modelos'])} · {str(r['creado'])[:16]}" for r in lst if r["run_id"] == i))
    return next(r for r in lst if r["run_id"] == rid)


def _monitor() -> None:
    try:
        runs = api.get("/nested/runs")
    except api.ApiError as e:
        api.show_error(e)
        return
    run = _pick(runs, "nx_mon_sel")
    if run is None:
        st.info("Aún no hay ejecuciones.")
        return
    _live(run["run_id"])


@st.fragment(run_every=2)
def _live(run_id: str) -> None:
    try:
        r = api.get(f"/nested/runs/{run_id}")
    except api.ApiError as e:
        api.show_error(e)
        return
    pg = r["progreso"]
    last = pg.get("ultimo") or {}
    c = st.columns(4)
    c[0].metric("Estado", STATE_ICON.get(r["estado"], r["estado"]))
    c[1].metric("Pliegue externo", f"{last.get('externo', '—')} / 5")
    c[2].metric("Pliegue interno", f"{last.get('interno', '—')} / 3")
    c[3].metric("Ensayo", f"{last.get('ensayo', '—')} / {r['ensayos']}")
    st.progress(min(1.0, float(last.get("progreso") or (1.0 if r["estado"] == "completed" else 0.0))),
                text=f"Etapa: {last.get('etapa', '—')} · modelo {last.get('modelo', '—')}")
    el, eta = last.get("transcurrido_s"), last.get("restante_aprox_s")
    st.caption(f"run_id {r['run_id']} · {r['fuente']} #{r['dataset_id']} (SHA-256 {str(r['dataset_sha256'])[:12]}…) · {r['tarea']} · objetivo {r['objetivo']} · "
               f"h={r['horizonte']} · modelos {', '.join(r['modelos'])} · semilla {r['semilla']}"
               + (f" · transcurrido {el / 60:.1f} min" if el else "") + (f" · restante ≈ {eta / 60:.1f} min (aproximado)" if eta else ""))
    if last.get("mejor_interno") is not None:
        st.caption(f"Mejor métrica interna del pliegue actual: {last['mejor_interno']:.4f}")
    if pg.get("mejores_parametros"):
        b = pg["mejores_parametros"]
        st.caption(f"Mejores hiperparámetros (externo {b['externo']}, {b['modelo']}): {b['parametros']}")
    if pg["pliegues_concluidos"]:
        st.markdown("**Resultados externos de pliegues CONCLUIDOS** (definitivos para su pliegue):")
        st.dataframe(pd.DataFrame([{"modelo": e["modelo"], "pliegue": e["externo"], **e["metricas"], "segundos": e["duracion_s"]} for e in pg["pliegues_concluidos"]]),
                     hide_index=True, width="stretch")
    if r["estado"] in ("queued", "running"):
        st.caption("Resultados provisionales: la evaluación no está terminada.")
        if api.can("anidado:ejecutar") and not _guest() and st.button("⏹️ Cancelar (entre ensayos/pliegues)", key=f"nx_cancel_{run_id}"):
            try:
                st.info(api.post(f"/nested/runs/{run_id}/cancel")["estado"])
            except api.ApiError as e:
                api.show_error(e)
    for w in pg.get("avisos", []):
        st.warning(w)
    if r.get("error"):
        (st.error if r["estado"] == "failed" else st.warning)(r["error"])


# --------------------------------------------------------------------------- resultados
def _results() -> None:
    try:
        runs = api.get("/nested/runs")
    except api.ApiError as e:
        api.show_error(e)
        return
    run = _pick(runs, "nx_res_sel", ("completed", "cancelled", "failed"))
    if run is None:
        st.info("No hay ejecuciones terminadas.")
        return
    try:
        res = api.get(f"/nested/runs/{run['run_id']}", params={"resultados": True}).get("resultados")
    except api.ApiError as e:
        api.show_error(e)
        return
    if not res or not res.get("modelos"):
        st.warning(f"La ejecución {run['run_id'][:8]} no produjo resultados evaluables. " + (run.get("error") or ""))
        return
    rid = run["run_id"]
    et, ef = functools.partial(_export, rid, "tabla"), functools.partial(_export, rid, "figura")
    d = res["datos"]
    task = res["configuracion"]["task"]
    src = f"Ejecución {rid[:8]} · dataset {d['nombre']} (SHA-256 {str(d['sha256'])[:12]}…)"
    if res["estado"] != "completado":
        st.error(f"Ejecución {res['estado'].upper()} ({res.get('motivo') or ''}): se muestran sólo los pliegues concluidos; NO es una evaluación terminada.")
    for w in res.get("advertencias", []):
        st.warning(w)
    st.info(R.ADVERTENCIA_NESTED)
    ui.figura(NF.cv_diagram(res, src), "nx_diag", on_export=ef)
    ui.tabla(Tabla(R.config_table(res), "Configuración y búsqueda", "—", src,
                   R.caption("la configuración completa de la ejecución.", "—", "todos los parámetros", "identifica dataset, semilla y diseño de forma reproducible.",
                             "—", "trazabilidad de la evaluación.")), "nx_cfg", on_export=et)
    ui.tabla(Tabla(R.splits_table(res), "Fronteras temporales de la validación 5 × 3", "fechas", src,
                   "Cada fila es una ventana; la fecha objetivo del entrenamiento termina antes del inicio de su validación (purga ≥ horizonte).",
                   limitaciones="Las ventanas recientes pueden tener un régimen climático distinto."), "nx_splits", on_export=et)
    fig = NF.models_by_fold(res, res["configuracion"]["primary_metric"], src)
    if fig:
        ui.tabla(Tabla(pd.DataFrame(res["comparacion"]).round(4), "Comparación de modelos (mismas 5 particiones)", res["configuracion"]["primary_metric"], src,
                       "Media y valores por pliegue de la métrica primaria externa de cada candidato.", limitaciones=R.ADVERTENCIA_INFERENCIA), "nx_cmp", on_export=et)
        ui.figura(fig, "nx_cmp_fig", on_export=ef)
    for m, rec in res["modelos"].items():
        st.subheader(rec["etiqueta"])
        if not rec["pliegues"]:
            st.error(f"{rec['estado']}: {rec.get('motivo') or ''}")
            continue
        if rec["estado"] != "completado":
            st.warning(f"Modelo {rec['estado']}: {len(rec['pliegues'])} de 5 pliegues.")
        ui.tabla(Tabla(R.fold_table(res, m), f"Resultados por pliegue externo – {rec['etiqueta']}", d["unidad"], src,
                       R.caption("una fila por pliegue externo con las métricas sobre outer_val y las referencias.", d["unidad"], f"{len(rec['pliegues'])} pliegues",
                                 "desempeño en periodos futuros no usados para ajustar hiperparámetros ni umbrales.", R.ADVERTENCIA_INFERENCIA, NF.VIG)),
                 f"nx_f_{m}", on_export=et)
        ui.tabla(Tabla(R.summary_table(res, m), f"Resumen entre pliegues – {rec['etiqueta']}", d["unidad"], src,
                       R.caption("media, desviación, mediana, rango e IC95 t entre los 5 pliegues.", d["unidad"], "pliegues externos",
                                 "tendencia central y dispersión del desempeño fuera de muestra.", R.ADVERTENCIA_INFERENCIA, R.ADVERTENCIA_NESTED)),
                 f"nx_s_{m}", on_export=et)
        ui.figura(NF.optuna_history(res, m, src, "maximize" if task == "clasificacion" else "minimize"), f"nx_o_{m}", on_export=ef)
        ui.tabla(Tabla(R.params_table(res, m), f"Mejores hiperparámetros por pliegue – {rec['etiqueta']}", "—", src,
                       "Hiperparámetros elegidos SOLO con los 3 pliegues internos de cada pliegue externo.",
                       limitaciones="No implican que un valor sea causalmente mejor."), f"nx_p_{m}", on_export=et)
        f = NF.param_stability(res, m, src)
        if f:
            ui.figura(f, f"nx_ps_{m}", on_export=ef)
        if task == "clasificacion":
            ui.figura(NF.roc_pr(res, m, src), f"nx_roc_{m}", on_export=ef)
            ui.figura(NF.confusion_grid(res, m, src), f"nx_cm_{m}", on_export=ef)
        else:
            ui.figura(NF.regression_errors(res, m, src, d["unidad"]), f"nx_err_{m}", on_export=ef)
            eb = rec["pliegues"][-1]["metricas"].get("errores", {})
            if eb.get("estacion"):
                ui.tabla(Tabla(pd.DataFrame(eb["estacion"]).round(4), f"Error por estación (último pliegue) – {rec['etiqueta']}", d["unidad"], src,
                               "MAE y sesgo por estación en la ventana externa más reciente.", limitaciones="Una sola ventana; pocas filas por estación."),
                         f"nx_eb_{m}", on_export=et)
        ui.figura(NF.baselines(res, m, src, task, d["unidad"]), f"nx_b_{m}", on_export=ef)
        for kind in ("intrinseca", "permutacion"):
            f = NF.importance(res, m, src, kind, d.get("etiquetas_variables", {}))
            if f:
                ui.figura(f, f"nx_i_{kind}_{m}", on_export=ef)
    ui.figura(NF.durations(res, src), "nx_dur", on_export=ef)
    if api.can("anidado:exportar") and st.toggle("Preparar reporte Excel (configuración, CV, versiones, semilla, hash, métricas y advertencias)", key="nx_xlsx"):
        try:
            st.download_button("⬇ Reporte de la ejecución (Excel)", api.get(f"/nested/runs/{rid}/report.xlsx", raw=True), f"anidado_{rid[:8]}.xlsx",
                               "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key="nx_xlsx_dl")
        except api.ApiError as e:
            api.show_error(e)


def _history() -> None:
    try:
        runs = api.get("/nested/runs")
    except api.ApiError as e:
        api.show_error(e)
        return
    if not runs:
        st.info("Sin ejecuciones registradas.")
        return
    df = pd.DataFrame([{"run_id": r["run_id"][:8], "estado": STATE_ICON.get(r["estado"], r["estado"]), "usuario": r["usuario"], "fuente": r["fuente"],
                        "dataset": r["dataset_id"], "SHA-256": str(r["dataset_sha256"])[:12], "tarea": r["tarea"], "h": r["horizonte"],
                        "modelos": ", ".join(r["modelos"]), "ensayos": r["ensayos"], "semilla": r["semilla"], "pliegues completados": r["pliegues_completados"],
                        "sintético": "sí" if r["sintetico"] else "no", "inicio (UTC)": str(r["inicio"])[:19], "fin (UTC)": str(r["fin"])[:19]} for r in runs])
    ui.tabla(Tabla(df, "Historial de ejecuciones anidadas", "—", "Tabla nested_runs",
                   "Cada ejecución guarda su configuración, el hash del dataset, los pliegues completados y su estado final.",
                   limitaciones="Las ejecuciones canceladas o fallidas conservan sus pliegues completados, pero no son evaluaciones terminadas."),
             "nx_hist")
