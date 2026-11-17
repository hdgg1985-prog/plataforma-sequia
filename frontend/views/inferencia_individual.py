"""Inferencia individual (Fase 6): release aprobado → entrada validada → predicción con severidad, incertidumbre y explicación."""
from __future__ import annotations

from datetime import date

import pandas as pd
import streamlit as st

from frontend.components import api, ui
from ml.viz import figures as F
from reporting.builder import Tabla

STATE = {"aprobado": "✅ aprobado", "experimental": "🧪 experimental", "obsoleto": "⛔ obsoleto"}


def render() -> None:
    try:
        stt = api.get("/inference/status")
        rels = [r for r in api.get("/inference/releases") if r["estado"] != "obsoleto"]
    except api.ApiError as e:
        api.show_error(e)
        return
    with st.expander("Tareas disponibles", expanded=not rels):
        st.dataframe(pd.DataFrame(stt["tareas"]), hide_index=True, width="stretch")
    if not rels:
        st.info("No hay versiones de modelo registradas para inferencia. Un usuario con permiso «modelos:editar» debe registrar un release "
                "(se firma el artefacto y se adjunta su certificación).")
        _register()
        return
    st.markdown("#### 1. Tarea y modelo registrado")
    c1, c2 = st.columns(2)
    task = c1.radio("Tarea", sorted({r["tarea"] for r in rels}), horizontal=True, key="inf_task",
                    format_func={"clasificacion": "Clasificación de riesgo de sequía", "regresion": "Regresión del SPI-3"}.get)
    cand = [r for r in rels if r["tarea"] == task]
    rel = c2.selectbox("Versión registrada (no se usa «el último» automáticamente)", cand, key=f"inf_rel_{task}",
                       format_func=lambda r: f"{r['codigo']} · {r['algoritmo']} v{r['version']} · h={r['horizonte_meses']} m · {STATE[r['estado']]}"
                       + (" · SINTÉTICO" if r["sintetico"] else ""))
    cert = rel["certificacion"]
    ui.tabla(Tabla(pd.DataFrame([{"Elemento": k, "Valor": str(v)} for k, v in (
        ("release", rel["codigo"]), ("estado", rel["estado"]), ("modelo", f"{rel['algoritmo']} v{rel['version']}"), ("entrenado", str(rel["entrenado"])[:19]),
        ("SHA-256 artefacto", rel["sha256_artefacto"][:24] + "…"),
        ("dataset de entrenamiento", f"versión id {rel['dataset_version_id']} · SHA-256 {rel['sha256_dataset'][:16]}… (al pronosticar se usa la versión más reciente de la misma fuente)"),
        ("periodo de entrenamiento", cert.get("periodo_entrenamiento")), ("periodo de prueba", cert.get("periodo_prueba")), ("estaciones evaluadas", cert.get("estaciones")),
        ("esquema de certificación", cert.get("esquema")), ("métrica principal (prueba)", f"{cert.get('metrica_principal')} = {cert.get('prueba', {}).get(cert.get('metrica_principal'))}"),
        ("IC95 prueba", cert.get("ic95_prueba")), ("calibración", (cert.get("calibracion") or {}).get("tipo", "no aplica")))]),
        "Versión y certificación del modelo", "—", f"Release {rel['codigo']}",
        "Evidencia GLOBAL del modelo en una colección de casos (CV temporal + prueba independiente). No es una prueba estadística sobre la predicción individual.",
        limitaciones=cert.get("nota", "")), "inf_cert")
    if rel["estado"] != "aprobado":
        st.warning(f"Release {rel['estado'].upper()}: la predicción será una DEMOSTRACIÓN, no una salida operacional.")
    if rel["sintetico"]:
        st.error("DEMOSTRACIÓN — DATOS SINTÉTICOS: no representan mediciones de La Libertad.")
    st.markdown("#### 2–3. Estación, fecha de emisión y predictores")
    stations = cert.get("estaciones") or []
    c1, c2 = st.columns(2)
    station = c1.selectbox("Estación", stations, key="inf_st")
    ref = c2.date_input("Fecha de emisión (mes)", value=date(2024, 6, 1), key="inf_date")
    over = {}
    with st.expander("Modificar predictores (análisis exploratorio; queda registrado)"):
        st.caption("Sólo variables del contrato del modelo. No se aceptan variables objetivo ni información posterior a la fecha de emisión.")
        txt = st.text_area("Pares variable=valor, uno por línea (p. ej., oni=1.2)", key="inf_over")
        for line in (txt or "").splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                over[k.strip()] = v.strip()
    body = {"release_id": rel["id"], "station": station, "ref_date": str(ref), "overrides": over}
    st.markdown("#### 4. Calidad y aplicabilidad de la entrada")
    try:
        val = api.post("/inference/validate", json=body)
    except api.ApiError as e:
        api.show_error(e)
        return
    ap = val["aplicabilidad"]
    (st.success if ap["estado"].startswith("Sin alertas") else st.warning)(ap["estado"])
    st.caption(ap["alcance"])
    st.dataframe(pd.DataFrame(ap["comprobaciones"]), hide_index=True, width="stretch")
    if ap["fuera_de_rango"]:
        st.dataframe(pd.DataFrame(ap["fuera_de_rango"]), hide_index=True, width="stretch")
    for n in val["notas"]:
        st.caption(f"• {n}")
    st.markdown("#### 5. Confirmar")
    if not api.can("prediccion:ejecutar"):
        st.info("Su rol no permite generar predicciones.")
        return
    if st.button("Generar predicción individual", type="primary", key="inf_go"):
        try:
            st.session_state.inf_res = api.post("/inference/predict", json={**body, "confirmar": True})
        except api.ApiError as e:
            api.show_error(e)
    r = st.session_state.get("inf_res")
    if r:
        _show(r)


def _show(r: dict) -> None:
    st.markdown("#### 6. Resultados")
    for w in r["advertencias"][:3]:
        st.warning(w)
    res = r["resultado"]
    du = r.get("datos_usados")
    if du:
        st.caption(f"Datos de entrada: {du['dataset']} · versión id {du['dataset_version_id']} (hasta {du['hasta'][:7]}) · "
                   f"SHA-256 {du['sha256'][:16]}…" + ("" if du["es_la_de_entrenamiento"] else " · versión posterior a la del entrenamiento"))
    st.subheader("Resultado individual")
    c = st.columns(4 if r["tarea"] == "regresion" else 3)
    if r["tarea"] == "regresion":
        c[0].metric("SPI-3 pronosticado", f"{res['valor']:.2f}", help=f"Objetivo {r['fecha_objetivo']} (h = {r['horizonte_meses']} meses)")
        c[1].metric("Categoría SPI descriptiva", res["categoria_spi_descriptiva"])
        c[2].metric("Diferencia vs persistencia", f"{r['referencias']['diferencia vs persistencia']:+.2f}")
        p = res.get("probabilidad_sequia_indicativa")
        c[3].metric("Probabilidad de sequía (indicativa)", f"{p:.0%}" if p is not None else "—", help=res.get("metodo_probabilidad"))
    else:
        c[0].metric("Score clase positiva", f"{res['score_clase_positiva']:.3f}", help=res["tipo_score"])
        c[1].metric("Umbral registrado", f"{res['umbral']:.3f}" if res["umbral"] is not None else "—", help=res["origen_umbral"])
        c[2].metric("Clase predicha", "1 = sequía" if res["clase_predicha"] == 1 else "0 = sin sequía")
        st.caption(f"Clase positiva: {res['clase_positiva']}. Tipo de score: {res['tipo_score']}.")
        st.bar_chart(pd.Series(res["probabilidades"]), horizontal=True)
    st.subheader("Severidad y regla aplicada")
    sv = r["severidad"]
    st.markdown(f"**{sv['categoria']}** — {sv['motivo']}")
    if sv.get("regla"):
        st.caption(f"Regla {sv['regla'].get('rule_set')} v{sv['regla'].get('version')} · fuente: {sv['regla'].get('source')} · {sv['regla'].get('warnings', '')}")
    st.subheader("Incertidumbre")
    st.json(r["incertidumbre"], expanded=False)
    st.subheader("Explicación del modelo")
    ex = r.get("explicacion") or {}
    if ex.get("contribuciones"):
        ui.figura(F.local_contrib(ex["contribuciones"], f"Inferencia {r['inferencia_id'][:8]}"), "inf_contrib")
        st.caption(f"{ex['metodo']}. {ex['propiedad']}. {ex['limite']}")
    st.subheader("Calidad y aplicabilidad")
    st.markdown(r["aplicabilidad"]["estado"])
    st.subheader("Advertencias y límites")
    for w in r["advertencias"]:
        st.caption(f"• {w}")
    st.markdown("#### 7. Exportar")
    st.caption(f"inferencia_id {r['inferencia_id']} · hash de entrada {r['hash_entrada'][:16]}…")
    if api.can("prediccion:exportar"):
        fmt = st.selectbox("Formato de la ficha", ["pdf", "docx", "xlsx"], key="inf_fmt")
        if st.toggle("Preparar ficha", key="inf_prep"):
            try:
                mime = {"pdf": "application/pdf", "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                        "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"}[fmt]
                st.download_button(f"⬇ Ficha {fmt.upper()}", api.get(f"/inference/records/{r['inferencia_id']}/ficha.{fmt}", raw=True),
                                   f"inferencia_{r['inferencia_id'][:8]}.{fmt}", mime, key="inf_dl")
            except api.ApiError as e:
                api.show_error(e)


def _register() -> None:
    if not api.can("modelos:editar"):
        return
    try:
        mods = api.get("/models")
    except api.ApiError:
        return
    prod = [v for m in mods for v in m.get("versiones", m.get("versions", [])) if v.get("stage", v.get("etapa")) == "produccion"] if isinstance(mods, list) else []
    st.caption("Registrar un release desde una versión en producción (se verifica su SHA-256 y se firma).")
    mvid = st.number_input("ID de la versión de modelo", 1, 10_000, key="inf_mvid")
    if st.button("Registrar release (experimental)", key="inf_reg"):
        try:
            st.success(api.post("/inference/releases", json={"model_version_id": int(mvid)})["codigo"])
            st.rerun()
        except api.ApiError as e:
            api.show_error(e)
    _ = prod
