"""Explicabilidad de imágenes (Fase 4): puerta de compatibilidad, Grad-CAM++, atención real y máscaras."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from frontend.components import api, ui
from reporting.builder import Tabla

LIMITE = ("Las regiones resaltadas están ASOCIADAS a la puntuación del modelo según el método indicado; no causaron una sequía, no prueban "
          "disponibilidad de agua, precipitación o caudal, no son un índice oficial y no validan la precisión del modelo.")


def render() -> None:
    ui.reset_counters("explicabilidad_img")
    ui.header("🔬 Explicabilidad de imágenes", "Grad-CAM++, mapas de atención y máscaras – sólo para modelos de visión compatibles",
              "**Puerta de compatibilidad.** Grad-CAM++ requiere una red diferenciable con capas convolucionales; los mapas de atención requieren "
              "una arquitectura que calcule atención (p. ej., Vision Transformer). Los modelos tabulares (LR, SVM, RF, XGBoost, LightGBM, stacking) "
              "no producen estos mapas: para ellos se usan coeficientes, importancia por permutación o SHAP (menú Evaluación).\n\n"
              "Se distinguen: **predicción** del modelo, **explicación post hoc**, **anotación de referencia** e **interpretación humana**.")
    try:
        s = api.get("/vision/status")
    except api.ApiError as e:
        api.show_error(e)
        return
    c = st.columns(3)
    c[0].metric("Estado del módulo", "operativo" if s["estado_modulo"] == "operativo" else "PENDIENTE")
    c[1].metric("PyTorch", s["torch"]["detalle"] if s["torch"]["disponible"] else "no instalado")
    c[2].metric("Modelos de visión registrados", len(s["modelos_vision"]))
    if s["requisito_faltante"]:
        st.warning(s["requisito_faltante"])
    tab = pd.DataFrame([{"Modelo": t["modelo"], "Grad-CAM++": "no", "Atención": "no", "Métodos válidos": t["metodos_validos"], "Motivo": t["motivo"]}
                        for t in s["modelos_tabulares"]]
                       + [{"Modelo": f"{v['nombre']} ({v['arquitectura']})", "Grad-CAM++": "sí" if v["capacidades"].get("gradcampp") else "no",
                           "Atención": "sí" if v["capacidades"].get("atencion") else "no", "Métodos válidos": "Grad-CAM++ / atención según capacidades",
                           "Motivo": v["capacidades"].get("motivo") or "—"} for v in s["modelos_vision"]])
    ui.tabla(Tabla(tab, "Compatibilidad de los modelos con cada método de explicación", "—", "Inventario de modelos de la plataforma",
                   "Qué representa: qué método de explicación es válido para cada modelo real de la plataforma. Cómo interpretar: «no» significa que "
                   "el método no es aplicable, no que el modelo sea peor. Arquitectura/capa: se verifica sobre el objeto del modelo, no por su nombre.",
                   limitaciones="Los modelos tabulares no procesan imágenes; ningún mapa de imagen se genera para ellos."), "xi_compat")
    if s["estado_modulo"] != "operativo":
        st.info("Grad-CAM++ y los mapas de atención están PENDIENTES hasta que un administrador registre un checkpoint de visión entrenado "
                "(`python -m ml.vision.cli register …`). Mientras tanto puede revisar las imágenes y sus metadatos en «Datos e imágenes».")
        return
    _explain_ui(s)


def _explain_ui(s: dict) -> None:
    try:
        dss = api.get("/images/datasets")
    except api.ApiError as e:
        api.show_error(e)
        return
    if not dss:
        st.info("No hay datasets de imágenes.")
        return
    c1, c2 = st.columns(2)
    ds = c1.selectbox("Dataset", dss, format_func=lambda d: f"{d['name']} ({d['code']})", key="xi_ds")
    items = api.get(f"/images/datasets/{ds['id']}/items", params={"size": 500})["items"]
    groups = sorted({i["group_id"] or "sin grupo" for i in items})
    g = c2.selectbox("Grupo", ["Todos"] + groups, key="xi_g")
    items = [i for i in items if g == "Todos" or (i["group_id"] or "sin grupo") == g]
    if not items:
        st.info("Sin imágenes.")
        return
    it = st.selectbox("Imagen", items, format_func=lambda i: f"{i['original_name']} · {i['group_id'] or 'sin grupo'}", key="xi_img")
    vms = s["modelos_vision"]
    vm = st.selectbox("Modelo de visión", vms, format_func=lambda v: f"{v['nombre']} · {v['arquitectura']} · SHA-256 {v['sha256'][:10]}…"
                      + (" · SINTÉTICO" if v["sintetico"] else ""), key="xi_vm")
    caps = vm["capacidades"]
    methods = (["gradcampp"] if caps.get("gradcampp") else []) + (["atencion", "rollout"] if caps.get("atencion") else [])
    if not methods:
        st.warning(f"El modelo no admite Grad-CAM++ ni atención: {caps.get('motivo')}")
        return
    c1, c2, c3 = st.columns(3)
    method = c1.selectbox("Método", methods, key="xi_m", format_func={"gradcampp": "Grad-CAM++", "atencion": "Atención CLS (capa/cabeza)",
                                                                       "rollout": "Attention rollout"}.get)
    target = c2.selectbox("Clase a explicar", list(range(len(vm["clases"]))), format_func=lambda k: f"{k} – {vm['clases'][k]}", key="xi_c")
    layer, head = None, None
    if method == "gradcampp":
        layer = c3.selectbox("Capa convolucional", caps["capas_cam"], index=len(caps["capas_cam"]) - 1, key="xi_l")
    elif method == "atencion":
        layer = c3.selectbox("Capa de atención", caps["capas_atencion"], index=len(caps["capas_atencion"]) - 1, key="xi_la")
        h = st.selectbox("Cabeza", ["promedio"] + list(range(8)), key="xi_h")
        head = None if h == "promedio" else int(h)
    if not api.can("imagenes:ejecutar") or st.session_state.get("invitado"):
        st.info("Su rol permite consultar explicaciones guardadas, pero no calcular nuevas.")
        return
    if st.button("Calcular explicación", type="primary", key="xi_go"):
        try:
            st.session_state.xi_res = api.post("/vision/explain", json={"image_uid": it["uid"], "model_id": vm["id"], "method": method, "target": int(target),
                                                                        "layer": layer, "head": head})
        except api.ApiError as e:
            api.show_error(e)
    r = st.session_state.get("xi_res")
    if not r:
        return
    if r["estado"] != "evaluado":
        st.error(f"No evaluable: {r.get('motivo')}")
        return
    cols = st.columns(3)
    cols[0].image(api.get(f"/images/items/{r['imagen_uid']}/preview", params={"max_side": 512}, raw=True), caption="Imagen original (vista reducida)")
    if api.can("imagenes:exportar"):
        cols[1].image(api.get(f"/vision/explanations/{r['explicacion_id']}/heatmap.png", raw=True), caption=f"Mapa {r['metodo_nombre']} (0–1, viridis)")
        cols[2].image(api.get(f"/vision/explanations/{r['explicacion_id']}/overlay.png", raw=True), caption="Overlay sobre la imagen")
    st.caption(r["caption"])
    st.warning(LIMITE)
    ui.tabla(Tabla(pd.DataFrame([{"explicacion_id": r["explicacion_id"][:16], "run_id": r["run_id"][:12], "imagen": r["imagen_uid"][:8],
                                  "clase": r["clase_nombre"], "puntuacion": r["puntuacion"], "capa": r.get("capa"), "metodo": r["metodo"],
                                  "entrada": f"{r['tamano_entrada']} px", "original": r["tamano_original"], "modelo_sha256": r["modelo_sha256"][:12]}]),
                   "Parámetros de la explicación", "—", f"Modelo {vm['nombre']}", r["caption"], limitaciones=LIMITE), "xi_par")
