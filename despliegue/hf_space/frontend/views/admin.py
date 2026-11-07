"""Administración del sistema: parámetros, catálogos, conexiones, respaldos y estado de servicios."""
from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from frontend.components import api, ui


def render() -> None:
    ui.reset_counters("admin")
    ui.header("⚙️ Administración del sistema", "Parámetros, catálogos, conexiones, respaldos, restauración y estado de servicios")
    t1, t2, t3, t4 = st.tabs(["Estado de servicios", "Parámetros", "Catálogos", "Respaldos"])
    with t1:
        try:
            s = api.get("/admin/status")
            c = st.columns(4)
            ui.kpi(c[0], "API", s["api"])
            ui.kpi(c[1], "Base de datos", s["base_datos"]["estado"], s["base_datos"]["version"][:60])
            ui.kpi(c[2], "Latencia BD (ms)", s["base_datos"]["latencia_ms"])
            ui.kpi(c[3], "Disco libre (GB)", s["disco"]["libre_gb"])
            st.caption(f"Tamaño de la base: {s['base_datos']['tamano']} · MLflow: {s['mlflow']['uri']} · procesos en curso: {s['procesos_en_curso']}")
            st.dataframe(pd.DataFrame(s["base_datos"]["tablas"]), hide_index=True, use_container_width=True)
        except api.ApiError as e:
            api.show_error(e)
    with t2:
        try:
            cfg = api.get("/admin/settings")
            st.markdown("**Parámetros de negocio (editables)**")
            for k, v in cfg["parametros"].items():
                with st.form(f"s_{k}"):
                    st.markdown(f"`{k}` – {v['description']}")
                    txt = st.text_area("Valor (JSON)", json.dumps(v["value"], ensure_ascii=False), key=f"t_{k}")
                    if st.form_submit_button("Guardar") and api.can("admin:editar"):
                        try:
                            api.put(f"/admin/settings/{k}", json={"value": json.loads(txt), "description": v["description"]})
                            st.success("Guardado")
                        except (json.JSONDecodeError, api.ApiError) as e:
                            st.error(f"Valor inválido: {e}")
            st.markdown("**Configuración de entorno (solo lectura; se modifica en .env)**")
            st.json(cfg["entorno_solo_lectura"])
        except api.ApiError as e:
            api.show_error(e)
    with t3:
        cats = pd.DataFrame(api.get("/admin/catalogs"))
        st.dataframe(cats, hide_index=True, use_container_width=True)
        if api.can("admin:editar"):
            with st.form("cat"):
                c1, c2, c3 = st.columns(3)
                cat = c1.text_input("Catálogo")
                code = c2.text_input("Código")
                label = c3.text_input("Etiqueta")
                if st.form_submit_button("Agregar/actualizar"):
                    try:
                        api.post("/admin/catalogs", json={"catalog": cat, "code": code, "label": label})
                        st.success("Guardado")
                    except api.ApiError as e:
                        api.show_error(e)
    with t4:
        st.markdown("Respaldo lógico con `pg_dump` (formato custom). La restauración usa `pg_restore --clean` en una transacción "
                    "y requiere rol de superadministrador.")
        if api.can("admin:ejecutar") and st.button("Crear respaldo ahora"):
            try:
                r = api.post("/admin/backup", timeout=900)
                st.success(f"Respaldo {r['archivo']} ({r['bytes'] / 1024:.0f} KB) · SHA-256 {r['sha256'][:16]}…")
            except api.ApiError as e:
                api.show_error(e)
        try:
            bk = api.get("/admin/backups")
            st.dataframe(pd.DataFrame(bk), hide_index=True, use_container_width=True)
            if bk and api.can("admin:ejecutar") and api.can("roles:editar"):
                f = st.selectbox("Restaurar desde", [b["archivo"] for b in bk])
                if st.checkbox("Confirmo que deseo reemplazar la base actual con este respaldo") and st.button("Restaurar", type="primary"):
                    st.success(api.post(f"/admin/restore/{f}", timeout=1800)["mensaje"])
        except api.ApiError as e:
            api.show_error(e)
