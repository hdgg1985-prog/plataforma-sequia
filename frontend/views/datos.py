"""Gestión de datos: datasets, versiones, procedencia, importación, validación y consulta."""
from __future__ import annotations

import time

import pandas as pd
import streamlit as st

from frontend.components import api, ui
from reporting.builder import Tabla


def render() -> None:
    ui.reset_counters("datos")
    ui.header("🗂️ Gestión de datos", "Datasets versionados con procedencia, validación de esquema y ETL",
              "**Flujo recomendado:** 1) cargar datos semilla (sintéticos) para probar; 2) importar el dataset público "
              "NASA POWER + ONI; 3) activarlo para que el dashboard, el EDA y los modelos lo usen. Los datos sintéticos se "
              "marcan siempre como tales. Formato canónico: `station_code, date, precip_mm` (+ opcionales t2m_c, tmax_c, "
              "tmin_c, rh_pct, wind_ms, radiation_mj, evap_flux_mj, oni).")
    try:
        dss = api.get("/datasets")
    except api.ApiError as e:
        api.show_error(e)
        return
    rows = [{"ID": d["id"], "Nombre": d["name"], "Tipo": "SINTÉTICO" if d["is_synthetic"] else d["source"]["kind"],
             "Fuente": d["source"]["institution"], "Licencia": d["source"]["license"], "Versiones": len(d["versions"]),
             "Activo": "✅" if d["is_active"] else ""} for d in dss]
    if rows:
        ui.tabla(Tabla(pd.DataFrame(rows), "Datasets registrados", "—", "Tabla datasets (PostgreSQL)",
                       f"{len(rows)} dataset(s); {sum(d['is_synthetic'] for d in dss)} sintético(s).",
                       observaciones="Sólo un dataset está activo a la vez."), "ds_list")
    if api.can("datos:crear"):
        t1, t2, t3 = st.tabs(["Datos semilla", "Dataset público (NASA POWER + ONI)", "Cargar archivo CSV/Excel"])
        with t1:
            st.write("Genera 44 años de datos mensuales **sintéticos** reproducibles (semilla fija) para 10 puntos.")
            try:
                seed = api.get("/datasets/seed/status")
            except api.ApiError:
                seed = {"habilitado": False, "mensaje": "Estado de los datos semilla no disponible"}
            if not seed.get("habilitado"):
                st.info("🔒 **Visible sólo como referencia.** La plataforma opera únicamente con datos reales: los datos semilla "
                        "sintéticos no se pueden cargar, entrenar ni publicar (se habilitan sólo para pruebas con `ALLOW_SYNTHETIC=1`).")
            if st.button("Cargar datos semilla", disabled=not seed.get("habilitado")):
                try:
                    r = api.post("/datasets/seed")
                    st.success(f"Versión {r['version_id']} registrada con {r['n_rows']} filas")
                except api.ApiError as e:
                    api.show_error(e)
        with t2:
            st.write("Descarga desde la API de **NASA POWER** (precipitación corregida, temperatura, humedad, viento, radiación) "
                     "y el **ONI** de NOAA CPC. Requiere conexión a internet.")
            c1, c2, c3 = st.columns(3)
            y0 = c1.number_input("Año inicial", 1981, 2030, 1981)
            y1 = c2.number_input("Año final", 1981, 2030, 2024)
            act = c3.checkbox("Activar al finalizar", True)
            if st.button("Importar dataset público", type="primary"):
                try:
                    job = api.post("/datasets/import-public", json={"start_year": int(y0), "end_year": int(y1), "activate": act})["job_id"]
                    bar = st.progress(0.0, "Descargando…")
                    for _ in range(600):
                        j = api.get(f"/jobs/{job}")
                        bar.progress(min(1.0, j["avance"] or 0), j["mensaje"] or "")
                        if j["estado"] in ("FINALIZADO", "ERROR"):
                            break
                        time.sleep(1.5)
                    (st.success if j["estado"] == "FINALIZADO" else st.error)(j["mensaje"])
                except api.ApiError as e:
                    api.show_error(e)
        with t3:
            with st.form("upload"):
                f = st.file_uploader("Archivo", type=["csv", "xlsx", "txt"])
                name = st.text_input("Nombre del dataset", "Carga de usuario")
                fmt = st.selectbox("Formato", ["canonico", "senamhi"], format_func=lambda x: {"canonico": "Canónico mensual",
                                                                                               "senamhi": "SENAMHI diario (TXT por espacios o tabla «AÑO / MES / DÍA»)"}[x])
                stc = st.text_input("Código de estación (sólo SENAMHI)", max_chars=10)
                act2 = st.checkbox("Activar", False)
                c1, c2 = st.columns(2)
                val = c1.form_submit_button("Sólo validar")
                sub = c2.form_submit_button("Importar", type="primary")
            if f is not None and (val or sub):
                try:
                    if val:
                        rep = api.post("/datasets/validate", files={"file": (f.name, f.getvalue())})
                        (st.success if rep["ok"] else st.error)("Validación " + ("superada" if rep["ok"] else "fallida"))
                        st.json(rep)
                    else:
                        r = api.post("/datasets/upload", files={"file": (f.name, f.getvalue())},
                                     data={"dataset_name": name, "fmt": fmt, "station_code": stc or "", "activate": str(act2).lower()})
                        st.success(f"Versión {r['version_id']} registrada ({r['n_rows']} filas)")
                except api.ApiError as e:
                    api.show_error(e)
    if not dss:
        return
    st.subheader("Versiones, calidad y procedencia")
    sel = st.selectbox("Dataset", dss, format_func=lambda d: f"{d['id']} – {d['name']}")
    if sel["is_synthetic"] and not sel.get("ejecutable", True):
        st.warning("⚠ Dataset **SINTÉTICO**: se muestra como referencia, pero no puede activarse, entrenarse ni usarse para pronosticar.")
    if api.can("datos:editar") and not sel["is_active"] and sel.get("ejecutable", True) and st.button("Activar este dataset"):
        try:
            api.post(f"/datasets/{sel['id']}/activate")
            st.success("Activado")
            st.rerun()
        except api.ApiError as e:
            api.show_error(e)
    vers = sel["versions"]
    vt = pd.DataFrame([{"Versión ID": v["id"], "N.º": v["version"], "Filas": v["n_rows"], "Desde": v["date_start"], "Hasta": v["date_end"],
                        "SHA-256": v["sha256"][:16] + "…", "Creada": str(v["created_at"])[:19], "Notas": v["notes"]} for v in vers])
    ui.tabla(Tabla(vt, f"Versiones de «{sel['name']}»", "filas", "Tabla dataset_versions",
                   "Cada versión conserva su archivo, huella SHA-256 y reporte de calidad (control de versiones)."), "ds_vers")
    v = st.selectbox("Versión", vers[::-1], format_func=lambda v: f"v{v['version']} (id {v['id']})")
    q = v["quality"]
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Reporte de validación**")
        val = q.get("validacion", {})
        st.write(f"Válido: {'✅' if val.get('ok') else '❌'} · duplicados: {val.get('duplicates')} · estaciones: {len(val.get('stations', []))}")
        miss = pd.DataFrame(list(val.get("missing", {}).items()), columns=["Variable", "% faltante"])
        ui.tabla(Tabla(miss, "Porcentaje de valores faltantes por variable", "%", f"Versión {v['id']}",
                       f"Faltante máximo: {miss['% faltante'].max() if len(miss) else 0:.2f} %."), f"ds_miss_{v['id']}")
        for w in val.get("warnings", []):
            st.caption(f"⚠ {w}")
    with c2:
        st.markdown("**Transformaciones ETL registradas**")
        st.json(q.get("etl", {}))
        st.markdown("**Procedencia**")
        st.json(v.get("provenance", {}), expanded=False)
    st.subheader("Consulta y filtrado de registros")
    c1, c2, c3 = st.columns(3)
    stn = c1.text_input("Estación (código)", "").upper() or None
    d0 = c2.date_input("Desde", value=None)
    d1 = c3.date_input("Hasta", value=None)
    params = {"size": 5000, **({"station": stn} if stn else {}), **({"start": str(d0)} if d0 else {}), **({"end": str(d1)} if d1 else {})}
    try:
        obs = api.get(f"/datasets/versions/{v['id']}/observations", params=params)
        df = pd.DataFrame(obs["items"])
        st.caption(f"{obs['total']} registros (se muestran hasta 5000)")
        st.dataframe(df, hide_index=True, use_container_width=True, height=320)
        c1, c2 = st.columns(2)
        if api.can("datos:exportar"):
            c1.download_button("⬇ Exportar filtrado a Excel", ui.to_excel_bytes(df), f"observaciones_v{v['id']}.xlsx")
        if api.can("datos:eliminar") and c2.button("🗑 Eliminar esta versión"):
            api.delete(f"/datasets/versions/{v['id']}")
            st.success("Versión eliminada")
            st.rerun()
    except api.ApiError as e:
        api.show_error(e)
