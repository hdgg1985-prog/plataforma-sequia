"""Dashboard ejecutivo y operacional (contenido diferenciado por rol)."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from frontend.components import api, ui
from ml.viz import figures as F
from reporting.builder import Tabla


def render() -> None:
    ui.reset_counters("dashboard")
    ui.header("📊 Dashboard", "Estado hidroclimático actual, desempeño de modelos y operación del sistema",
              "Los indicadores se calculan con la referencia de los modelos en producción (PISCOp) y, en los meses que aún no "
              "cubre, con el dataset activo (provisional). El SPI-3 compara la lluvia de los últimos 3 meses con la "
              "climatología de referencia: ≤ −1 indica sequía moderada, ≤ −1,5 severa y ≤ −2 extrema.")
    try:
        d = api.get("/dashboard")
    except api.ApiError as e:
        api.show_error(e)
        return
    for a in d.get("alertas", []):
        {"critico": st.error, "aviso": st.warning}.get(a["nivel"], st.info)(a["mensaje"])
    if "dataset" not in d:
        st.info("No hay dataset activo. Cargue los datos semilla o el dataset público en «Gestión de datos».")
        return
    ds = d["dataset"]
    fuente = f"{ds['nombre']} v{ds['version']} – {ds['fuente']}" + (" (SINTÉTICO)" if ds["sintetico"] else "")
    hs = ds.get("historia")
    if hs:   # la «verdad» (p. ej. PISCOp) en la historia; el dataset activo sólo en los meses que aún no cubre
        fuente = f"SPI-3 de {hs['fuente']} hasta {hs['hasta'][:7]}" + (
            f"; desde {hs['provisional_desde'][:7]}, {hs['provisional_fuente']} (provisional)" if hs.get("provisional_desde") else "")
        st.caption(f"📌 Historia con **{hs['fuente']}** (la referencia con que se entrena y califica el modelo) hasta "
                   f"{hs['hasta'][:7]}" + (f"; los meses desde {hs['provisional_desde'][:7]} usan **{hs['provisional_fuente']}** "
                                           "y son **provisionales** hasta la próxima actualización de PISCOp." if hs.get("provisional_desde") else "."))
    k = d["kpi_sostenibilidad"]
    c = st.columns(5)
    ui.kpi(c[0], "Puntos en sequía (SPI-3 ≤ −1)", f"{k['puntos_en_sequia']} / {k['puntos_total']}", "Último mes disponible")
    ui.kpi(c[1], "Último mes con datos", ds["ultimo_mes"][:7])
    ui.kpi(c[2], "% histórico de meses en sequía", f"{k['pct_meses_sequia_historico']:.1f} %")
    ui.kpi(c[3], "SPI-12 medio actual", None if k["spi12_medio_actual"] is None else f"{k['spi12_medio_actual']:.2f}",
           "Condición hidrológica de largo plazo")
    ui.kpi(c[4], "Alertas emitidas (30 días)", d["predicciones"]["alertas_30_dias"])

    cur = pd.DataFrame(d["estado_actual"])
    regions = st.multiselect("Filtrar por región", ["costa", "sierra"], default=["costa", "sierra"])
    cur_f = cur[cur["region"].isin(regions)]
    col1, col2 = st.columns([1.1, 1])
    with col1:
        if cur_f["spi3"].notna().any():
            ui.figura(F.station_map(cur_f.dropna(subset=["spi3"]).rename(columns={"estacion": "station_code"}), "spi3",
                                    f"SPI-3 por punto – {ds['ultimo_mes'][:7]}", fuente, "SPI-3"), "dash_map")
    with col2:
        t = cur_f[[c for c in ["estacion", "nombre", "cuenca", "precip_mm", "spi3", "spi12", "categoria", "fuente"] if c in cur_f]].round(2)
        ui.tabla(Tabla(t, "Estado actual por punto de observación", "precipitación mm/mes; SPI adimensional", fuente,
                       f"{int((t['spi3'] <= -1).sum())} de {len(t)} puntos filtrados en sequía según SPI-3.",
                       limitaciones="Indicador de déficit de precipitación; no mide caudales ni almacenamiento."), "dash_estado")
    serie = pd.DataFrame(d["serie_spi3"])
    serie["date"] = pd.to_datetime(serie["date"])
    c1, c2 = st.columns(2)
    stn = c1.selectbox("Punto para la tendencia", sorted(serie["station_code"].unique()))
    yr = c2.slider("Periodo", int(serie["date"].dt.year.min()), int(serie["date"].dt.year.max()),
                   (max(int(serie["date"].dt.year.min()), int(serie["date"].dt.year.max()) - 15), int(serie["date"].dt.year.max())))
    sel = serie[(serie["date"].dt.year >= yr[0]) & (serie["date"].dt.year <= yr[1])]
    ui.figura(F.spi_series(sel, stn, fuente), "dash_spi")
    tr = pd.DataFrame(d["tendencia_sequia"])
    tr = tr[(tr["anio"] >= yr[0]) & (tr["anio"] <= yr[1])]
    ui.figura(F.trend_line(tr, "anio", "pct", "Porcentaje anual de meses-punto en sequía", "Año", "Meses en sequía (%)", fuente), "dash_trend")
    with st.expander("🌱 Indicadores de sostenibilidad y ODS relacionados"):
        for o in k["ods"]:
            st.markdown(f"- {o}")
        st.caption("Indicadores de impacto: puntos y meses en sequía, anticipación de alertas (horizonte), cobertura espacial de la vigilancia.")
    if d.get("modelos_produccion") is not None:
        st.subheader("Rendimiento de modelos en producción")
        mp = d["modelos_produccion"]
        if mp:
            rows = [{"Modelo": m["modelo"], "Tarea": m["tarea"], "Horizonte": m["horizonte"], "Versión": m["version"],
                     **{k2: round(v, 4) for k2, v in m["metricas_prueba"].items() if k2 in ("rmse", "mae", "r2", "skill_vs_persistencia",
                                                                                         "auc_roc", "average_precision", "mcc", "recall")}} for m in mp]
            ui.tabla(Tabla(pd.DataFrame(rows), "Modelos en producción y métricas en prueba independiente", "adimensional",
                           "Registro de modelos", "Métricas calculadas sobre el periodo de prueba posterior al corte temporal."), "dash_models")
        else:
            st.info("Sin modelos en producción.")
        if d.get("experimentos"):
            st.markdown("**Estado de experimentos recientes**")
            st.dataframe(pd.DataFrame(d["experimentos"])[["id", "nombre", "estado", "avance", "mensaje"]], hide_index=True, use_container_width=True)
    if d.get("auditoria"):
        a = d["auditoria"]
        st.subheader("Seguridad y auditoría (24 h)")
        c = st.columns(4)
        ui.kpi(c[0], "Eventos", a["eventos_24h"])
        ui.kpi(c[1], "Errores", a["errores_24h"])
        ui.kpi(c[2], "Logins fallidos", a["logins_fallidos_24h"])
        ui.kpi(c[3], "Usuarios activos", a["usuarios_activos"])
    st.subheader("Procesos y predicciones recientes")
    c1, c2 = st.columns(2)
    c1.dataframe(pd.DataFrame(d["procesos"]), hide_index=True, use_container_width=True)
    c2.dataframe(pd.DataFrame(d["predicciones"]["recientes"]), hide_index=True, use_container_width=True)
    st.download_button("⬇ Exportar estado actual (Excel)", ui.to_excel_bytes(cur), "estado_actual.xlsx")
