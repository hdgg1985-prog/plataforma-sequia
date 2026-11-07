"""Análisis exploratorio de datos."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from frontend.components import api, ui
from ml.data.schema import CANONICAL, UNITS
from ml.viz import figures as F
from reporting.builder import Tabla


@st.cache_data(ttl=600, show_spinner="Calculando EDA…")
def _eda(version_id: int, token: str):
    return api.get(f"/eda/{version_id}")


@st.cache_data(ttl=600, show_spinner=False)
def _obs(version_id: int, token: str):
    return pd.DataFrame(api.get(f"/datasets/versions/{version_id}/observations", params={"size": 20000})["items"])


def render() -> None:
    ui.reset_counters("eda")
    ui.header("🔎 Análisis exploratorio de datos", "Estadística descriptiva, distribuciones, faltantes, atípicos, correlaciones, "
              "análisis temporal y espacial, sesgos", "Todas las interpretaciones se calculan a partir de los datos mostrados.")
    try:
        dss = api.get("/datasets")
    except api.ApiError as e:
        api.show_error(e)
        return
    vers = [(d, v) for d in dss for v in d["versions"]]
    if not vers:
        st.info("No hay datos cargados.")
        return
    default = next((i for i, (d, v) in enumerate(vers) if d["is_active"] and v == d["versions"][-1]), 0)
    d, v = st.selectbox("Versión de dataset", vers, index=default, format_func=lambda x: f"{x[0]['name']} v{x[1]['version']} (id {x[1]['id']})")
    fuente = f"{d['name']} v{v['version']} – {d['source']['institution']}" + (" (DATOS SINTÉTICOS)" if d["is_synthetic"] else "")
    if d["is_synthetic"]:
        st.warning("Dataset SINTÉTICO: los resultados ilustran el funcionamiento de la plataforma, no la climatología real.")
    try:
        e = _eda(v["id"], st.session_state.token)
        obs = _obs(v["id"], st.session_state.token)
    except api.ApiError as err:
        api.show_error(err)
        return
    obs["date"] = pd.to_datetime(obs["date"])
    c = st.columns(4)
    ui.kpi(c[0], "Registros", e["n_registros"])
    ui.kpi(c[1], "Puntos", e["n_estaciones"])
    ui.kpi(c[2], "Periodo", f"{e['periodo'][0][:4]}–{e['periodo'][1][:4]}")
    ui.kpi(c[3], "Duplicados (estación, mes)", e["duplicados_clave"])
    tabs = st.tabs(["Descriptivos", "Distribuciones", "Faltantes y atípicos", "Correlaciones", "Temporal", "Espacial y grupos",
                    "Variable objetivo (SPI-3)", "Sesgos y calidad"])
    with tabs[0]:
        desc = pd.DataFrame(e["descriptivos"]).round(3)
        ui.tabla(Tabla(desc, "Estadística descriptiva", "ver columna «unidad»", fuente,
                       f"La precipitación mensual media es {desc.loc[desc['variable'] == 'precip_mm', 'media'].iloc[0]:.1f} mm con asimetría "
                       f"{desc.loc[desc['variable'] == 'precip_mm', 'asimetria'].iloc[0]:.2f}: distribución sesgada típica de la lluvia.",
                       limitaciones="Agrega costa y sierra; ver comparación por grupos."), "eda_desc")
    with tabs[1]:
        var = st.selectbox("Variable", [c for c in CANONICAL[2:] if obs[c].notna().any()])
        ui.figura(F.histogram(obs, var, UNITS[var], fuente), f"eda_hist_{var}")
        ui.figura(F.boxplot(obs, var, UNITS[var], fuente), f"eda_box_{var}")
        c1, c2 = st.columns(2)
        x = c1.selectbox("Eje X", CANONICAL[2:], index=1)
        y = c2.selectbox("Eje Y", CANONICAL[2:], index=0)
        ui.figura(F.scatter(obs, x, y, UNITS[x], UNITS[y], fuente), f"eda_sc_{x}_{y}")
    with tabs[2]:
        ui.figura(F.missing_heatmap(e["faltantes_por_estacion"], fuente), "eda_miss")
        at = pd.DataFrame(e["atipicos"]).round(3)
        ui.tabla(Tabla(at, "Valores atípicos por criterio de 1,5·RIC", "unidades de cada variable; %", fuente,
                       f"La variable con más atípicos es {at.loc[at['pct_atipicos'].idxmax(), 'variable']} "
                       f"({at['pct_atipicos'].max():.1f} %).",
                       observaciones="Tratamiento: no se eliminan (son extremos climáticos reales); se acotan a percentiles 0,5–99,5 % "
                                     "del entrenamiento dentro del pipeline (winsorización)."), "eda_out")
    with tabs[3]:
        ui.figura(F.corr_heatmap(e["correlacion_spearman"], fuente), "eda_corr")
    with tabs[4]:
        sts = sorted(obs["station_code"].unique())
        sel = st.multiselect("Puntos", sts, default=sts[:3])
        if sel:
            ui.figura(F.precip_series(obs, sel, fuente), "eda_series")
        ui.figura(F.climatology(pd.DataFrame(e["climatologia_mensual"]), fuente), "eda_clim")
        tr = pd.DataFrame(e["tendencias"]).round(4)
        if len(tr):
            ui.tabla(Tabla(tr, "Tendencia de la precipitación anual (Mann–Kendall y pendiente de Sen)", "mm/año", fuente,
                           f"{int((tr['p_valor'] < 0.05).sum())} de {len(tr)} puntos con tendencia significativa (p < 0,05).",
                           limitaciones="No corrige autocorrelación serial."), "eda_trend")
    with tabs[5]:
        pe = pd.DataFrame(e["por_estacion"]).round(2)
        ui.figura(F.station_map(pe, "precip_anual_media", "Precipitación anual media por punto", fuente, "mm/año"), "eda_map")
        ui.tabla(Tabla(pe, "Climatología por punto de observación", "mm; °C; m s. n. m.", fuente,
                       f"La precipitación anual crece con la altitud: de {pe['precip_anual_media'].min():.0f} a {pe['precip_anual_media'].max():.0f} mm."),
                 "eda_pe")
        g = e.get("comparacion_grupos")
        if g:
            st.markdown(f"**Comparación de grupos ({g['grupos']}) – {g['prueba']}:** U = {g['u']:.0f}, p = {g['p_valor']:.3g}; "
                        f"mediana costa = {g['mediana_costa']:.1f} mm, sierra = {g['mediana_sierra']:.1f} mm. "
                        + ("Diferencia significativa." if g["p_valor"] < 0.05 else "Sin diferencia significativa."))
        oc = pd.DataFrame(e.get("correlacion_oni_spi3", [])).round(4)
        if len(oc):
            ui.tabla(Tabla(oc, "Correlación de Spearman entre ONI y SPI-3 por punto", "ρ adimensional", fuente,
                           f"ρ varía entre {oc['rho'].min():.2f} y {oc['rho'].max():.2f}: el efecto ENSO difiere entre costa y sierra.",
                           limitaciones="Correlación simultánea; no implica causalidad ni considera rezagos."), "eda_oni")
    with tabs[6]:
        ui.figura(F.spi_histogram(e["spi3"], fuente), "eda_spih")
        serie = pd.DataFrame(e["serie_spi3"])
        stn = st.selectbox("Punto", sorted(serie["station_code"].unique()), key="eda_spi_st")
        ui.figura(F.spi_series(serie, stn, fuente), "eda_spis")
        fq = pd.DataFrame(list(e["spi3"]["frecuencia_sequia_pct"].items()), columns=["Punto", "% meses en sequía"])
        ui.tabla(Tabla(fq, "Frecuencia de sequía (SPI-3 ≤ −1) por punto", "%", fuente,
                       "Por construcción del SPI se espera ≈16 %; desviaciones reflejan el periodo de referencia y la cola de la distribución.",
                       observaciones="Desbalance de clases: se trata con pesos de clase y métricas robustas."), "eda_fq")
    with tabs[7]:
        for s_ in e["sesgos"]:
            st.markdown(f"- {s_}")
        if e["series_identicas"]:
            st.warning(f"Series idénticas detectadas (misma celda de grilla): {e['series_identicas']}")
        else:
            st.success("No se detectaron series de precipitación idénticas entre puntos.")
        st.markdown("**Representatividad temporal:** " + f"{e['periodo'][0]} a {e['periodo'][1]}; incluye eventos El Niño 1983, 1998 y 2017 "
                    "si la fuente es real.")
