"""Análisis exploratorio de datos (EDA) reproducible.

Devuelve estructuras serializables; las figuras se construyen en ``ml.viz.figures``
a partir de estos resultados (pantalla y reportes usan la misma fuente)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from ml.data.schema import CANONICAL, DICTIONARY
from ml.data.stations import STATION_BY_CODE
from ml.preprocessing.spi import SPICalculator, spi_category

NUMERIC = CANONICAL[2:]


def reference_spi(obs: pd.DataFrame, ref_start: str = "1991-01-01", ref_end: str = "2020-12-31") -> pd.DataFrame:
    """SPI de monitoreo con el periodo normal OMM 1991–2020 (o todo el registro si no alcanza)."""
    ref = obs[(obs["date"] >= ref_start) & (obs["date"] <= ref_end)]
    if ref.groupby("station_code")["date"].nunique().min() < 240 if len(ref) else True:
        ref = obs
    return SPICalculator(scales=(1, 3, 6, 12)).fit(ref).transform(obs)


def descriptive(obs: pd.DataFrame) -> list[dict]:
    rows = []
    for c in NUMERIC:
        s = obs[c].dropna()
        if s.empty:
            continue
        rows.append({"variable": c, "unidad": DICTIONARY[c]["unidad"], "n": int(s.size), "media": float(s.mean()),
                     "desv_est": float(s.std()), "min": float(s.min()), "p25": float(s.quantile(.25)),
                     "mediana": float(s.median()), "p75": float(s.quantile(.75)), "max": float(s.max()),
                     "asimetria": float(stats.skew(s)), "curtosis": float(stats.kurtosis(s))})
    return rows


def outliers_iqr(obs: pd.DataFrame) -> list[dict]:
    rows = []
    for c in NUMERIC:
        s = obs[c].dropna()
        if s.empty:
            continue
        q1, q3 = s.quantile(.25), s.quantile(.75)
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n = int(((s < lo) | (s > hi)).sum())
        rows.append({"variable": c, "limite_inf": float(lo), "limite_sup": float(hi), "n_atipicos": n,
                     "pct_atipicos": float(n / len(s) * 100)})
    return rows


def run_eda(obs: pd.DataFrame) -> dict:
    obs = obs.copy()
    obs["date"] = pd.to_datetime(obs["date"])
    spi = reference_spi(obs)
    corr = obs[NUMERIC].corr(method="spearman")
    missing = (obs[NUMERIC].isna().mean() * 100).round(3).to_dict()
    miss_station = obs.groupby("station_code")[NUMERIC].apply(lambda g: g.isna().mean() * 100).round(2)
    annual = obs.assign(anio=obs["date"].dt.year).groupby(["station_code", "anio"])["precip_mm"].sum(min_count=10).reset_index()
    clim = obs.assign(mes=obs["date"].dt.month).groupby(["station_code", "mes"])["precip_mm"].mean().reset_index()
    by_station = obs.groupby("station_code").agg(precip_media_mensual=("precip_mm", "mean"),
                                                 precip_anual_media=("precip_mm", lambda s: s.mean() * 12),
                                                 t2m_media=("t2m_c", "mean"), n=("precip_mm", "size")).reset_index()
    by_station["altitud"] = by_station["station_code"].map(lambda c: STATION_BY_CODE.get(c, {}).get("elevation_m"))
    by_station["region"] = by_station["station_code"].map(lambda c: STATION_BY_CODE.get(c, {}).get("region_type"))
    by_station["lat"] = by_station["station_code"].map(lambda c: STATION_BY_CODE.get(c, {}).get("latitude"))
    by_station["lon"] = by_station["station_code"].map(lambda c: STATION_BY_CODE.get(c, {}).get("longitude"))
    spi3 = spi["spi3"].dropna()
    cats = spi["spi3"].map(spi_category).value_counts().to_dict()
    drought_freq = spi.assign(seq=(spi["spi3"] <= -1).astype(float).where(spi["spi3"].notna())).groupby("station_code")["seq"].mean().mul(100).round(2).to_dict()
    # Grupos: costa vs sierra (Mann–Whitney) en precipitación mensual
    reg = obs["station_code"].map(lambda c: STATION_BY_CODE.get(c, {}).get("region_type"))
    costa, sierra = obs.loc[reg == "costa", "precip_mm"].dropna(), obs.loc[reg == "sierra", "precip_mm"].dropna()
    mw = stats.mannwhitneyu(costa, sierra) if len(costa) and len(sierra) else None
    # Tendencia temporal (Mann–Kendall vía Kendall τ con el tiempo) del total anual por estación
    trends = []
    for st, g in annual.dropna().groupby("station_code"):
        if len(g) >= 10:
            t = stats.kendalltau(g["anio"], g["precip_mm"])
            slope = stats.theilslopes(g["precip_mm"], g["anio"])[0]
            trends.append({"station_code": st, "tau": float(t.statistic), "p_valor": float(t.pvalue), "pendiente_sen_mm_anio": float(slope)})
    # Duplicados de series (celdas de grilla idénticas)
    piv = obs.pivot_table(index="date", columns="station_code", values="precip_mm")
    dup_pairs = []
    cols = list(piv.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            a, b = piv[cols[i]], piv[cols[j]]
            m = a.notna() & b.notna()
            if m.sum() > 24 and np.allclose(a[m], b[m]):
                dup_pairs.append([cols[i], cols[j]])
    oni_corr = []
    if obs["oni"].notna().any():
        for st, g in spi.groupby("station_code"):
            m = g["spi3"].notna() & g["oni"].notna()
            if m.sum() > 24:
                r = stats.spearmanr(g.loc[m, "oni"], g.loc[m, "spi3"])
                oni_corr.append({"station_code": st, "rho": float(r.statistic), "p_valor": float(r.pvalue)})
    return {
        "n_registros": int(len(obs)), "n_estaciones": int(obs["station_code"].nunique()),
        "periodo": [str(obs["date"].min().date()), str(obs["date"].max().date())],
        "descriptivos": descriptive(obs), "faltantes_pct": missing,
        "faltantes_por_estacion": miss_station.reset_index().to_dict("records"),
        "duplicados_clave": int(obs.duplicated(["station_code", "date"]).sum()),
        "series_identicas": dup_pairs, "atipicos": outliers_iqr(obs),
        "correlacion_spearman": {"variables": list(corr.columns), "matriz": corr.round(4).fillna(0).to_numpy().tolist()},
        "climatologia_mensual": clim.to_dict("records"), "precip_anual": annual.to_dict("records"),
        "por_estacion": by_station.to_dict("records"),
        "spi3": {"n": int(spi3.size), "media": float(spi3.mean()), "desv": float(spi3.std()),
                 "categorias": cats, "frecuencia_sequia_pct": drought_freq,
                 "histograma": np.histogram(spi3, bins=np.arange(-3.5, 3.6, 0.25))[0].tolist(),
                 "bordes": np.arange(-3.5, 3.6, 0.25).round(2).tolist(),
                 "desbalance": {"sequia_pct": float((spi3 <= -1).mean() * 100), "no_sequia_pct": float((spi3 > -1).mean() * 100)}},
        "serie_spi3": spi[["station_code", "date", "spi3", "precip_mm", "oni"]].assign(date=lambda d: d["date"].dt.strftime("%Y-%m-%d")).round(3).to_dict("records"),
        "comparacion_grupos": None if mw is None else {"prueba": "Mann–Whitney U", "grupos": "costa vs sierra", "variable": "precip_mm",
                                                       "u": float(mw.statistic), "p_valor": float(mw.pvalue),
                                                       "mediana_costa": float(costa.median()), "mediana_sierra": float(sierra.median())},
        "tendencias": trends, "correlacion_oni_spi3": oni_corr,
        "sesgos": [
            "Representatividad espacial: 10 puntos (4 costa, 6 sierra) para una región de ~25 500 km²; la selva alta de Pataz está subrepresentada.",
            "Si la fuente es reanálisis/grilla, los valores son promedios de área (~50 km) y suavizan extremos locales.",
            "En la costa hiperárida, los meses secos con lluvia nula hacen el SPI poco informativo (distribución degenerada).",
        ],
    }
