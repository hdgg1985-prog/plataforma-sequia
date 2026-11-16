"""Ingeniería de características causal (sólo información disponible hasta el mes t).

Objetivo de regresión: SPI-3 en t+h.  Objetivo de clasificación: sequía
(SPI-3 en t+h ≤ −1, umbral de sequía moderada de McKee).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ml.data.stations import STATION_BY_CODE
from ml.preprocessing.spi import SPICalculator

DROUGHT_THRESHOLD = -1.0

FEATURES = [
    "p_log", "p_log_lag1", "p_log_lag2", "p_sum3_log", "p_sum6_log", "p_sum12_log",
    "spi1", "spi3", "spi6", "spi12", "spi3_lag1", "spi3_lag2", "spi3_delta",
    "t2m_c", "t2m_anom", "dtr_c", "rh_pct", "rh_anom", "wind_ms", "radiation_mj", "evap_flux_mj",
    "oni", "oni_lag1", "oni_lag3", "oni_delta3",
    "month_sin", "month_cos", "tmonth_sin", "tmonth_cos",
    "latitude", "longitude", "elevation_m", "is_sierra",
]

FEATURE_LABELS = {
    "p_log": "Precipitación del mes (log1p mm)", "p_log_lag1": "Precipitación t−1 (log1p mm)",
    "p_log_lag2": "Precipitación t−2 (log1p mm)", "p_sum3_log": "Precipitación acumulada 3 meses (log1p mm)",
    "p_sum6_log": "Precipitación acumulada 6 meses (log1p mm)", "p_sum12_log": "Precipitación acumulada 12 meses (log1p mm)",
    "spi1": "SPI-1 actual", "spi3": "SPI-3 actual", "spi6": "SPI-6 actual", "spi12": "SPI-12 actual",
    "spi3_lag1": "SPI-3 en t−1", "spi3_lag2": "SPI-3 en t−2", "spi3_delta": "Cambio mensual del SPI-3",
    "t2m_c": "Temperatura media (°C)", "t2m_anom": "Anomalía de temperatura (°C)", "dtr_c": "Rango térmico diario (°C)",
    "rh_pct": "Humedad relativa (%)", "rh_anom": "Anomalía de humedad relativa (pp)", "wind_ms": "Viento a 2 m (m/s)",
    "radiation_mj": "Radiación solar (MJ/m²/día)", "evap_flux_mj": "Flujo de evapotranspiración (MJ/m²/día)",
    "oni": "ONI actual (°C)", "oni_lag1": "ONI t−1 (°C)", "oni_lag3": "ONI t−3 (°C)", "oni_delta3": "Tendencia ONI 3 meses (°C)",
    "month_sin": "Mes de referencia (seno)", "month_cos": "Mes de referencia (coseno)",
    "tmonth_sin": "Mes objetivo (seno)", "tmonth_cos": "Mes objetivo (coseno)",
    "latitude": "Latitud (°)", "longitude": "Longitud (°)", "elevation_m": "Altitud (m s. n. m.)", "is_sierra": "Sierra (1) / costa (0)",
}


class FeatureBuilder:
    """Ajusta SPI y climatologías en el periodo de referencia y genera la tabla de modelado."""

    def __init__(self, horizon: int = 1, reference_end: str | None = None):
        self.horizon = horizon
        self.reference_end = reference_end
        self.spi_ = SPICalculator()
        self.clim_: pd.DataFrame | None = None

    def fit(self, obs: pd.DataFrame) -> FeatureBuilder:
        ref = obs if self.reference_end is None else obs[obs["date"] < pd.Timestamp(self.reference_end)]
        self.spi_.fit(ref)
        # Objetivo con OTRA fuente de lluvia (columna opcional precip_obj_mm): los predictores siguen usando
        # precip_mm; sólo el SPI-3 objetivo (y la sequía) se calcula con precip_obj_mm, ajustado en el mismo periodo.
        self.spi_obj_ = None
        if "precip_obj_mm" in obs.columns and obs["precip_obj_mm"].notna().any():
            self.spi_obj_ = SPICalculator(scales=(3,)).fit(ref.assign(precip_mm=ref["precip_obj_mm"]))
        r = ref.assign(month=ref["date"].dt.month)
        self.clim_ = r.groupby(["station_code", "month"])[["t2m_c", "rh_pct"]].mean().rename(
            columns={"t2m_c": "t2m_clim", "rh_pct": "rh_clim"}).reset_index()
        return self

    def transform(self, obs: pd.DataFrame, with_target: bool = True) -> pd.DataFrame:
        h = self.horizon
        df = self.spi_.transform(obs)
        df = df.sort_values(["station_code", "date"]).reset_index(drop=True)
        g = df.groupby("station_code", group_keys=False)
        df["p_log"] = np.log1p(df["precip_mm"])
        df["p_log_lag1"] = g["p_log"].shift(1)
        df["p_log_lag2"] = g["p_log"].shift(2)
        for k in (3, 6, 12):
            df[f"p_sum{k}_log"] = np.log1p(g["precip_mm"].apply(lambda s, k=k: s.rolling(k, min_periods=k).sum()))
        df["spi3_lag1"] = g["spi3"].shift(1)
        df["spi3_lag2"] = g["spi3"].shift(2)
        df["spi3_delta"] = df["spi3"] - df["spi3_lag1"]
        df["month"] = df["date"].dt.month
        df = df.merge(self.clim_, on=["station_code", "month"], how="left")
        df["t2m_anom"] = df["t2m_c"] - df["t2m_clim"]
        df["rh_anom"] = df["rh_pct"] - df["rh_clim"]
        df["dtr_c"] = df["tmax_c"] - df["tmin_c"]
        g = df.groupby("station_code", group_keys=False)
        df["oni_lag1"] = g["oni"].shift(1)
        df["oni_lag3"] = g["oni"].shift(3)
        df["oni_delta3"] = df["oni"] - df["oni_lag3"]
        df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
        df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
        df["target_date"] = df["date"] + pd.DateOffset(months=h)
        tm = df["target_date"].dt.month
        df["tmonth_sin"] = np.sin(2 * np.pi * tm / 12)
        df["tmonth_cos"] = np.cos(2 * np.pi * tm / 12)
        for col in ("latitude", "longitude", "elevation_m"):
            df[col] = df["station_code"].map(lambda c, col=col: STATION_BY_CODE.get(c, {}).get(col, np.nan))
        df["is_sierra"] = df["station_code"].map(
            lambda c: 1.0 if STATION_BY_CODE.get(c, {}).get("region_type") == "sierra" else 0.0)
        if with_target:
            spi_obj = getattr(self, "spi_obj_", None)   # bundles antiguos no tienen el atributo
            if spi_obj is not None and "precip_obj_mm" in obs.columns:
                t = spi_obj.transform(obs.assign(precip_mm=obs["precip_obj_mm"]))[["station_code", "date", "spi3"]]
                df = df.merge(t.rename(columns={"spi3": "spi3_obj"}), on=["station_code", "date"], how="left")
                df = df.sort_values(["station_code", "date"]).reset_index(drop=True)
                base = "spi3_obj"
            else:
                base = "spi3"
            g = df.groupby("station_code", group_keys=False)
            df["y_spi3"] = g[base].shift(-h)
            df["y_drought"] = (df["y_spi3"] <= DROUGHT_THRESHOLD).astype(float)
            df.loc[df["y_spi3"].isna(), "y_drought"] = np.nan
        keep = ["station_code", "date", "target_date", "precip_mm"] + FEATURES
        if with_target:
            keep += ["y_spi3", "y_drought"]
        return df[keep].sort_values(["date", "station_code"]).reset_index(drop=True)


def modeling_table(obs: pd.DataFrame, horizon: int, reference_end: str) -> tuple[pd.DataFrame, FeatureBuilder]:
    fb = FeatureBuilder(horizon=horizon, reference_end=reference_end).fit(obs)
    tab = fb.transform(obs)
    # Filas sin objetivo o sin SPI-3 actual no son utilizables (inicio de serie, meses hiperáridos)
    tab = tab.dropna(subset=["y_spi3", "spi3"]).reset_index(drop=True)
    return tab, fb
