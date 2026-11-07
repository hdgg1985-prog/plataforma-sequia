"""Generador de datos semilla SINTÉTICOS y reproducibles.

Los datos producidos aquí NO representan observaciones reales. Sólo sirven para
probar la plataforma de extremo a extremo antes de incorporar el dataset público.
Reproducen de forma simplificada rasgos conocidos de la región: estación lluviosa
dic–abr en la sierra, costa hiperárida, persistencia de anomalías y efecto ENSO.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ml.data.stations import STATIONS


def _synthetic_oni(dates: pd.DatetimeIndex, rng: np.random.Generator) -> np.ndarray:
    n = len(dates)
    x = np.zeros(n)
    for i in range(1, n):  # AR(1) con componente cuasi-periódico ~4 años
        x[i] = 0.93 * x[i - 1] + rng.normal(0, 0.22)
    t = np.arange(n)
    x += 0.6 * np.sin(2 * np.pi * t / 48 + 1.0)
    return np.round(np.clip(x, -2.6, 3.0), 2)


def generate(start: str = "1981-01-01", end: str = "2024-12-01", seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, end, freq="MS")
    oni = _synthetic_oni(dates, rng)
    months = dates.month.values
    rows = []
    for st in STATIONS:
        sierra = st["region_type"] == "sierra"
        annual = 650 + 0.12 * st["elevation_m"] if sierra else 15 + 0.05 * st["elevation_m"]
        amp = 0.95 if sierra else 1.4
        season = 1 + amp * np.cos(2 * np.pi * (months - 2.5) / 12)
        season = np.clip(season, 0.03, None)
        mu = annual / 12 * season / season.mean()
        wet = np.zeros(len(dates))  # anomalía latente persistente de humedad
        for i in range(1, len(dates)):
            wet[i] = 0.7 * wet[i - 1] + rng.normal(0, 0.35)
        enso_eff = (0.9 * np.clip(oni, 0, None) if not sierra else -0.18 * oni)
        scale = np.exp(0.55 * wet + enso_eff)
        shape = 2.2 if sierra else 0.7
        precip = rng.gamma(shape, mu * scale / shape)
        if not sierra:
            precip[rng.random(len(dates)) < 0.25] = 0.0
        t_base = 26.5 - 0.0058 * st["elevation_m"]
        t2m = t_base + 1.6 * np.cos(2 * np.pi * (months - 2.5) / 12) + 0.35 * oni - 0.25 * wet + rng.normal(0, 0.35, len(dates))
        dtr = (8 if not sierra else 12) - 0.004 * precip.clip(0, 300)
        tmax, tmin = t2m + dtr / 2, t2m - dtr / 2
        rh = np.clip((80 if not sierra else 62) + 0.05 * precip.clip(0, 300) + 3 * wet + rng.normal(0, 2.5, len(dates)), 15, 99)
        ws = np.clip((4.2 if not sierra else 2.6) + rng.normal(0, 0.4, len(dates)), 0.2, None)
        rad = np.clip(20 - 0.02 * precip.clip(0, 300) + 2 * np.cos(2 * np.pi * (months - 1) / 12) + rng.normal(0, 0.8, len(dates)), 5, 32)
        evp = np.clip(0.6 * rad * (rh / 100) + rng.normal(0, 0.5, len(dates)), 0, None)
        rows.append(pd.DataFrame({
            "station_code": st["code"], "date": dates, "precip_mm": np.round(precip, 1),
            "t2m_c": np.round(t2m, 2), "tmax_c": np.round(tmax, 2), "tmin_c": np.round(tmin, 2),
            "rh_pct": np.round(rh, 1), "wind_ms": np.round(ws, 2), "radiation_mj": np.round(rad, 2),
            "evap_flux_mj": np.round(evp, 2), "oni": oni,
        }))
    df = pd.concat(rows, ignore_index=True)
    # Faltantes deliberados (≈0,5 %) para ejercitar el control de calidad
    for c in ["t2m_c", "rh_pct", "wind_ms", "radiation_mj"]:
        df.loc[rng.random(len(df)) < 0.005, c] = np.nan
    df.loc[rng.random(len(df)) < 0.003, "precip_mm"] = np.nan
    return df.sort_values(["date", "station_code"]).reset_index(drop=True)
