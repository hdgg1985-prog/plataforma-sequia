"""Índice de Precipitación Estandarizado (SPI; McKee et al., 1993; OMM-N.º 1090, 2012).

Ajuste gamma por estación y mes calendario con la aproximación de máxima
verosimilitud de Thom (1958). Los ceros se tratan con la distribución mixta
H(x) = q + (1−q)·G(x) y, para x = 0, la probabilidad de "centro de masa"
propuesta por Stagge et al. (2015). Los parámetros se estiman SOLO con el periodo
de referencia (entrenamiento) para evitar fuga de información.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

SPI_CATEGORIES = [
    (2.0, np.inf, "Extremadamente húmedo"),
    (1.5, 2.0, "Muy húmedo"),
    (1.0, 1.5, "Moderadamente húmedo"),
    (-1.0, 1.0, "Normal"),
    (-1.5, -1.0, "Sequía moderada"),
    (-2.0, -1.5, "Sequía severa"),
    (-np.inf, -2.0, "Sequía extrema"),
]


def spi_category(value: float) -> str:
    if value is None or np.isnan(value):
        return "Sin dato"
    for lo, hi, label in SPI_CATEGORIES:
        if lo <= value < hi:
            return label
    return "Sin dato"


def _thom(x: np.ndarray) -> tuple[float, float]:
    mean = x.mean()
    a = np.log(mean) - np.mean(np.log(x))
    if a <= 0:
        a = 1e-6
    alpha = (1 + np.sqrt(1 + 4 * a / 3)) / (4 * a)
    return float(alpha), float(mean / alpha)


class SPICalculator:
    def __init__(self, scales: tuple[int, ...] = (1, 3, 6, 12), min_nonzero: int = 10):
        self.scales = scales
        self.min_nonzero = min_nonzero
        self.params_: dict = {}

    @staticmethod
    def accumulate(df: pd.DataFrame, k: int) -> pd.Series:
        return (df.groupby("station_code", group_keys=False)["precip_mm"]
                  .apply(lambda s: s.rolling(k, min_periods=k).sum()))

    def fit(self, df: pd.DataFrame) -> SPICalculator:
        df = df.sort_values(["station_code", "date"])
        for k in self.scales:
            acc = self.accumulate(df, k)
            tmp = pd.DataFrame({"st": df["station_code"], "m": df["date"].dt.month, "x": acc}).dropna()
            for (st, m), g in tmp.groupby(["st", "m"]):
                x = g["x"].to_numpy()
                nz = x[x > 0]
                n = len(x)
                if len(nz) < self.min_nonzero:
                    self.params_[(k, st, m)] = None
                    continue
                alpha, beta = _thom(nz)
                self.params_[(k, st, m)] = (alpha, beta, (n - len(nz)) / n, n - len(nz), n)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.sort_values(["station_code", "date"]).copy()
        for k in self.scales:
            acc = self.accumulate(df, k).to_numpy()
            st = df["station_code"].to_numpy()
            mo = df["date"].dt.month.to_numpy()
            out = np.full(len(df), np.nan)
            for i in range(len(df)):
                p = self.params_.get((k, st[i], mo[i]))
                if p is None or np.isnan(acc[i]):
                    continue
                alpha, beta, q, n0, n = p
                if acc[i] <= 0:
                    h = (n0 + 1) / (2 * (n + 1))
                else:
                    h = q + (1 - q) * stats.gamma.cdf(acc[i], a=alpha, scale=beta)
                out[i] = stats.norm.ppf(np.clip(h, 1e-6, 1 - 1e-6))
            df[f"spi{k}"] = np.clip(out, -3.5, 3.5)
        return df
