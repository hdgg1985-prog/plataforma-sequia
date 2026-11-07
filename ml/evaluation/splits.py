"""Particiones temporales (validación de origen móvil, *rolling origin*)."""
from __future__ import annotations

import numpy as np
import pandas as pd


class RollingOriginSplit:
    """Ventana de entrenamiento creciente; bloques de validación contiguos en el tiempo.

    Se deja una brecha (``gap``) de h meses entre el último mes de entrenamiento y el
    primero de validación: el objetivo en t+h de las últimas filas de entrenamiento
    se solaparía con el periodo de validación (fuga temporal)."""

    def __init__(self, dates, n_splits: int = 5, gap: int = 1, min_train_frac: float = 0.4):
        self.dates = pd.to_datetime(pd.Series(dates)).reset_index(drop=True)
        self.n_splits = n_splits
        self.gap = gap
        self.min_train_frac = min_train_frac

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        return self.n_splits

    def split(self, X=None, y=None, groups=None):
        months = np.sort(self.dates.unique())
        n = len(months)
        start = int(n * self.min_train_frac)
        edges = np.linspace(start, n, self.n_splits + 1).astype(int)
        d = self.dates.to_numpy()
        for i in range(self.n_splits):
            val_months = months[edges[i]:edges[i + 1]]
            train_end = edges[i] - self.gap
            if train_end <= 0 or len(val_months) == 0:
                continue
            tr = np.where(d < months[train_end])[0]
            va = np.where((d >= val_months[0]) & (d <= val_months[-1]))[0]
            yield tr, va


def temporal_holdout(df: pd.DataFrame, test_start: str, horizon: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Entrenamiento: fecha objetivo < test_start; prueba: fecha de referencia ≥ test_start.
    Así ningún objetivo de entrenamiento cae dentro del periodo de prueba."""
    ts = pd.Timestamp(test_start)
    train = df[df["target_date"] < ts].reset_index(drop=True)
    test = df[df["date"] >= ts].reset_index(drop=True)
    return train, test
