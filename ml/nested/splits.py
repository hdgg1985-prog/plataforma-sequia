"""Particiones cronológicas anidadas con purga por horizonte.

Reglas (idénticas para el nivel externo y el interno):

* Las ventanas de validación son bloques CONTIGUOS de fechas de emisión comunes a todas las
  estaciones, ubicados en la parte final de la serie (origen móvil, entrenamiento expansivo).
* Una fila entra al entrenamiento sólo si su ``target_date`` es estrictamente anterior al
  inicio de la ventana de validación → purga ≥ horizonte (la última emisión de entrenamiento es
  ``inicio − h``) y ninguna fecha objetivo de entrenamiento se solapa con la validación.
* La frontera es por fecha: ninguna estación aporta al entrenamiento observaciones posteriores al
  inicio de la validación de otra.
* Si no hay datos suficientes se lanza ``InsufficientDataError`` con lo que falta. Nunca se reduce
  el número de pliegues ni se recurre a particiones aleatorias.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

OUTER_SPLITS = 5
INNER_SPLITS = 3
OUTER_VAL_FRACTION = 0.5    # las 5 ventanas externas cubren la mitad final de las fechas
INNER_VAL_FRACTION = 0.4    # las 3 ventanas internas cubren el 40 % final de cada outer_train
MIN_VAL_DATES = 3           # fechas de emisión mínimas por ventana de validación
MIN_TRAIN_DATES = 24        # fechas de emisión mínimas en el entrenamiento más corto


class InsufficientDataError(ValueError):
    """La serie no alcanza para el esquema solicitado (no se reduce automáticamente)."""


@dataclass
class Split:
    fold: int
    train_idx: np.ndarray
    val_idx: np.ndarray
    val_start: pd.Timestamp
    val_end: pd.Timestamp
    train_start: pd.Timestamp
    train_end: pd.Timestamp          # última fecha de emisión en entrenamiento
    train_target_end: pd.Timestamp   # última fecha objetivo en entrenamiento (< val_start)
    info: dict = field(default_factory=dict)

    def describe(self) -> dict:
        return {"pliegue": self.fold, "entrenamiento_desde": str(self.train_start.date()), "entrenamiento_hasta": str(self.train_end.date()),
                "objetivo_entrenamiento_hasta": str(self.train_target_end.date()), "validacion_desde": str(self.val_start.date()),
                "validacion_hasta": str(self.val_end.date()), "filas_entrenamiento": int(len(self.train_idx)), "filas_validacion": int(len(self.val_idx)),
                **self.info}


def _check_meta(meta: pd.DataFrame) -> None:
    for c in ("date", "target_date"):
        if c not in meta:
            raise ValueError(f"metadata sin columna «{c}»")
    if (pd.to_datetime(meta["target_date"]) <= pd.to_datetime(meta["date"])).any():
        raise ValueError("Hay filas con fecha objetivo no posterior a la fecha de emisión")


def _make(meta: pd.DataFrame, n_splits: int, horizon: int, val_fraction: float, level: str) -> list[Split]:
    _check_meta(meta)
    if n_splits < 2:
        raise ValueError("n_splits debe ser ≥ 2")
    dates = pd.to_datetime(meta["date"]).to_numpy()
    tdates = pd.to_datetime(meta["target_date"]).to_numpy()
    uniq = np.unique(dates)
    n = len(uniq)
    start = int(np.floor(n * (1 - val_fraction)))
    blocks = np.array_split(uniq[start:], n_splits)
    need = n_splits * MIN_VAL_DATES
    if n - start < need or any(len(b) < MIN_VAL_DATES for b in blocks):
        raise InsufficientDataError(
            f"Nivel {level}: {n - start} fechas disponibles para {n_splits} ventanas de validación; se necesitan al menos {need} "
            f"({MIN_VAL_DATES} por ventana). Faltan ≈{max(0, int(np.ceil(need / val_fraction)) - n)} periodos de serie.")
    out = []
    for k, b in enumerate(blocks, 1):
        v0, v1 = b[0], b[-1]
        val = np.flatnonzero((dates >= v0) & (dates <= v1))
        train = np.flatnonzero(tdates < v0)          # purga: el objetivo debe conocerse antes de validar
        n_train_dates = len(np.unique(dates[train]))
        if n_train_dates < MIN_TRAIN_DATES:
            raise InsufficientDataError(
                f"Nivel {level}, pliegue {k}: el entrenamiento tiene {n_train_dates} fechas tras la purga de {horizon} periodo(s); "
                f"se necesitan al menos {MIN_TRAIN_DATES}. Amplíe la serie hacia el pasado.")
        if len(val) == 0:
            raise InsufficientDataError(f"Nivel {level}, pliegue {k}: ventana de validación vacía")
        out.append(Split(fold=k, train_idx=train, val_idx=val, val_start=pd.Timestamp(v0), val_end=pd.Timestamp(v1),
                         train_start=pd.Timestamp(dates[train].min()), train_end=pd.Timestamp(dates[train].max()),
                         train_target_end=pd.Timestamp(tdates[train].max()),
                         info={"fechas_validacion": int(len(b)), "fechas_entrenamiento": int(n_train_dates), "horizonte": horizon}))
    return out


def make_outer_splits(metadata: pd.DataFrame, n_splits: int = OUTER_SPLITS, horizon_weeks: int = 1,
                      val_fraction: float = OUTER_VAL_FRACTION) -> list[Split]:
    """Cinco ventanas externas futuras con origen móvil y entrenamiento expansivo.
    ``horizon_weeks`` es el horizonte en periodos del dataset (semanas o meses); la purga se aplica
    mediante ``target_date``, por lo que vale para cualquier frecuencia."""
    return _make(metadata.reset_index(drop=True), n_splits, horizon_weeks, val_fraction, "externo")


def make_inner_splits(outer_train_metadata: pd.DataFrame, n_splits: int = INNER_SPLITS, horizon_weeks: int = 1,
                      val_fraction: float = INNER_VAL_FRACTION) -> list[Split]:
    """Tres ventanas internas cronológicas dentro de ``outer_train`` (índices relativos a esa tabla)."""
    return _make(outer_train_metadata.reset_index(drop=True), n_splits, horizon_weeks, val_fraction, "interno")


def plan(metadata: pd.DataFrame, horizon: int, n_outer: int = OUTER_SPLITS, n_inner: int = INNER_SPLITS) -> dict:
    """Calcula el esquema completo 5×3 y la fecha de referencia sin fuga (inicio de la primera
    validación, externa o interna). Lanza ``InsufficientDataError`` si no es factible."""
    meta = metadata.reset_index(drop=True)
    outer = make_outer_splits(meta, n_outer, horizon)
    inner = {}
    earliest = min(s.val_start for s in outer)
    for s in outer:
        sub = meta.iloc[s.train_idx]
        ins = make_inner_splits(sub, n_inner, horizon)
        inner[s.fold] = ins
        earliest = min(earliest, min(i.val_start for i in ins))
    return {"outer": outer, "inner": inner, "reference_end": earliest}


def check_classes(y: pd.Series, outer: list[Split], inner: dict[int, list[Split]]) -> list[str]:
    """Verifica que cada ventana de validación (externa e interna) y cada entrenamiento contengan
    ambas clases. Devuelve la lista de problemas (vacía si es evaluable)."""
    probs = []
    yv = np.asarray(y)
    for s in outer:
        for name, idx in (("entrenamiento", s.train_idx), ("validación", s.val_idx)):
            u = set(np.unique(yv[idx][~pd.isna(yv[idx])]))
            if len(u) < 2:
                probs.append(f"Pliegue externo {s.fold}: la {name} ({s.val_start.date() if name == 'validación' else s.train_start.date()}…) "
                             f"sólo contiene la clase {sorted(u)}")
        ytr = yv[s.train_idx]
        for i in inner[s.fold]:
            for name, idx in (("entrenamiento interno", i.train_idx), ("validación interna", i.val_idx)):
                u = set(np.unique(ytr[idx][~pd.isna(ytr[idx])]))
                if len(u) < 2:
                    probs.append(f"Pliegue externo {s.fold}, interno {i.fold}: la {name} sólo contiene la clase {sorted(u)}")
    return probs
