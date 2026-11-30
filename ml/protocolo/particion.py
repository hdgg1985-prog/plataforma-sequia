"""Partición cronológica 70/15/15 sin fuga temporal.

La unidad de partición es la FECHA DE EMISIÓN (mes t), no la fila: todas las filas (puntos) de un mismo mes caen en
el mismo subconjunto, porque los puntos de un mes comparten el mismo estado de ENOS y errores muy correlacionados.

Purga (brecha) entre subconjuntos consecutivos A → B (A anterior):
    se conservan en A solo las filas cuyo objetivo cumple  fecha_objetivo < inicio_B − embargo,
es decir, se eliminan los últimos (h + embargo) meses de emisión de A.
    * embargo = 0 reproduce la regla del manuscrito (objetivo de entrenamiento anterior al inicio de la prueba).
    * embargo = 2 elimina además el solapamiento del SPI-3: los SPI-3 de meses consecutivos comparten dos meses
      de lluvia, de modo que el último objetivo de A y el primero de B no comparten ningún mes de precipitación.

Modos:
    "proporcional": 70/15/15 de las fechas de emisión utilizables, en orden cronológico.
    "anclado": la prueba empieza en ``inicio_prueba`` (2015-01 en el manuscrito) y lo anterior se reparte
               entrenamiento:validación = 70:15 (la validación es el último 15/85 ≈ 17,6 % de esas fechas).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd


@dataclass
class ConfigParticion:
    modo: str = "anclado"                    # "anclado" | "proporcional"
    frac_entrenamiento: float = 0.70
    frac_validacion: float = 0.15
    frac_prueba: float = 0.15
    inicio_prueba: str | None = "2015-01-01"  # solo en modo anclado
    horizonte: int = 1                         # h en meses
    embargo: int = 2                           # meses de purga además de h
    col_fecha: str = "date"
    col_fecha_objetivo: str = "target_date"

    def validar(self) -> None:
        s = self.frac_entrenamiento + self.frac_validacion + self.frac_prueba
        if not np.isclose(s, 1.0, atol=1e-6):
            raise ValueError(f"Las fracciones deben sumar 1 (suman {s:.3f})")
        if min(self.frac_entrenamiento, self.frac_validacion, self.frac_prueba) <= 0:
            raise ValueError("Las tres fracciones deben ser positivas")
        if self.modo not in ("anclado", "proporcional"):
            raise ValueError("modo debe ser 'anclado' o 'proporcional'")
        if self.modo == "anclado" and not self.inicio_prueba:
            raise ValueError("El modo anclado necesita inicio_prueba")
        if self.horizonte < 1 or self.embargo < 0:
            raise ValueError("horizonte ≥ 1 y embargo ≥ 0")


@dataclass
class Particion:
    entrenamiento: np.ndarray          # índices posicionales de filas
    validacion: np.ndarray
    prueba: np.ndarray
    resumen: dict = field(default_factory=dict)


def asegurar_fecha_objetivo(df: pd.DataFrame, cfg: ConfigParticion) -> pd.DataFrame:
    """Si falta la columna de fecha objetivo, la calcula como fecha + h meses."""
    df = df.copy()
    df[cfg.col_fecha] = pd.to_datetime(df[cfg.col_fecha])
    if cfg.col_fecha_objetivo not in df.columns:
        df[cfg.col_fecha_objetivo] = df[cfg.col_fecha] + pd.DateOffset(months=cfg.horizonte)
    df[cfg.col_fecha_objetivo] = pd.to_datetime(df[cfg.col_fecha_objetivo])
    return df


def _meses_antes(fecha: pd.Timestamp, n: int) -> pd.Timestamp:
    return fecha - pd.DateOffset(months=n)


def particion_temporal(df: pd.DataFrame, cfg: ConfigParticion) -> Particion:
    cfg.validar()
    df = asegurar_fecha_objetivo(df, cfg)
    f = df[cfg.col_fecha].to_numpy()
    fo = df[cfg.col_fecha_objetivo].to_numpy()
    fechas = np.sort(df[cfg.col_fecha].unique())
    n = len(fechas)
    if n < 36:
        raise ValueError(f"Muy pocas fechas de emisión ({n}) para una partición temporal")

    if cfg.modo == "proporcional":
        i_val = int(round(n * cfg.frac_entrenamiento))
        i_pru = int(round(n * (cfg.frac_entrenamiento + cfg.frac_validacion)))
        ini_val, ini_pru = pd.Timestamp(fechas[i_val]), pd.Timestamp(fechas[i_pru])
    else:
        ini_pru = pd.Timestamp(cfg.inicio_prueba)
        previas = fechas[fechas < np.datetime64(ini_pru)]
        if len(previas) < 36 or (fechas >= np.datetime64(ini_pru)).sum() < 12:
            raise ValueError("El inicio de prueba deja muy pocas fechas antes o después del corte")
        r = cfg.frac_entrenamiento / (cfg.frac_entrenamiento + cfg.frac_validacion)
        ini_val = pd.Timestamp(previas[int(round(len(previas) * r))])

    # purga: objetivo de A anterior a inicio_B − embargo
    lim_tr = np.datetime64(_meses_antes(ini_val, cfg.embargo))
    lim_va = np.datetime64(_meses_antes(ini_pru, cfg.embargo))
    tr = np.where((f < np.datetime64(ini_val)) & (fo < lim_tr))[0]
    va = np.where((f >= np.datetime64(ini_val)) & (f < np.datetime64(ini_pru)) & (fo < lim_va))[0]
    pr = np.where(f >= np.datetime64(ini_pru))[0]
    purgadas = int(((f < np.datetime64(ini_pru)).sum()) - len(tr) - len(va))

    def res(idx):
        if len(idx) == 0:
            return {"n_filas": 0}
        d = df.iloc[idx]
        return {"inicio": str(d[cfg.col_fecha].min().date()), "fin": str(d[cfg.col_fecha].max().date()),
                "objetivo_inicio": str(d[cfg.col_fecha_objetivo].min().date()),
                "objetivo_fin": str(d[cfg.col_fecha_objetivo].max().date()),
                "n_fechas": int(d[cfg.col_fecha].nunique()), "n_filas": int(len(idx)),
                "frac_filas": round(len(idx) / len(df), 4),
                "frac_fechas": round(d[cfg.col_fecha].nunique() / n, 4)}

    resumen = {"config": asdict(cfg), "n_fechas_total": int(n), "n_filas_total": int(len(df)),
               "entrenamiento": res(tr), "validacion": res(va), "prueba": res(pr),
               "filas_purgadas": purgadas, "brecha_meses": cfg.horizonte + cfg.embargo}
    verificar_sin_fuga(df, tr, va, pr, cfg)
    return Particion(tr, va, pr, resumen)


def verificar_sin_fuga(df, tr, va, pr, cfg: ConfigParticion) -> None:
    """Afirma que ningún objetivo de un subconjunto anterior alcanza el periodo del siguiente."""
    fo = df[cfg.col_fecha_objetivo]
    f = df[cfg.col_fecha]
    if len(tr) and len(va):
        assert fo.iloc[tr].max() < f.iloc[va].min(), "Fuga: objetivo de entrenamiento dentro de validación"
        assert f.iloc[tr].max() < f.iloc[va].min()
    if len(va) and len(pr):
        assert fo.iloc[va].max() < f.iloc[pr].min(), "Fuga: objetivo de validación dentro de prueba"
    if len(tr) and len(pr):
        assert fo.iloc[tr].max() < f.iloc[pr].min(), "Fuga: objetivo de entrenamiento dentro de prueba"
