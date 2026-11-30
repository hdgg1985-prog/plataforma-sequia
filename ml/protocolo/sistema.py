"""Tabla de modelado del protocolo a partir de las versiones de datos de la plataforma.

Un *sistema* se define por tres versiones de datos (manuscrito, Figura II.1):
    entrada   lluvia y meteorología de los predictores (lo disponible en tiempo real)
    objetivo  lluvia con que se define el SPI-3 que el modelo aprende (si falta, la misma de entrada)
    juez      lluvia con que se califica la habilidad REAL (PISCOp); permite medir la habilidad aparente
              (contra el propio objetivo) y la real (contra el juez) del mismo pronóstico.

    Sistema NASA: entrada = objetivo = NASA POWER (#3) · juez PISCOp (#7)
    Sistema B:    entrada = objetivo = CHIRPS + NASA POWER (#6) · juez PISCOp (#7)
    Sistema D:    entrada CHIRPS + NASA POWER (#6) · objetivo = juez = PISCOp (#7)

Reutiliza ``ml.preprocessing.features`` (33 predictores) con dos diferencias que exige el protocolo:
* ONI sin fuga: el ONI de NOAA del mes t es la media centrada (t−1, t, t+1); se desplaza un mes por punto para usar la
  estación que termina en t. ``FeatureBuilderSinFuga`` lo hace también al predecir.
* El SPI del objetivo, el del juez y las climatologías se ajustan solo con el ENTRENAMIENTO de la partición elegida
  (dos pasadas: la primera ubica el inicio de la validación, la segunda reajusta hasta esa fecha).

Columnas de referencia:
    persistencia_operativa  SPI-3 del producto de entrada en t (operativa)
    persistencia_objetivo   SPI-3 del producto objetivo en t
    persistencia_juez       SPI-3 del juez en t (no operativa: PISCOp no está disponible en tiempo real)
"""
from __future__ import annotations

import pandas as pd

from ml.preprocessing.features import FEATURES, FeatureBuilder
from ml.preprocessing.spi import SPICalculator

from .particion import ConfigParticion, particion_temporal

COLUMNAS_BASE = (["station_code", "date", "target_date"] + FEATURES
                 + ["persistencia_operativa", "persistencia_objetivo", "y_spi3", "y_drought"])
COLUMNAS_JUEZ = ["persistencia_juez", "y_juez"]
SISTEMAS = {
    "D": {"nombre": "Sistema D (CHIRPS → PISCOp)", "entrada": "CHIRPS + NASA POWER", "objetivo": "PISCOp", "juez": "PISCOp"},
    "B": {"nombre": "Sistema B (CHIRPS → CHIRPS)", "entrada": "CHIRPS + NASA POWER", "objetivo": None, "juez": "PISCOp"},
    "NASA": {"nombre": "Sistema NASA (NASA POWER → NASA POWER)", "entrada": "NASA POWER", "objetivo": None, "juez": "PISCOp"},
}


def oni_sin_fuga(obs: pd.DataFrame) -> pd.DataFrame:
    obs = obs.sort_values(["station_code", "date"]).copy()
    obs["oni"] = obs.groupby("station_code")["oni"].shift(1)
    return obs


class FeatureBuilderSinFuga(FeatureBuilder):
    """FeatureBuilder que alinea el ONI a la estación que termina en el mes de emisión (fit y transform)."""

    def fit(self, obs: pd.DataFrame) -> FeatureBuilderSinFuga:
        return super().fit(oni_sin_fuga(obs))

    def transform(self, obs: pd.DataFrame, with_target: bool = True) -> pd.DataFrame:
        return super().transform(oni_sin_fuga(obs), with_target=with_target)


def _lluvia(df: pd.DataFrame, nombre: str) -> pd.DataFrame:
    t = df[["station_code", "date", "precip_mm"]].rename(columns={"precip_mm": nombre}).copy()
    t["date"] = pd.to_datetime(t["date"])
    return t


def unir_objetivo(entrada: pd.DataFrame, objetivo: pd.DataFrame | None, fin: str | None = None,
                  juez: pd.DataFrame | None = None) -> pd.DataFrame:
    """Agrega ``precip_obj_mm`` (lluvia del objetivo) y ``precip_juez_mm`` (lluvia del juez) a la entrada."""
    obs = entrada.copy()
    obs["date"] = pd.to_datetime(obs["date"])
    if objetivo is not None:
        obs = obs.merge(_lluvia(objetivo, "precip_obj_mm"), on=["station_code", "date"], how="left")
    if juez is not None:
        obs = obs.merge(_lluvia(juez, "precip_juez_mm"), on=["station_code", "date"], how="left")
    if fin:
        obs = obs[obs["date"] <= pd.Timestamp(fin)]
    return obs.sort_values(["station_code", "date"]).reset_index(drop=True)


def _spi3_de(obs: pd.DataFrame, col: str, fin_referencia: str) -> pd.DataFrame:
    """SPI-3 de otra columna de lluvia, con parámetros gamma ajustados solo antes de ``fin_referencia``."""
    o = obs.assign(precip_mm=obs[col])
    calc = SPICalculator(scales=(3,)).fit(o[o["date"] < pd.Timestamp(fin_referencia)])
    return calc.transform(o)[["station_code", "date", "spi3"]]


def _tabla(obs: pd.DataFrame, h: int, fin_referencia: str) -> tuple[pd.DataFrame, FeatureBuilderSinFuga]:
    fb = FeatureBuilderSinFuga(horizon=h, reference_end=fin_referencia).fit(obs)
    t = fb.transform(obs).sort_values(["station_code", "date"]).reset_index(drop=True)
    g = t.groupby("station_code")
    t["persistencia_objetivo"] = g["y_spi3"].shift(h)   # SPI-3 del objetivo en t
    t["persistencia_operativa"] = t["spi3"]              # SPI-3 del producto de entrada en t
    cols = list(COLUMNAS_BASE)
    if "precip_juez_mm" in obs and obs["precip_juez_mm"].notna().any():
        j = _spi3_de(obs, "precip_juez_mm", fin_referencia).rename(columns={"spi3": "persistencia_juez"})
        t = t.merge(j, on=["station_code", "date"], how="left").sort_values(["station_code", "date"]).reset_index(drop=True)
        t["y_juez"] = t.groupby("station_code")["persistencia_juez"].shift(-h)
        cols += COLUMNAS_JUEZ
    t = t.dropna(subset=["y_spi3", "spi3"]).sort_values(["date", "station_code"]).reset_index(drop=True)
    return t[cols], fb


def preparar_tabla(obs: pd.DataFrame, cfg: ConfigParticion) -> tuple[pd.DataFrame, FeatureBuilderSinFuga, dict]:
    """Dos pasadas: ubica el inicio de la validación y reajusta SPI y climatologías solo con el entrenamiento."""
    referencia_1 = cfg.inicio_prueba if cfg.modo == "anclado" else str(obs["date"].max().date())
    t1, _ = _tabla(obs, cfg.horizonte, referencia_1)
    inicio_val = particion_temporal(t1, cfg).resumen["validacion"]["inicio"]
    t2, fb = _tabla(obs, cfg.horizonte, inicio_val)
    meta = {"fin_ajuste_spi": inicio_val, "oni": "estación que termina en t (sin fuga)", "filas": int(len(t2)),
            "puntos": sorted(t2["station_code"].unique().tolist()), "predictores": FEATURES,
            "con_juez": "y_juez" in t2, "filas_con_juez": int(t2["y_juez"].notna().sum()) if "y_juez" in t2 else None}
    return t2, fb, meta


def cargar_desde_bd(version_entrada: int, version_objetivo: int | None, fin: str | None = None,
                    version_juez: int | None = None) -> pd.DataFrame:
    """Lee las observaciones de las versiones de datos (PostgreSQL de la plataforma)."""
    from backend.core.database import session_scope
    from backend.services.datasets import load_observations
    with session_scope() as db:
        ent = load_observations(db, version_entrada)
        obj = load_observations(db, version_objetivo) if version_objetivo else None
        jue = load_observations(db, version_juez) if version_juez else None
    return unir_objetivo(ent, obj, fin, jue)
