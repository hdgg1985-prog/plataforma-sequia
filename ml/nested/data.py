"""Tablas de modelado para el entrenamiento anidado.

Fuentes:

* ``spi``: datasets mensuales de la plataforma (precipitación, temperatura, ONI…). Objetivos:
  ``riesgo_sequia`` (clasificación binaria: SPI-3(t+h) ≤ −1) y ``spi3`` (regresión, adimensional;
  NO es caudal).
* ``caudal``: series hidrométricas semanales o mensuales cargadas por el usuario (m³/s). Objetivos:
  ``caudal_m3s`` (regresión en m³/s) y ``riesgo_caudal_bajo`` (clasificación binaria: caudal(t+h) ≤
  percentil 20 de la estación y mes calendario del periodo de referencia).

El SPI, las climatologías y los umbrales se ajustan SÓLO con datos anteriores a ``reference_end``
(inicio de la primera ventana de validación externa o interna), de modo que ninguna transformación
usa información de periodos de validación.
"""
from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ml.preprocessing.features import FEATURE_LABELS, FEATURES, FeatureBuilder

HYDRO_REQUIRED = ["station_code", "date", "caudal_m3s"]
HYDRO_OPTIONAL = ["precip_mm", "t2m_c"]
LOW_FLOW_QUANTILE = 0.20
TARGETS = {
    "spi": {"clasificacion": ("riesgo_sequia", "Riesgo de sequía (SPI-3 ≤ −1)", "clase 1 = sequía"),
            "regresion": ("spi3", "SPI-3 (adimensional; no es caudal)", "adimensional")},
    "caudal": {"clasificacion": ("riesgo_caudal_bajo", "Caudal bajo (≤ P20 de referencia por estación y mes)", "clase 1 = caudal bajo"),
               "regresion": ("caudal_m3s", "Caudal observado", "m³/s")},
}


@dataclass
class NestedTable:
    X: pd.DataFrame
    y: pd.Series
    meta: pd.DataFrame            # station_code, date, target_date, season
    persistence: pd.Series        # regresión: valor en t (unidades del objetivo); clasificación: puntaje de riesgo en t
    persistence_label: pd.Series | None
    task: str
    target: str
    target_label: str
    unit: str
    freq: str                     # "W" (semanal) o "MS" (mensual)
    horizon: int
    persist_feature: str          # columna de X con el valor del índice/caudal en t (para el híbrido)
    reference_end: pd.Timestamp
    is_synthetic: bool = False
    feature_labels: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)

    @property
    def period_name(self) -> str:
        return "semana(s)" if self.freq == "W" else "mes(es)"


def _offset(freq: str, h: int):
    return pd.DateOffset(weeks=h) if freq == "W" else pd.DateOffset(months=h)


# --------------------------------------------------------------------------- series de caudal
def infer_frequency(df: pd.DataFrame) -> str:
    d = df.sort_values(["station_code", "date"]).groupby("station_code")["date"].diff().dt.days.dropna()
    if d.empty:
        raise ValueError("No se puede inferir la frecuencia: cada estación necesita al menos dos fechas")
    med = float(d.median())
    if 6 <= med <= 8:
        return "W"
    if 27 <= med <= 32:
        return "MS"
    raise ValueError(f"Frecuencia no admitida (paso mediano de {med:.0f} días): use series semanales o mensuales")


def read_hydro(filename: str, content: bytes) -> tuple[pd.DataFrame, dict]:
    """Lee y valida una serie de caudal (CSV o Excel). No imputa: completa el calendario con faltantes."""
    name = filename.lower()
    if name.endswith((".xlsx", ".xls")):
        df = pd.read_excel(io.BytesIO(content))
    elif name.endswith(".csv"):
        df = pd.read_csv(io.BytesIO(content), sep=None, engine="python")
    else:
        raise ValueError("Formato no admitido: use CSV o Excel")
    aliases = {"estacion": "station_code", "estación": "station_code", "codigo": "station_code", "station": "station_code",
               "fecha": "date", "caudal": "caudal_m3s", "q": "caudal_m3s", "q_m3s": "caudal_m3s", "caudal_m3_s": "caudal_m3s",
               "precipitacion": "precip_mm", "precipitación": "precip_mm", "temperatura": "t2m_c"}
    df.columns = [aliases.get(str(c).strip().lower(), str(c).strip().lower()) for c in df.columns]
    miss = [c for c in HYDRO_REQUIRED if c not in df.columns]
    if miss:
        raise ValueError(f"Faltan columnas obligatorias: {', '.join(miss)} (se esperan station_code, date, caudal_m3s en m³/s)")
    df = df[[c for c in HYDRO_REQUIRED + HYDRO_OPTIONAL if c in df.columns]].copy()
    df["station_code"] = df["station_code"].astype(str).str.strip().str.upper()
    df["date"] = pd.to_datetime(df["date"], errors="coerce", dayfirst=False)
    n_bad = int(df["date"].isna().sum())
    df = df.dropna(subset=["date"])
    for c in df.columns[2:]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    neg = int((df["caudal_m3s"] < 0).sum())
    df.loc[df["caudal_m3s"] < 0, "caudal_m3s"] = np.nan
    freq = infer_frequency(df)
    df["date"] = df["date"].dt.to_period("W" if freq == "W" else "M").dt.start_time
    dup = int(df.duplicated(["station_code", "date"]).sum())
    df = df.drop_duplicates(["station_code", "date"], keep="first")
    frames = []
    for st, g in df.groupby("station_code"):
        idx = pd.date_range(g["date"].min(), g["date"].max(), freq="W-MON" if freq == "W" else "MS")
        g2 = g.set_index("date").reindex(idx)
        g2["station_code"] = st
        frames.append(g2.rename_axis("date").reset_index())
    out = pd.concat(frames, ignore_index=True).sort_values(["date", "station_code"]).reset_index(drop=True)
    q = {"frecuencia": "semanal" if freq == "W" else "mensual", "filas": int(len(out)), "estaciones": sorted(out["station_code"].unique()),
         "fechas_invalidas_descartadas": n_bad, "caudales_negativos_anulados": neg, "duplicados_eliminados": dup,
         "faltantes_caudal_pct": round(float(out["caudal_m3s"].isna().mean() * 100), 2),
         "desde": str(out["date"].min().date()), "hasta": str(out["date"].max().date())}
    if out.groupby("station_code")["caudal_m3s"].count().min() < 60:
        raise ValueError("Alguna estación tiene menos de 60 caudales válidos: serie insuficiente para validación anidada")
    return out, {**q, "_freq": freq}


def synthetic_hydro(seed: int = 42, years: int = 12, stations: tuple[str, ...] = ("QMOC", "QCHI", "QVIR", "QJEQ")) -> pd.DataFrame:
    """Serie SEMANAL SINTÉTICA de caudal (m³/s) sólo para comprobar el flujo. No representa La Libertad."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2013-01-07", periods=52 * years, freq="W-MON")
    woy = dates.isocalendar().week.to_numpy().astype(float)
    enso = np.convolve(rng.normal(0, 1, len(dates) + 26), np.ones(26) / 26, mode="valid")[: len(dates)]
    rows = []
    for k, st in enumerate(stations):
        base = 8 + 6 * k
        season = 1 + 0.9 * np.sin(2 * np.pi * (woy - 2) / 52)
        e = np.zeros(len(dates))
        for i in range(1, len(dates)):
            e[i] = 0.85 * e[i - 1] + rng.normal(0, 0.18)
        q = base * season * np.exp(e - 0.35 * enso)
        p = np.clip(40 * season + rng.normal(0, 10, len(dates)), 0, None)
        rows.append(pd.DataFrame({"station_code": st, "date": dates, "caudal_m3s": np.round(q, 3), "precip_mm": np.round(p, 1)}))
    return pd.concat(rows, ignore_index=True).sort_values(["date", "station_code"]).reset_index(drop=True)


def frame_sha256(df: pd.DataFrame) -> str:
    return hashlib.sha256(df.to_csv(index=False).encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- metadatos crudos (para planificar sin fuga)
def raw_meta(obs: pd.DataFrame, freq: str, horizon: int, value_col: str) -> pd.DataFrame:
    """Fechas de emisión con objetivo existente (antes de construir variables)."""
    o = obs.dropna(subset=[value_col])[["station_code", "date"]].copy()
    o["target_date"] = o["date"] + _offset(freq, horizon)
    last = obs.groupby("station_code")["date"].max()
    o = o[o["target_date"] <= o["station_code"].map(last)]
    return o.reset_index(drop=True)


# --------------------------------------------------------------------------- fuente SPI (mensual)
def spi_table(obs: pd.DataFrame, task: str, horizon: int, reference_end: pd.Timestamp, is_synthetic: bool = False) -> NestedTable:
    fb = FeatureBuilder(horizon=horizon, reference_end=str(reference_end.date())).fit(obs)
    tab = fb.transform(obs).dropna(subset=["y_spi3", "spi3"]).reset_index(drop=True)
    target, label, unit = TARGETS["spi"][task]
    y = tab["y_drought"].astype(int) if task == "clasificacion" else tab["y_spi3"].astype(float)
    meta = tab[["station_code", "date", "target_date"]].copy()
    meta["season"] = meta["target_date"].dt.month
    persist = (-tab["spi3"]) if task == "clasificacion" else tab["spi3"].astype(float)
    plabel = (tab["spi3"] <= -1).astype(int) if task == "clasificacion" else None
    notes = [f"SPI ajustado con datos anteriores a {reference_end.date()} (inicio de la primera ventana de validación)."]
    if task == "regresion":
        notes.append("Regresión del SPI-3 (adimensional). Este dataset no contiene caudales: no se presenta como pronóstico de caudal.")
    return NestedTable(X=tab[FEATURES].astype(float), y=y, meta=meta, persistence=persist.astype(float), persistence_label=plabel,
                       task=task, target=target, target_label=label, unit=unit, freq="MS", horizon=horizon, persist_feature="spi3",
                       reference_end=reference_end, is_synthetic=is_synthetic, feature_labels=FEATURE_LABELS, notes=notes)


# --------------------------------------------------------------------------- fuente caudal (semanal o mensual)
HYDRO_LABELS = {"q_t": "Caudal en t (m³/s)", "q_log": "Caudal en t (log1p m³/s)", "q_lag1": "Caudal t−1 (m³/s)", "q_lag2": "Caudal t−2 (m³/s)",
                "q_lag3": "Caudal t−3 (m³/s)", "q_lag4": "Caudal t−4 (m³/s)", "q_mean_s": "Caudal medio corto (m³/s)",
                "q_mean_l": "Caudal medio largo (m³/s)", "q_ratio": "Caudal en t / mediana de referencia de la estación",
                "q_delta": "Cambio del caudal respecto a t−1 (m³/s)", "season_sin": "Época de emisión (seno)", "season_cos": "Época de emisión (coseno)",
                "tseason_sin": "Época objetivo (seno)", "tseason_cos": "Época objetivo (coseno)", "p_t": "Precipitación en t (mm)",
                "p_sum_s": "Precipitación acumulada corta (mm)", "t_t": "Temperatura en t (°C)"}


def hydro_table(obs: pd.DataFrame, freq: str, task: str, horizon: int, reference_end: pd.Timestamp, is_synthetic: bool = False) -> NestedTable:
    df = obs.sort_values(["station_code", "date"]).reset_index(drop=True).copy()
    g = df.groupby("station_code", group_keys=False)
    s_win, l_win = (4, 13) if freq == "W" else (3, 6)
    df["q_t"] = df["caudal_m3s"]
    df["q_log"] = np.log1p(df["q_t"])
    for k in (1, 2, 3, 4):
        df[f"q_lag{k}"] = g["q_t"].shift(k)
    df["q_mean_s"] = g["q_t"].transform(lambda s: s.rolling(s_win, min_periods=s_win).mean())
    df["q_mean_l"] = g["q_t"].transform(lambda s: s.rolling(l_win, min_periods=l_win).mean())
    df["q_delta"] = df["q_t"] - df["q_lag1"]
    ref = df[df["date"] < reference_end]
    med = ref.groupby("station_code")["q_t"].median()
    df["q_ratio"] = df["q_t"] / df["station_code"].map(med)
    per = 52 if freq == "W" else 12
    season = df["date"].dt.isocalendar().week.astype(float) if freq == "W" else df["date"].dt.month.astype(float)
    df["season_sin"], df["season_cos"] = np.sin(2 * np.pi * season / per), np.cos(2 * np.pi * season / per)
    df["target_date"] = df["date"] + _offset(freq, horizon)
    tseason = df["target_date"].dt.isocalendar().week.astype(float) if freq == "W" else df["target_date"].dt.month.astype(float)
    df["tseason_sin"], df["tseason_cos"] = np.sin(2 * np.pi * tseason / per), np.cos(2 * np.pi * tseason / per)
    feats = ["q_t", "q_log", "q_lag1", "q_lag2", "q_lag3", "q_lag4", "q_mean_s", "q_mean_l", "q_ratio", "q_delta",
             "season_sin", "season_cos", "tseason_sin", "tseason_cos"]
    if "precip_mm" in df and df["precip_mm"].notna().any():
        df["p_t"] = df["precip_mm"]
        df["p_sum_s"] = g["precip_mm"].transform(lambda s: s.rolling(s_win, min_periods=s_win).sum())
        feats += ["p_t", "p_sum_s"]
    if "t2m_c" in df and df["t2m_c"].notna().any():
        df["t_t"] = df["t2m_c"]
        feats.append("t_t")
    # objetivo: valor observado en t+h (sólo si esa fecha existe en el calendario de la estación)
    fut = df[["station_code", "date", "q_t"]].rename(columns={"date": "target_date", "q_t": "y_q"})
    df = df.merge(fut, on=["station_code", "target_date"], how="left")
    # Regla documentada: sin caudal observado en la fecha de emisión la fila se excluye (no se usa el futuro)
    n0 = len(df)
    df = df.dropna(subset=["q_t", "y_q"]).reset_index(drop=True)
    target, label, unit = TARGETS["caudal"][task]
    notes = [f"Se excluyeron {n0 - len(df)} filas sin caudal observado en la emisión o en t+h (no se imputa con el objetivo).",
             f"Mediana y umbrales de referencia calculados con datos anteriores a {reference_end.date()}."]
    df["tmonth"] = df["target_date"].dt.month
    if task == "clasificacion":
        thr = ref.assign(tmonth=ref["date"].dt.month).groupby(["station_code", "tmonth"])["q_t"].quantile(LOW_FLOW_QUANTILE)
        df["thr"] = [thr.get((s, m), np.nan) for s, m in zip(df["station_code"], df["tmonth"])]
        n1 = len(df)
        df = df.dropna(subset=["thr"]).reset_index(drop=True)
        if n1 - len(df):
            notes.append(f"{n1 - len(df)} filas sin umbral de referencia para su estación y mes se excluyeron.")
        y = (df["y_q"] <= df["thr"]).astype(int)
        cur_thr = [thr.get((s, m), np.nan) for s, m in zip(df["station_code"], df["date"].dt.month)]
        ratio = df["q_t"] / pd.Series(cur_thr, index=df.index)
        persist = -ratio.fillna(df["q_ratio"])
        plabel = (ratio <= 1).astype(int)
        notes.append("Clase «caudal bajo»: caudal(t+h) ≤ percentil 20 de la estación y mes calendario en el periodo de referencia.")
    else:
        y = df["y_q"].astype(float)
        persist = df["q_t"].astype(float)
        plabel = None
    meta = df[["station_code", "date", "target_date"]].copy()
    meta["season"] = df["tmonth"]
    return NestedTable(X=df[feats].astype(float), y=y.reset_index(drop=True), meta=meta, persistence=persist.reset_index(drop=True).astype(float),
                       persistence_label=None if plabel is None else plabel.reset_index(drop=True), task=task, target=target, target_label=label,
                       unit=unit, freq=freq, horizon=horizon, persist_feature="q_t", reference_end=reference_end, is_synthetic=is_synthetic,
                       feature_labels=HYDRO_LABELS, notes=notes)


def build(source: str, obs: pd.DataFrame, task: str, horizon: int, freq: str | None = None, is_synthetic: bool = False):
    """Planifica el esquema 5×3 sobre la grilla cruda, fija la referencia sin fuga y construye la tabla.
    Devuelve (tabla, plan_final)."""
    from ml.nested.splits import InsufficientDataError, plan
    if source == "spi":
        f, value = "MS", "precip_mm"
    else:
        f, value = freq or infer_frequency(obs), "caudal_m3s"
    pre = plan(raw_meta(obs, f, horizon, value), horizon)
    ref = pre["reference_end"]
    tab = spi_table(obs, task, horizon, ref, is_synthetic) if source == "spi" else hydro_table(obs, f, task, horizon, ref, is_synthetic)
    final = plan(tab.meta, horizon)
    if final["reference_end"] < ref:
        raise InsufficientDataError("La referencia sin fuga no precede a todas las ventanas de validación; amplíe la serie")
    return tab, final
