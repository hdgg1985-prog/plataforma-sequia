"""Esquema canónico de observaciones mensuales y validación de calidad."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

REQUIRED = ["station_code", "date", "precip_mm"]
OPTIONAL = ["t2m_c", "tmax_c", "tmin_c", "rh_pct", "wind_ms", "radiation_mj", "evap_flux_mj", "oni"]
CANONICAL = REQUIRED + OPTIONAL

DICTIONARY: dict[str, dict] = {
    "station_code": {"descripcion": "Código del punto de observación", "unidad": "—", "tipo": "texto"},
    "date": {"descripcion": "Mes de la observación (primer día del mes)", "unidad": "fecha", "tipo": "fecha"},
    "precip_mm": {"descripcion": "Precipitación total mensual", "unidad": "mm/mes", "tipo": "numérico", "rango": [0, 2000]},
    "t2m_c": {"descripcion": "Temperatura media del aire a 2 m", "unidad": "°C", "tipo": "numérico", "rango": [-25, 45]},
    "tmax_c": {"descripcion": "Temperatura máxima media a 2 m", "unidad": "°C", "tipo": "numérico", "rango": [-20, 50]},
    "tmin_c": {"descripcion": "Temperatura mínima media a 2 m", "unidad": "°C", "tipo": "numérico", "rango": [-35, 40]},
    "rh_pct": {"descripcion": "Humedad relativa a 2 m", "unidad": "%", "tipo": "numérico", "rango": [0, 100]},
    "wind_ms": {"descripcion": "Velocidad del viento a 2 m", "unidad": "m/s", "tipo": "numérico", "rango": [0, 40]},
    "radiation_mj": {"descripcion": "Irradiancia solar de onda corta en superficie", "unidad": "MJ/m²/día", "tipo": "numérico", "rango": [0, 45]},
    "evap_flux_mj": {"descripcion": "Flujo de energía de evapotranspiración", "unidad": "MJ/m²/día", "tipo": "numérico", "rango": [-5, 40]},
    "oni": {"descripcion": "Índice Oceánico El Niño (anomalía SST Niño 3.4, media trimestral centrada)", "unidad": "°C", "tipo": "numérico", "rango": [-4, 4]},
}

UNITS = {k: v["unidad"] for k, v in DICTIONARY.items()}


@dataclass
class ValidationReport:
    ok: bool
    n_rows: int
    n_cols: int
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    missing: dict[str, float] = field(default_factory=dict)
    out_of_range: dict[str, int] = field(default_factory=dict)
    duplicates: int = 0
    stations: list[str] = field(default_factory=list)
    date_start: str | None = None
    date_end: str | None = None
    gaps: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normaliza nombres comunes (español/inglés) al esquema canónico."""
    aliases = {
        "estacion": "station_code", "estación": "station_code", "codigo": "station_code", "station": "station_code",
        "fecha": "date", "precipitacion": "precip_mm", "precipitación": "precip_mm", "pp": "precip_mm",
        "prec": "precip_mm", "tmax": "tmax_c", "tmin": "tmin_c", "tmed": "t2m_c", "temp": "t2m_c",
        "hr": "rh_pct", "humedad": "rh_pct",
    }
    out = df.copy()
    out.columns = [aliases.get(str(c).strip().lower(), str(c).strip().lower()) for c in out.columns]
    return out


def coerce(df: pd.DataFrame) -> pd.DataFrame:
    """Convierte tipos y lleva fechas al primer día del mes. No inventa valores."""
    out = normalize_columns(df)
    if "date" in out:
        out["date"] = pd.to_datetime(out["date"], errors="coerce").dt.to_period("M").dt.to_timestamp()
    if "station_code" in out:
        out["station_code"] = out["station_code"].astype(str).str.strip().str.upper()
    for c in CANONICAL[2:]:
        if c in out:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    for c in OPTIONAL:
        if c not in out:
            out[c] = np.nan
    return out[[c for c in CANONICAL if c in out.columns]]


def validate(df: pd.DataFrame, known_stations: set[str] | None = None) -> ValidationReport:
    rep = ValidationReport(ok=True, n_rows=len(df), n_cols=df.shape[1])
    missing_cols = [c for c in REQUIRED if c not in df.columns]
    if missing_cols:
        rep.ok = False
        rep.errors.append(f"Faltan columnas obligatorias: {', '.join(missing_cols)}")
        return rep
    if len(df) == 0:
        rep.ok = False
        rep.errors.append("El archivo no contiene registros")
        return rep
    bad_dates = int(df["date"].isna().sum())
    if bad_dates:
        rep.ok = False
        rep.errors.append(f"{bad_dates} registros con fecha inválida")
    if known_stations is not None:
        unknown = sorted(set(df["station_code"].dropna()) - known_stations)
        if unknown:
            rep.ok = False
            rep.errors.append(f"Estaciones no registradas en el catálogo: {', '.join(unknown[:10])}")
    rep.duplicates = int(df.duplicated(subset=["station_code", "date"]).sum())
    if rep.duplicates:
        rep.warnings.append(f"{rep.duplicates} registros duplicados (estación, fecha); se conservará el primero")
    for c in CANONICAL[2:]:
        if c not in df:
            continue
        rep.missing[c] = round(float(df[c].isna().mean() * 100), 3)
        lo, hi = DICTIONARY[c]["rango"]
        n_out = int(((df[c] < lo) | (df[c] > hi)).sum())
        if n_out:
            rep.out_of_range[c] = n_out
            rep.warnings.append(f"{c}: {n_out} valores fuera del rango físico [{lo}, {hi}] {UNITS[c]}")
    if rep.missing.get("precip_mm", 0) > 30:
        rep.ok = False
        rep.errors.append("Más del 30 % de precipitación faltante: serie insuficiente para SPI")
    valid = df.dropna(subset=["date"])
    if len(valid):
        rep.date_start = str(valid["date"].min().date())
        rep.date_end = str(valid["date"].max().date())
        rep.stations = sorted(valid["station_code"].unique().tolist())
        for st, g in valid.groupby("station_code"):
            expected = pd.date_range(g["date"].min(), g["date"].max(), freq="MS")
            rep.gaps[st] = int(len(expected) - g["date"].nunique())
        if sum(rep.gaps.values()):
            rep.warnings.append(f"Meses ausentes en las series: {sum(rep.gaps.values())}")
        n_months = valid.groupby("station_code")["date"].nunique().min()
        if n_months < 120:
            rep.warnings.append("Alguna estación tiene menos de 10 años: el SPI será poco robusto (OMM recomienda ≥30)")
    return rep


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Limpieza reproducible: elimina duplicados y fechas inválidas, anula valores
    físicamente imposibles (se tratan como faltantes) y completa el calendario mensual."""
    log: dict = {}
    n0 = len(df)
    out = df.dropna(subset=["date", "station_code"]).copy()
    log["filas_fecha_invalida"] = n0 - len(out)
    n1 = len(out)
    out = out.drop_duplicates(subset=["station_code", "date"], keep="first")
    log["duplicados_eliminados"] = n1 - len(out)
    log["valores_fuera_de_rango_anulados"] = {}
    for c in CANONICAL[2:]:
        if c in out:
            lo, hi = DICTIONARY[c]["rango"]
            mask = (out[c] < lo) | (out[c] > hi)
            if mask.any():
                log["valores_fuera_de_rango_anulados"][c] = int(mask.sum())
                out.loc[mask, c] = np.nan
    frames = []
    for st, g in out.groupby("station_code"):
        idx = pd.date_range(g["date"].min(), g["date"].max(), freq="MS")
        g2 = g.set_index("date").reindex(idx)
        g2["station_code"] = st
        frames.append(g2.rename_axis("date").reset_index())
    out = pd.concat(frames, ignore_index=True)
    log["meses_agregados_por_calendario"] = int(len(out) - (len(df) - log["filas_fecha_invalida"] - log["duplicados_eliminados"]))
    return out[[c for c in CANONICAL if c in out.columns]].sort_values(["date", "station_code"]).reset_index(drop=True), log
