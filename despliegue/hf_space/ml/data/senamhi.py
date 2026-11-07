"""Importador de series diarias de estaciones de SENAMHI.

SENAMHI publica datos en https://www.senamhi.gob.pe/?p=descarga-datos-hidrometeorologicos.
Formatos admitidos (documentados por SENAMHI; aún NO verificados con una descarga real):

1. **Texto plano separado por espacios, sin encabezado** (tutorial oficial de descarga):
   columnas año, mes, día, precipitación acumulada (mm/día), temperatura máxima y mínima (°C);
   −99.9 indica faltante.
2. **Tabla con encabezado** como en los reportes de estación: una columna combinada
   «AÑO / MES / DÍA» (o columnas AÑO, MES, DIA), «PRECIPITACIÓN (mm/día)» y temperaturas
   «MAX»/«MIN»; «S/D» = sin datos y «T» = trazas (< 0,1 mm/día, se toma como 0).

El formato debe confirmarse con cada descarga; los datos de SENAMHI se publican sin
control de calidad, por lo que la plataforma aplica su validación estándar.
"""
from __future__ import annotations

import io
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

MISSING = {"S/D", "SD", "-99.9", "-99", "-999", "-999.9", "", "NAN"}
TXT_EXT = {".txt", ".dat", ".csv"}


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().upper()
    return re.sub(r"[^A-Z0-9/]+", " ", s).strip()


def _num(series: pd.Series, trace_as_zero: bool = False) -> pd.Series:
    s = series.astype(str).str.strip().str.upper().str.replace(",", ".", regex=False)
    if trace_as_zero:
        s = s.replace("T", "0")
    s = s.where(~s.isin(MISSING))
    out = pd.to_numeric(s, errors="coerce")
    return out.where(out > -99)  # códigos de faltante −99.9 / −999


def _decode(content: bytes) -> str:
    for enc in ("utf-8-sig", "latin-1"):
        try:
            return content.decode(enc)
        except UnicodeDecodeError:
            continue
    raise ValueError("No se pudo decodificar el archivo de texto")


def read_senamhi(filename: str, content: bytes) -> pd.DataFrame:
    """Lee el archivo crudo y devuelve un DataFrame diario con columnas date, p, [tmax, tmin]."""
    ext = Path(filename).suffix.lower()
    if ext in (".xlsx", ".xls"):
        return _from_table(pd.read_excel(io.BytesIO(content), engine="openpyxl", dtype=str))
    if ext not in TXT_EXT:
        raise ValueError(f"Extensión no admitida para SENAMHI ({ext}). Use TXT, CSV o Excel")
    text = _decode(content)
    first = next((ln for ln in text.splitlines() if ln.strip()), "")
    if re.match(r"^\s*\d{4}[\s,;]+\d{1,2}[\s,;]+\d{1,2}\b", first):  # sin encabezado
        df = pd.read_csv(io.StringIO(text), sep=r"[\s,;]+", engine="python", header=None, dtype=str)
        names = ["ANO", "MES", "DIA", "PRECIPITACION", "TMAX", "TMIN"][: df.shape[1]]
        df = df.iloc[:, : len(names)]
        df.columns = names
        return _from_table(df)
    sep = ";" if first.count(";") > first.count(",") else ("," if "," in first else "\t")
    return _from_table(pd.read_csv(io.StringIO(text), sep=sep, dtype=str))


def _from_table(df: pd.DataFrame) -> pd.DataFrame:
    cols = {_norm(c): c for c in df.columns}

    def find(*pats: str, exclude: tuple[str, ...] = ()) -> str | None:
        for k, c in cols.items():
            if all(p in k for p in pats) and not any(e in k for e in exclude):
                return c
        return None

    combo = find("ANO", "MES", "DIA")
    if combo is not None and find("ANO", exclude=("MES",)) is None:
        txt = df[combo].astype(str).str.strip()
        date = pd.to_datetime(txt, format="%Y/%m/%d", errors="coerce")
        for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%Y%m%d"):
            date = date.fillna(pd.to_datetime(txt, format=fmt, errors="coerce"))
    else:
        y, m, d = find("ANO", exclude=("MES",)), find("MES", exclude=("ANO",)), find("DIA", exclude=("ANO", "PRECIP", "MM"))
        if not (y and m and d):
            raise ValueError("Columnas de fecha faltantes en archivo SENAMHI: se requiere AÑO, MES, DIA o «AÑO / MES / DÍA»")
        date = pd.to_datetime(dict(year=_num(df[y]), month=_num(df[m]), day=_num(df[d])), errors="coerce")
    pcol = find("PRECIP")
    if pcol is None:
        raise ValueError("Columna de precipitación faltante en archivo SENAMHI (PRECIPITACION)")
    out = pd.DataFrame({"date": date, "p": _num(df[pcol], trace_as_zero=True)})
    tmax = find("TMAX") or find("TEMP", "MAX") or find("MAX", exclude=("PRECIP", "HUMEDAD"))
    tmin = find("TMIN") or find("TEMP", "MIN") or find("MIN", exclude=("PRECIP", "HUMEDAD"))
    if tmax:
        out["tmax"] = _num(df[tmax])
    if tmin:
        out["tmin"] = _num(df[tmin])
    out = out.dropna(subset=["date"])
    if out.empty:
        raise ValueError("No se reconocieron fechas válidas en el archivo SENAMHI")
    return out


def daily_to_monthly(df: pd.DataFrame, station_code: str, min_valid_days: int = 25) -> pd.DataFrame:
    """Agrega a mensual. Acepta la salida de :func:`read_senamhi` o una tabla con AÑO, MES, DIA, PRECIPITACION."""
    d = df if {"date", "p"} <= set(df.columns) else _from_table(df)
    d = d.drop_duplicates(subset="date", keep="first").copy()
    d["month"] = d["date"].dt.to_period("M").dt.to_timestamp()
    g = d.groupby("month")
    out = pd.DataFrame({"precip_mm": g["p"].sum(min_count=1), "n_valid": g["p"].count()})
    out.loc[out["n_valid"] < min_valid_days, "precip_mm"] = np.nan  # mes incompleto → faltante
    if "tmax" in d:
        out["tmax_c"] = g["tmax"].mean()
    if "tmin" in d:
        out["tmin_c"] = g["tmin"].mean()
    if "tmax_c" in out and "tmin_c" in out:
        out["t2m_c"] = (out["tmax_c"] + out["tmin_c"]) / 2
    out = out.drop(columns="n_valid").rename_axis("date").reset_index()
    out.insert(0, "station_code", station_code.upper())
    return out
