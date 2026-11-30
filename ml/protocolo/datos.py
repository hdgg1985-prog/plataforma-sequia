"""Carga y validación de tablas de modelado (CSV o Excel).

Formato esperado (una fila por punto y mes de emisión t):
    fecha de emisión t · [fecha objetivo t + h] · [grupo / punto] · predictores numéricos · objetivo en t + h
    · [columnas de referencia, p. ej. persistencia]
Las fechas se normalizan al primer día del mes. Se rechazan duplicados (grupo, fecha).
"""
from __future__ import annotations

import io

import numpy as np
import pandas as pd


def leer(archivo, nombre: str | None = None, hoja=0) -> pd.DataFrame:
    nombre = (nombre or getattr(archivo, "name", "") or "").lower()
    if nombre.endswith((".xlsx", ".xlsm", ".xls")):
        return pd.read_excel(archivo, sheet_name=hoja)
    if isinstance(archivo, (bytes, bytearray)):
        archivo = io.BytesIO(archivo)
    df = pd.read_csv(archivo, sep=None, engine="python")
    return df


def columnas_fecha(df: pd.DataFrame) -> list[str]:
    out = []
    for c in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[c]):
            out.append(c)
            continue
        if pd.api.types.is_object_dtype(df[c]) or pd.api.types.is_string_dtype(df[c]):
            muestra = pd.to_datetime(df[c].dropna().astype(str).head(50), errors="coerce", format="mixed")
            if len(muestra) and muestra.notna().mean() > 0.9:
                out.append(c)
    return out


def numericas(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]


def validar(df: pd.DataFrame, col_fecha: str, col_objetivo: str, predictores: list[str],
            col_grupo: str | None = None) -> dict:
    """Devuelve errores (bloquean la ejecución) y avisos."""
    errores, avisos = [], []
    for c in [col_fecha, col_objetivo] + list(predictores):
        if c not in df:
            errores.append(f"Falta la columna «{c}»")
    if errores:
        return {"errores": errores, "avisos": avisos}
    f = pd.to_datetime(df[col_fecha], errors="coerce")
    if f.isna().any():
        errores.append(f"{int(f.isna().sum())} fechas no se pudieron interpretar")
    if (f.dt.day != 1).any():
        avisos.append("Hay fechas que no son el día 1: se normalizarán al inicio del mes")
    claves = [col_fecha] + ([col_grupo] if col_grupo else [])
    dup = df.assign(**{col_fecha: f.dt.to_period("M")}).duplicated(claves).sum()
    if dup:
        errores.append(f"{int(dup)} filas duplicadas por {' + '.join(claves)}")
    no_num = [c for c in predictores if not pd.api.types.is_numeric_dtype(df[c])]
    if no_num:
        errores.append(f"Predictores no numéricos: {no_num}")
    if col_objetivo in predictores:
        errores.append("El objetivo no puede ser predictor")
    y = pd.to_numeric(df[col_objetivo], errors="coerce")
    if y.isna().mean() > 0.2:
        avisos.append(f"El objetivo falta en {y.isna().mean():.0%} de las filas (se descartarán)")
    falt = df[predictores].isna().mean()
    for c, v in falt[falt > 0.3].items():
        avisos.append(f"«{c}» falta en {v:.0%} de las filas")
    const = [c for c in predictores if df[c].nunique(dropna=True) <= 1]
    if const:
        avisos.append(f"Predictores constantes (no aportan): {const}")
    sospechosos = [c for c in predictores if any(k in c.lower() for k in ("y_", "target", "objetivo", "futuro"))]
    if sospechosos:
        avisos.append(f"Revise posibles fugas: {sospechosos} parecen derivadas del objetivo")
    return {"errores": errores, "avisos": avisos}


def normalizar_fechas(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    d = df.copy()
    for c in cols:
        if c in d:
            d[c] = pd.to_datetime(d[c], errors="coerce").dt.to_period("M").dt.to_timestamp()
    return d


def resumen_variables(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    x = df[cols].apply(pd.to_numeric, errors="coerce")
    d = x.describe().T
    d["faltantes_%"] = x.isna().mean() * 100
    d["asimetria"] = x.skew()
    return d.round(3)
