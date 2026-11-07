"""Pruebas del importador SENAMHI con archivos construidos según los formatos documentados
por SENAMHI (texto por espacios sin encabezado; tabla «AÑO / MES / DÍA» con S/D y T).
No sustituyen la verificación con una descarga real."""
from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pytest

from ml.data.senamhi import daily_to_monthly, read_senamhi


def _days(start="2020-01-01", end="2020-03-31"):
    return pd.date_range(start, end, freq="D")


def test_txt_sin_encabezado_por_espacios():
    lines = []
    for d in _days():
        p = -99.9 if (d.month == 2 and d.day <= 10) else 1.5  # febrero con 10 días faltantes → mes incompleto
        lines.append(f"{d.year} {d.month:>2} {d.day:>2} {p:6.1f} {25.0:5.1f} {15.0:5.1f}")
    df = read_senamhi("estacion.txt", "\n".join(lines).encode("latin-1"))
    m = daily_to_monthly(df, "trx")
    assert list(m["station_code"].unique()) == ["TRX"] and len(m) == 3
    assert m.loc[0, "precip_mm"] == pytest.approx(31 * 1.5)
    assert np.isnan(m.loc[1, "precip_mm"])  # 19 días válidos < 25
    assert m.loc[2, "t2m_c"] == pytest.approx(20.0)


def test_tabla_con_encabezado_sd_y_trazas_latin1():
    rows = ["AÑO / MES / DÍA;TEMPERATURA (°C) MAX;TEMPERATURA (°C) MIN;HUMEDAD RELATIVA (%);PRECIPITACIÓN (mm/día) TOTAL"]
    for d in _days("2021-01-01", "2021-01-31"):
        p = "T" if d.day == 1 else ("S/D" if d.day == 2 else "2,0")
        rows.append(f"{d:%Y/%m/%d};S/D;14.2;80;{p}")
    df = read_senamhi("reporte.csv", "\n".join(rows).encode("latin-1"))
    assert df["p"].iloc[0] == 0 and np.isnan(df["p"].iloc[1])
    m = daily_to_monthly(df, "CAJ")
    assert m.loc[0, "precip_mm"] == pytest.approx(29 * 2.0)  # 30 días válidos ≥ 25
    assert np.isnan(m.loc[0, "tmax_c"]) and m.loc[0, "tmin_c"] == pytest.approx(14.2)


def test_excel_columnas_separadas():
    d = _days("2022-05-01", "2022-05-31")
    df = pd.DataFrame({"AÑO": d.year, "MES": d.month, "DÍA": d.day, "PRECIPITACIÓN (mm/día)": 0.4})
    buf = io.BytesIO()
    df.to_excel(buf, index=False)
    m = daily_to_monthly(read_senamhi("serie.xlsx", buf.getvalue()), "HUA")
    assert m.loc[0, "precip_mm"] == pytest.approx(31 * 0.4) and "tmax_c" not in m


def test_formato_no_reconocido():
    with pytest.raises(ValueError):
        read_senamhi("x.csv", b"col1,col2\n1,2\n")
    with pytest.raises(ValueError):
        read_senamhi("x.exe", b"MZ")
