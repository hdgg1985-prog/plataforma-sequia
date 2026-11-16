"""Lector de series exportadas por ANA («DatosSerie*.xlsx»), con un archivo sintético del mismo formato."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml.data import ana


def _write(path, estacion, variable, tipo, years, value):
    head = [[None] * 14 for _ in range(13)]
    head[1][0] = "AUTORIDAD NACIONAL DEL AGUA - ANA"
    for i, (k, v) in enumerate([("Estación", estacion), ("Variable", variable), ("Operador", "SENAMHI"),
                                ("WGS 84 Geográficas", "Latitud: -7.6609 / Longitud: -78.9608"), ("Tipo", tipo),
                                ("Ámbito Político", "Dpto: La Libertad"), ("Ámbito Administrativo", "ALA: Chicama"),
                                ("Unidad Hidrográfica", "Cuenca Chicama")], start=4):
        head[i][0], head[i][2] = k, v
    rows = [["Año", "Día", "Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago", "Set", "Oct", "Nov", "Dic"]]
    for y in years:
        for d in range(1, 32):
            rows.append([y, d] + [value(y, m, d) for m in range(1, 13)])
    pd.DataFrame(head + rows).to_excel(path, header=False, index=False)


def test_lee_cabecera_y_matriz(tmp_path):
    f = tmp_path / "DatosSerie.xlsx"
    _write(f, "Salinar", "Caudal Promedio Diario (m³/s)", "Convencional / Hidrométrica", [2000], lambda y, m, d: float(m))
    s, meta = ana.read_ana(f)
    assert meta["estacion"] == "Salinar" and meta["tipo_variable"] == "caudal"
    assert (meta["latitud"], meta["longitud"]) == (-7.6609, -78.9608)
    assert len(s) == 366 and s["valor"].notna().all()               # 2000 bisiesto; 30-feb, 31-abr… descartados
    mo = ana.monthly(s, "caudal")
    assert list(mo["valor"].iloc[:3]) == [1.0, 2.0, 3.0]


def test_mensual_lluvia_exige_dias(tmp_path):
    f = tmp_path / "DatosSerie (2).xlsx"
    _write(f, "Callancas", "Precipitación Acumulada 1 Día (mm)", "Convencional / Climática", [1990],
           lambda y, m, d: np.nan if (m == 2 and d > 10) else 1.0)
    s, meta = ana.read_ana(f)
    mo = ana.monthly(s, "precipitacion")
    assert meta["tipo_variable"] == "precipitacion"
    assert mo["valor"].iloc[0] == 31.0 and np.isnan(mo["valor"].iloc[1])   # febrero con 10 días → faltante


def test_formato_ajeno_rechazado(tmp_path):
    f = tmp_path / "otro.xlsx"
    pd.DataFrame({"a": [1, 2]}).to_excel(f, index=False)
    with pytest.raises(ValueError):
        ana.read_ana(f)


def test_catalogo_duplicados_y_tabla_caudal(tmp_path):
    _write(tmp_path / "DatosSerie (5).xlsx", "Salinar", "Caudal Promedio Diario (m³/s)", "Convencional / Hidrométrica",
           range(1995, 2001), lambda y, m, d: 5.0)
    (tmp_path / "DatosSerie (6).xlsx").write_bytes((tmp_path / "DatosSerie (5).xlsx").read_bytes())
    _write(tmp_path / "DatosSerie (7).xlsx", "Salinar", "Caudal Promedio Diario (m³/s)", "Automática / Hidrométrica",
           range(1995, 2001), lambda y, m, d: 9.0)
    cat, series = ana.catalog(tmp_path)
    assert cat["duplicado_de"].notna().sum() == 1                     # (6) es copia exacta de (5)
    df, used = ana.hydro_table(cat, series, start="1995-01-01")
    assert used[0]["codigo"] == "A_SALINAR" and len(used) == 1
    assert (df["caudal_m3s"] == 5.0).all()                            # la automática no se mezcla con la convencional
