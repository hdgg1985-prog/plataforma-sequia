"""Lector de las series exportadas por ANA (SNIRH / ANDREA, «DatosSerie*.xlsx»).

Formato observado (hoja «Datos»):
  filas 0–12: cabecera con Estación, Variable, Operador, coordenadas WGS 84, Tipo, ámbito político y
              administrativo y Unidad hidrográfica (etiqueta en la columna 0, valor en la columna 2);
  fila «Año | Día | Ene … Dic»: inicio de la matriz; cada fila = (año, día del mes) y 12 columnas mensuales.

Se lee sólo como datos (sin fórmulas ni macros) y no se imputa: los días ausentes quedan como faltantes.
"""
from __future__ import annotations

import hashlib
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

MONTHS = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "set", "oct", "nov", "dic"]


def _norm(s) -> str:
    s = "" if s is None or (isinstance(s, float) and np.isnan(s)) else str(s)
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"\s+", " ", s).strip().lower()


def variable_kind(variable: str) -> str:
    v = _norm(variable)
    if "caudal" in v:
        return "caudal"
    if "precipit" in v:
        return "precipitacion"
    if "temperatura" in v and "max" in v:
        return "tmax"
    if "temperatura" in v and "min" in v:
        return "tmin"
    if "temperatura" in v:
        return "temperatura"
    if "humedad" in v:
        return "humedad"
    if "nivel" in v:
        return "nivel"
    return "otra"


def read_ana(path: Path) -> tuple[pd.DataFrame, dict]:
    raw = pd.read_excel(path, sheet_name=0, header=None, engine="openpyxl")
    meta: dict = {"archivo": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    labels = {"estacion": "estacion", "variable": "variable", "operador": "operador", "wgs 84 geograficas": "coordenadas",
              "tipo": "tipo", "ambito politico": "ambito_politico", "ambito administrativo": "ambito_administrativo",
              "unidad hidrografica": "unidad_hidrografica"}
    start = None
    for i in range(min(len(raw), 40)):
        k = _norm(raw.iat[i, 0])
        if k in labels:
            meta[labels[k]] = str(raw.iat[i, 2]).strip()
        if k == "ano" and _norm(raw.iat[i, 1]) == "dia":
            start = i + 1
            break
    if start is None or "variable" not in meta:
        raise ValueError(f"{path.name}: no tiene el formato de serie de ANA (cabecera «Año | Día | Ene…Dic»)")
    m = re.search(r"Latitud:\s*(-?\d+(?:\.\d+)?)\s*/\s*Longitud:\s*(-?\d+(?:\.\d+)?)", meta.get("coordenadas", ""))
    meta["latitud"], meta["longitud"] = (float(m.group(1)), float(m.group(2))) if m else (None, None)
    meta["tipo_variable"] = variable_kind(meta["variable"])
    body = raw.iloc[start:, :14].copy()
    body.columns = ["anio", "dia"] + MONTHS
    body = body[pd.to_numeric(body["anio"], errors="coerce").notna() & pd.to_numeric(body["dia"], errors="coerce").notna()]
    long = body.melt(id_vars=["anio", "dia"], value_vars=MONTHS, var_name="mes", value_name="valor")
    long["mes"] = long["mes"].map({m_: i + 1 for i, m_ in enumerate(MONTHS)})
    long["fecha"] = pd.to_datetime(dict(year=long["anio"].astype(int), month=long["mes"], day=long["dia"].astype(int)), errors="coerce")
    long = long.dropna(subset=["fecha"])                       # 30 de febrero, 31 de abril, etc.
    long["valor"] = pd.to_numeric(long["valor"], errors="coerce")
    s = long.set_index("fecha")["valor"].sort_index()
    s = s[~s.index.duplicated()]
    if s.notna().any():
        s = s.loc[s.first_valid_index():s.last_valid_index()]
        s = s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="D"))
    meta.update({"desde": str(s.first_valid_index().date()) if s.notna().any() else None,
                 "hasta": str(s.last_valid_index().date()) if s.notna().any() else None,
                 "dias": int(len(s)), "dias_validos": int(s.notna().sum()),
                 "faltantes_pct": round(float(s.isna().mean() * 100), 2) if len(s) else 100.0,
                 "negativos": int((s < 0).sum())})
    return s.rename_axis("fecha").rename("valor").to_frame().reset_index(), meta


def monthly(daily: pd.DataFrame, kind: str, min_days: int = 25) -> pd.DataFrame:
    """Diario → mensual. Caudal: media; precipitación: suma (sólo con ≥ ``min_days`` días válidos)."""
    d = daily.assign(mes=daily["fecha"].dt.to_period("M").dt.to_timestamp())
    g = d.groupby("mes")["valor"]
    agg = g.sum(min_count=1) if kind == "precipitacion" else g.mean()
    n = g.count()
    return pd.DataFrame({"date": agg.index, "valor": agg.where(n >= min_days).to_numpy(), "dias_validos": n.to_numpy()})


def station_code(name: str) -> str:
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return "A_" + re.sub(r"[^A-Za-z0-9]+", "", s).upper()[:14]


def hydro_table(cat: pd.DataFrame, series: dict[str, pd.DataFrame], start: str = "1981-01-01", min_months: int = 60) -> tuple[pd.DataFrame, list[dict]]:
    """Caudal medio mensual observado, una serie por estación: la serie CONVENCIONAL más larga (no se mezclan
    instrumentos automáticos ni puntos de monitoreo con la serie convencional)."""
    q = cat[(cat["tipo_variable"] == "caudal") & cat["duplicado_de"].isna() & cat["error"].isna()].copy()
    q = q[q["tipo"].fillna("").str.contains("Convencional")]
    q["_key"] = q["estacion"].map(lambda s: _norm(s))
    frames, used = [], []
    for _, grp in q.groupby("_key"):
        best = grp.sort_values("dias_validos", ascending=False).iloc[0]
        mo = monthly(series[best["archivo"]], "caudal")
        mo = mo[(mo["date"] >= pd.Timestamp(start))]
        if mo["valor"].notna().sum() < min_months:
            continue
        code = station_code(best["estacion"])
        frames.append(pd.DataFrame({"station_code": code, "date": mo["date"], "caudal_m3s": mo["valor"].round(3)}))
        used.append({"codigo": code, "estacion": best["estacion"], "archivo": best["archivo"], "sha256": best["sha256"],
                     "cuenca": best.get("unidad_hidrografica"), "lat": best["latitud"], "lon": best["longitud"],
                     "operador": best.get("operador"), "meses_validos": int(mo["valor"].notna().sum())})
    return (pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["station_code", "date", "caudal_m3s"])), used


def catalog(folder: Path) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Lee todos los archivos; descarta duplicados exactos por SHA-256."""
    rows, series, seen = [], {}, {}
    for f in sorted(folder.glob("*.xls*")):
        try:
            s, meta = read_ana(f)
        except Exception as e:  # noqa: BLE001
            rows.append({"archivo": f.name, "error": str(e)[:200]})
            continue
        if meta["sha256"] in seen:
            rows.append({**meta, "duplicado_de": seen[meta["sha256"]]})
            continue
        seen[meta["sha256"]] = f.name
        rows.append(meta)
        series[f.name] = s
    cat = pd.DataFrame(rows)
    for col in ("duplicado_de", "error", "tipo_variable", "tipo", "estacion"):
        if col not in cat:
            cat[col] = None
    return cat, series
