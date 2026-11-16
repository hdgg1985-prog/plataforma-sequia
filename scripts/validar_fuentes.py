"""Validación de las fuentes grilladas contra observaciones de ANA (pluviómetros y estaciones hidrométricas).

  python scripts/validar_fuentes.py            # usa datasets/raw/ana/*.xlsx y la caché de CHIRPS

Para cada pluviómetro con ≥ 10 años de meses completos en 1981–2024 se extrae NASA POWER, CHIRPS y ERA5 en sus
coordenadas exactas y se calcula, sobre los meses comunes:
  * lluvia mensual: r de Pearson, PBIAS (%), KGE (Gupta et al., 2009) y error relativo de la media anual;
  * SPI-3 (cada serie con su propio ajuste gamma en 1981–2024): r, POD y FAR de sequía (SPI-3 ≤ −1).
Para cada estación hidrométrica con ≥ 5 años, GloFAS (celda de mayor caudal medio en ±0,05°) frente a ANA:
r, PBIAS, KGE y NSE del caudal medio mensual.
Salidas: artifacts/validacion_fuentes/*.csv y resumen.json. No modifica la base de datos.
"""
from __future__ import annotations

import json
import re
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.data import public_multi as PM  # noqa: E402
from ml.data.ana import catalog, monthly  # noqa: E402
from ml.data.public_sources import fetch_power_point  # noqa: E402
from ml.preprocessing.spi import SPICalculator  # noqa: E402

START, END = 1981, 2024
OUT = ROOT / "artifacts" / "validacion_fuentes"
RAW = ROOT / "datasets" / "raw"


def slug(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_").upper()[:16]


def metrics(o: pd.Series, s: pd.Series) -> dict:
    m = o.notna() & s.notna()
    o, s = o[m].astype(float), s[m].astype(float)
    if len(o) < 24 or o.std() == 0 or s.std() == 0:
        return {"n": int(len(o))}
    r = float(np.corrcoef(o, s)[0, 1])
    alpha, beta = s.std() / o.std(), s.mean() / o.mean() if o.mean() else np.nan
    kge = 1 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)
    nse = 1 - ((s - o) ** 2).sum() / ((o - o.mean()) ** 2).sum()
    return {"n": int(len(o)), "r": round(r, 3), "pbias_pct": round(float((s.sum() - o.sum()) / o.sum() * 100), 1),
            "kge": round(float(kge), 3), "nse": round(float(nse), 3)}


def spi3(df: pd.DataFrame) -> pd.Series:
    d = df.assign(station_code="X")[["station_code", "date", "precip_mm"]]
    calc = SPICalculator(scales=(3,)).fit(d)
    return calc.transform(d).set_index("date")["spi3"]


def drought_skill(o: pd.Series, s: pd.Series) -> dict:
    m = o.notna() & s.notna()
    o, s = o[m], s[m]
    if len(o) < 24:
        return {}
    ob, sb = o <= -1, s <= -1
    hits, miss, fa = int((ob & sb).sum()), int((ob & ~sb).sum()), int((~ob & sb).sum())
    return {"spi_n": int(len(o)), "spi_r": round(float(np.corrcoef(o, s)[0, 1]), 3),
            "pod": round(hits / (hits + miss), 3) if hits + miss else None,
            "far": round(fa / (hits + fa), 3) if hits + fa else None, "meses_sequia_obs": hits + miss}


def chirps_at(lat: float, lon: float) -> pd.Series | None:
    cache = RAW / "chirps"
    w = json.loads((cache / "ventana.json").read_text(encoding="utf-8"))
    a0, _, c0, _, e0, f0 = w["transform"]
    r, c = int((lat - f0) // e0), int((lon - c0) // a0)
    if not (0 <= r < w["shape"][0] and 0 <= c < w["shape"][1]):
        return None
    vals = {pd.Timestamp(y, m, 1): float(np.load(cache / f"chirps_{y}_{m:02d}.npy")[r, c])
            for y in range(START, END + 1) for m in range(1, 13)}
    return pd.Series(vals)


def era5_precip_at(code: str, lat: float, lon: float) -> pd.Series:
    cache = RAW / "validacion" / "era5"
    cache.mkdir(parents=True, exist_ok=True)
    f = cache / f"era5p_{code}.json"
    if f.exists():
        p = json.loads(f.read_text(encoding="utf-8"))
    else:   # 1 variable × 44 años ≈ 115 llamadas ponderadas de Open-Meteo
        p, url = PM._get_json(PM.ERA5_URL, {"latitude": lat, "longitude": lon, "start_date": f"{START}-01-01",
                                            "end_date": f"{END}-12-31", "daily": "precipitation_sum", "models": "era5",
                                            "timezone": "America/Lima"})
        p["_url"] = url
        f.write_text(json.dumps(p), encoding="utf-8")
        time.sleep(15)
    d = pd.Series(p["daily"]["precipitation_sum"], index=pd.to_datetime(p["daily"]["time"]), dtype=float)
    g = d.groupby(d.index.to_period("M").to_timestamp())
    return g.sum(min_count=1).where(g.count() == g.size())


def nasa_precip_at(code: str, lat: float, lon: float) -> pd.Series:
    df, _ = fetch_power_point(lat, lon, START, END, RAW / "validacion" / "nasa", code)
    return df.set_index("date")["precip_mm"]


def glofas_at(code: str, lat: float, lon: float) -> tuple[pd.Series, list]:
    cache = RAW / "validacion" / "glofas"
    cache.mkdir(parents=True, exist_ok=True)
    f = cache / f"glofas_{code}.json"
    if f.exists():
        p = json.loads(f.read_text(encoding="utf-8"))
    else:
        best = None
        for dla in (-0.05, 0, 0.05):                     # celda de mayor caudal medio (año 2000) en ±0,05°
            for dlo in (-0.05, 0, 0.05):
                q, _ = PM._get_json(PM.GLOFAS_URL, {"latitude": lat + dla, "longitude": lon + dlo, "daily": "river_discharge",
                                                     "start_date": "2000-01-01", "end_date": "2000-12-31"})
                v = [x for x in q["daily"]["river_discharge"] if x is not None]
                mean = sum(v) / len(v) if v else 0
                if best is None or mean > best[0]:
                    best = (mean, lat + dla, lon + dlo)
                time.sleep(1)
        p, url = PM._get_json(PM.GLOFAS_URL, {"latitude": best[1], "longitude": best[2], "daily": "river_discharge",
                                               "start_date": "1984-01-01", "end_date": f"{END}-12-31"})
        p["_url"] = url
        f.write_text(json.dumps(p), encoding="utf-8")
        time.sleep(10)
    d = pd.Series(p["daily"]["river_discharge"], index=pd.to_datetime(p["daily"]["time"]), dtype=float)
    g = d.groupby(d.index.to_period("M").to_timestamp())
    return g.mean().where(g.count() >= 25), [p.get("latitude"), p.get("longitude")]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cat, series = catalog(RAW / "ana")
    cat = cat[cat.get("duplicado_de").isna()] if "duplicado_de" in cat else cat
    rows_p, rows_q, monthly_obs = [], [], []
    period = pd.date_range(f"{START}-01-01", f"{END}-12-01", freq="MS")
    for _, m in cat.dropna(subset=["latitud"]).iterrows():
        s = series[m["archivo"]]
        mo = monthly(s, m["tipo_variable"]).set_index("date")["valor"].reindex(period)
        code = slug(m["estacion"]) + ("_" + m["archivo"].split("(")[-1].rstrip(").xlsx") if "(" in m["archivo"] else "")
        monthly_obs.append(pd.DataFrame({"codigo": code, "estacion": m["estacion"], "variable": m["tipo_variable"],
                                         "date": period, "valor": mo.to_numpy()}))
        if m["tipo_variable"] == "precipitacion":
            if mo.notna().sum() < 120:
                continue
            obs = mo
            src = {"NASA_POWER": nasa_precip_at(code, m["latitud"], m["longitud"]).reindex(period),
                   "CHIRPS": chirps_at(m["latitud"], m["longitud"]),
                   "ERA5": era5_precip_at(code, m["latitud"], m["longitud"]).reindex(period)}
            spi_o = spi3(pd.DataFrame({"date": period, "precip_mm": obs.to_numpy()}))
            for name, sim in src.items():
                if sim is None:
                    continue
                sim = sim.reindex(period)
                spi_s = spi3(pd.DataFrame({"date": period, "precip_mm": sim.to_numpy()}))
                ok = obs.notna() & sim.notna()
                ann_o = obs[ok].groupby(obs[ok].index.year).sum().mean() if ok.any() else np.nan
                ann_s = sim[ok].groupby(sim[ok].index.year).sum().mean() if ok.any() else np.nan
                rows_p.append({"codigo": code, "estacion": m["estacion"], "cuenca": m.get("unidad_hidrografica"),
                               "lat": m["latitud"], "lon": m["longitud"], "fuente": name, "meses_obs": int(obs.notna().sum()),
                               "lluvia_anual_obs_mm": round(float(ann_o) * 1, 0), "lluvia_anual_fuente_mm": round(float(ann_s), 0),
                               **metrics(obs, sim), **drought_skill(spi_o, spi_s)})
            print("pluviómetro", m["estacion"], "listo", flush=True)
        elif m["tipo_variable"] == "caudal" and mo.loc["1997":].notna().sum() >= 60 and m["latitud"] > -9.5:
            sim, cell = glofas_at(code, m["latitud"], m["longitud"])
            rows_q.append({"codigo": code, "estacion": m["estacion"], "cuenca": m.get("unidad_hidrografica"), "tipo": m.get("tipo"),
                           "celda_glofas": cell, "q_media_obs": round(float(mo.loc["1997":].mean()), 2),
                           "q_media_glofas": round(float(sim.reindex(period).loc["1997":][mo.loc["1997":].notna()].mean()), 2),
                           **metrics(mo.loc["1997":], sim.reindex(period).loc["1997":])})
            print("hidrométrica", m["estacion"], "lista", flush=True)
    P, Q = pd.DataFrame(rows_p), pd.DataFrame(rows_q)
    P.to_csv(OUT / "lluvia_por_pluviometro.csv", index=False, encoding="utf-8")
    Q.to_csv(OUT / "caudal_glofas_vs_ana.csv", index=False, encoding="utf-8")
    pd.concat(monthly_obs).to_csv(OUT / "ana_mensual.csv", index=False, encoding="utf-8", date_format="%Y-%m-%d")
    agg = P.groupby("fuente").agg(pluviometros=("codigo", "nunique"), r_mediana=("r", "median"), kge_mediana=("kge", "median"),
                                  pbias_mediana=("pbias_pct", "median"), spi_r_mediana=("spi_r", "median"),
                                  pod_mediana=("pod", "median"), far_mediana=("far", "median")).round(3)
    # comparación justa: sólo pluviómetros donde existen las tres fuentes
    common = P.groupby("codigo")["fuente"].nunique()
    Pc = P[P["codigo"].isin(common[common == 3].index)]
    agg_c = Pc.groupby("fuente")[["r", "kge", "pbias_pct", "spi_r", "pod", "far"]].median().round(3)
    agg.to_csv(OUT / "resumen_lluvia.csv", encoding="utf-8")
    agg_c.to_csv(OUT / "resumen_lluvia_comun.csv", encoding="utf-8")
    json.dump({"resumen": agg.reset_index().to_dict("records"), "resumen_comun": agg_c.reset_index().to_dict("records"),
               "pluviometros_comunes": int((common == 3).sum()), "caudal": Q.to_dict("records")},
              open(OUT / "resumen.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2, default=str)
    print(agg.to_string())
    print("Comunes:", int((common == 3).sum()))
    print(agg_c.to_string())
    print(Q.to_string())


if __name__ == "__main__":
    main()
