"""Fuentes públicas adicionales, descargables sin cuenta ni clave.

* **CHIRPS v2.0** (Climate Hazards Center, UC Santa Barbara): precipitación mensual satelital
  combinada con pluviómetros, 0,05°. Se leen sólo las ventanas de La Libertad de los COG
  globales mensuales (lectura por rangos HTTP; no se descarga el archivo global de 24 MB).
  https://data.chc.ucsb.edu/products/CHIRPS/v2.0/global_monthly/cogs/ · Licencia CC BY 4.0
  (cita: Funk et al., 2015, Scientific Data 2:150066).
* **ERA5** (ECMWF / Copernicus C3S) vía la API histórica de Open-Meteo: diario → mensual,
  0,25°. https://archive-api.open-meteo.com/ · Licencia CC BY 4.0 (Copernicus + Open-Meteo).
* **GloFAS v4** (Copernicus Emergency Management Service) vía la API de inundaciones de
  Open-Meteo: caudal diario SIMULADO por el modelo hidrológico (reanálisis), 0,05°.
  https://flood-api.open-meteo.com/ · Licencia CC BY 4.0. NO es caudal aforado.
* **Índices climáticos NOAA**: Niño 1+2 (CPC, ERSSTv5, anomalía base 1991–2020), SOI (CPC) y
  PDO (NCEI, ERSSTv5). Dominio público (Gobierno de EE. UU.).

Toda respuesta cruda se guarda en ``datasets/raw/<fuente>/`` con URL y fecha de descarga.
Las descargas son reanudables: si un mes de CHIRPS ya está en caché no se vuelve a pedir.
"""
from __future__ import annotations

import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from ml.data.public_sources import fetch_oni

UA = {"User-Agent": "plataforma-hidrica/1.0 (investigacion academica UNT)"}
CHIRPS_COG = "https://data.chc.ucsb.edu/products/CHIRPS/v2.0/global_monthly/cogs/chirps-v2.0.{y}.{m:02d}.cog"
ERA5_URL = "https://archive-api.open-meteo.com/v1/archive"
GLOFAS_URL = "https://flood-api.open-meteo.com/v1/flood"
NINO_URL = "https://www.cpc.ncep.noaa.gov/data/indices/ersst5.nino.mth.91-20.ascii"
SOI_URL = "https://www.cpc.ncep.noaa.gov/data/indices/soi"
PDO_URL = "https://www.ncei.noaa.gov/pub/data/cmb/ersst/v5/index/ersst.v5.pdo.dat"
# Ventana de La Libertad (con margen): oeste, sur, este, norte
BBOX = (-80.0, -9.5, -76.8, -6.8)

# Celdas GloFAS sobre el cauce, elegidas como la celda de mayor caudal medio (año 2000) en una
# malla de ±0,1° alrededor del tramo bajo de cada río (scripts de exploración documentados en docs/14).
RIVERS: list[dict] = [
    {"code": "QMOC", "name": "Río Moche (tramo bajo)", "latitude": -8.15, "longitude": -79.05},
    {"code": "QCHI", "name": "Río Chicama (tramo bajo)", "latitude": -7.75, "longitude": -79.10},
    {"code": "QJEQ", "name": "Río Jequetepeque (tramo bajo)", "latitude": -7.32, "longitude": -79.55},
    {"code": "QVIR", "name": "Río Virú (tramo bajo)", "latitude": -8.40, "longitude": -78.80},
    {"code": "QSAN", "name": "Río Santa (tramo bajo, límite sur)", "latitude": -8.85, "longitude": -78.60},
]

META = {
    "CHIRPS": {"name": "CHIRPS v2.0 – precipitación mensual 0,05°", "institution": "Climate Hazards Center, UC Santa Barbara",
               "url": "https://www.chc.ucsb.edu/data/chirps", "license": "CC BY 4.0 – citar Funk et al. (2015) Sci. Data 2:150066"},
    "ERA5": {"name": "ERA5 – reanálisis horario agregado (vía Open-Meteo)", "institution": "ECMWF / Copernicus Climate Change Service; Open-Meteo",
             "url": "https://open-meteo.com/en/docs/historical-weather-api", "license": "CC BY 4.0 – citar Hersbach et al. (2020) y Open-Meteo"},
    "GLOFAS": {"name": "GloFAS v4 – caudal simulado (reanálisis hidrológico)", "institution": "Copernicus Emergency Management Service; Open-Meteo",
               "url": "https://open-meteo.com/en/docs/flood-api", "license": "CC BY 4.0 – citar Harrigan et al. (2020) y Open-Meteo"},
    "NOAA_IDX": {"name": "Niño 1+2 (ERSSTv5), SOI y PDO", "institution": "NOAA CPC y NOAA NCEI", "url": NINO_URL,
                 "license": "Dominio público (Gobierno de EE. UU.)"},
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _get(url: str, params: dict | None = None, timeout: int = 180, tries: int = 8) -> requests.Response:
    """GET con reintentos exponenciales ante 429/5xx (límite de uso de Open-Meteo: espera hasta 15 min)."""
    wait = 30.0
    for i in range(tries):
        try:
            r = requests.get(url, params=params, headers=UA, timeout=timeout)
            if r.status_code == 429 or r.status_code >= 500:
                raise requests.HTTPError(f"HTTP {r.status_code}", response=r)
            r.raise_for_status()
            return r
        except (requests.ConnectionError, requests.Timeout, requests.HTTPError):
            if i == tries - 1:
                raise
            time.sleep(wait)
            wait = min(wait * 2, 900)
    raise RuntimeError("inalcanzable")


def _get_json(url: str, params: dict, tries: int = 6) -> tuple[dict, str]:
    """Como ``_get`` pero reintenta también respuestas vacías o no JSON (cortes del servidor)."""
    for i in range(tries):
        r = _get(url, params)
        try:
            return r.json(), r.url
        except ValueError:
            if i == tries - 1:
                raise
            time.sleep(60 * (i + 1))
    raise RuntimeError("inalcanzable")


# --------------------------------------------------------------------------- CHIRPS
def _chirps_month(y: int, m: int, cache: Path) -> Path:
    out = cache / f"chirps_{y}_{m:02d}.npy"
    if out.exists():
        return out
    os.environ.setdefault("GDAL_HTTP_USERAGENT", UA["User-Agent"])
    os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
    os.environ.setdefault("GDAL_HTTP_MAX_RETRY", "5")
    os.environ.setdefault("GDAL_HTTP_RETRY_DELAY", "3")
    import rasterio
    from rasterio.windows import from_bounds
    url = "/vsicurl/" + CHIRPS_COG.format(y=y, m=m)
    for i in range(4):
        try:
            with rasterio.open(url) as src:
                w = from_bounds(*BBOX, src.transform).round_offsets().round_lengths()
                a = src.read(1, window=w).astype("float32")
                t = src.window_transform(w)
            break
        except Exception:  # noqa: BLE001
            if i == 3:
                raise
            time.sleep(10 * (i + 1))
    a[a < 0] = np.nan                                   # -9999 = sin dato (océano)
    tmp = out.with_suffix(".tmp.npy")
    np.save(tmp, a)
    tmp.replace(out)
    meta = cache / "ventana.json"
    if not meta.exists():
        meta.write_text(json.dumps({"transform": list(t)[:6], "shape": list(a.shape), "bbox": BBOX, "crs": "EPSG:4326"}), encoding="utf-8")
    return out


def fetch_chirps(points: list[dict], start: int, end: int, raw_dir: Path, workers: int = 8, progress=None) -> tuple[pd.DataFrame, dict]:
    cache = raw_dir / "chirps"
    cache.mkdir(parents=True, exist_ok=True)
    months = [(y, m) for y in range(start, end + 1) for m in range(1, 13)]
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for _ in ex.map(lambda ym: _chirps_month(ym[0], ym[1], cache), months):
            done += 1
            if progress and done % 24 == 0:
                progress(done / len(months), f"CHIRPS {done}/{len(months)} meses")
    win = json.loads((cache / "ventana.json").read_text(encoding="utf-8"))
    a0, b0, c0, d0, e0, f0 = win["transform"]          # x = c0 + col·a0 ; y = f0 + row·e0
    idx = {p["code"]: (int((p["latitude"] - f0) // e0), int((p["longitude"] - c0) // a0)) for p in points}
    rows = []
    for y, m in months:
        a = np.load(cache / f"chirps_{y}_{m:02d}.npy")
        for code, (r, c) in idx.items():
            rows.append({"station_code": code, "date": pd.Timestamp(y, m, 1), "precip_mm": float(np.round(a[r, c], 2))})
    df = pd.DataFrame(rows)
    prov = {**META["CHIRPS"], "plantilla_url": CHIRPS_COG, "ventana": win, "meses": len(months), "metodo": "celda 0,05° más cercana",
            "celdas": {k: {"fila": v[0], "columna": v[1]} for k, v in idx.items()}, "descargado": _now()}
    return df, prov


# --------------------------------------------------------------------------- ERA5 (Open-Meteo)
ERA5_DAILY = ["precipitation_sum", "temperature_2m_mean", "temperature_2m_max", "temperature_2m_min",
              "relative_humidity_2m_mean", "wind_speed_10m_mean", "shortwave_radiation_sum", "et0_fao_evapotranspiration"]


# Open-Meteo (uso gratuito) pondera cada pedido ≈ (días/14)·(variables/10) llamadas, con topes de 600/min,
# 5 000/h y 10 000/día. Un pedido de 44 años y 8 variables pesa ≈ 920 llamadas y supera el tope por minuto,
# por eso se pide en tramos de ERA5_CHUNK_YEARS años con una pausa entre tramos (≈ 4 600 llamadas/h).
ERA5_CHUNK_YEARS = 10
ERA5_PAUSE_S = 160


def _chunks(start: int, end: int, size: int) -> list[tuple[int, int]]:
    return [(y, min(y + size - 1, end)) for y in range(start, end + 1, size)]


def _era5_chunk(p: dict, y0: int, y1: int, cache: Path, pause: float) -> dict:
    f = cache / f"era5_{p['code']}_{y0}_{y1}.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    payload, url = _get_json(ERA5_URL, {"latitude": p["latitude"], "longitude": p["longitude"], "start_date": f"{y0}-01-01",
                                        "end_date": f"{y1}-12-31", "daily": ",".join(ERA5_DAILY), "models": "era5",
                                        "timezone": "America/Lima", "wind_speed_unit": "ms"})
    payload["_url"], payload["_descargado"] = url, _now()
    f.write_text(json.dumps(payload), encoding="utf-8")
    time.sleep(pause)
    return payload


def fetch_era5_point(p: dict, start: int, end: int, raw_dir: Path, pause: float = ERA5_PAUSE_S) -> tuple[pd.DataFrame, dict]:
    cache = raw_dir / "era5"
    cache.mkdir(parents=True, exist_ok=True)
    whole = cache / f"era5_{p['code']}_{start}_{end}.json"          # caché de un único tramo (compatibilidad)
    parts = [json.loads(whole.read_text(encoding="utf-8"))] if whole.exists() else \
        [_era5_chunk(p, y0, y1, cache, pause) for y0, y1 in _chunks(start, end, ERA5_CHUNK_YEARS)]
    payload = {**parts[0], "_url": [x.get("_url") for x in parts], "_descargado": parts[-1].get("_descargado"),
               "daily": {k: sum((x["daily"][k] for x in parts), []) for k in parts[0]["daily"]}}
    d = pd.DataFrame(payload["daily"])
    d["date"] = pd.to_datetime(d["time"]).dt.to_period("M").dt.to_timestamp()
    g = d.groupby("date")
    n = g["precipitation_sum"].count()
    full = n == n.index.days_in_month
    out = pd.DataFrame({
        # sumas mensuales sólo si el mes está completo; si no, faltante (no se extrapola)
        "precip_mm": g["precipitation_sum"].sum(min_count=1).where(full),
        "t2m_c": g["temperature_2m_mean"].mean(), "tmax_c": g["temperature_2m_max"].mean(), "tmin_c": g["temperature_2m_min"].mean(),
        "rh_pct": g["relative_humidity_2m_mean"].mean(),
        # viento a 10 m → 2 m con el perfil logarítmico de FAO-56 (ec. 47): u2 = u10 · 4,87 / ln(67,8·10 − 5,42)
        "wind_ms": g["wind_speed_10m_mean"].mean() * 4.87 / np.log(67.8 * 10 - 5.42),
        "radiation_mj": g["shortwave_radiation_sum"].mean(),
        "et0_mm": g["et0_fao_evapotranspiration"].sum(min_count=1).where(g["et0_fao_evapotranspiration"].count() == n.index.days_in_month),
    }).round(3).reset_index()
    out.insert(0, "station_code", p["code"])
    meta = {"url": payload.get("_url"), "celda": [payload.get("latitude"), payload.get("longitude")],
            "elevacion_celda_m": payload.get("elevation"), "descargado": payload.get("_descargado")}
    return out, meta


def fetch_era5(points: list[dict], start: int, end: int, raw_dir: Path, progress=None) -> tuple[pd.DataFrame, dict]:
    frames, meta = [], {}
    for i, p in enumerate(points):
        df, m = fetch_era5_point(p, start, end, raw_dir)
        frames.append(df)
        meta[p["code"]] = m
        if progress:
            progress((i + 1) / len(points), f"ERA5 {p['code']} descargado")
    return pd.concat(frames, ignore_index=True), {**META["ERA5"], "variables_diarias": ERA5_DAILY, "puntos": meta,
                                                   "conversion_viento": "u2 = u10·4,87/ln(67,8·10−5,42) (FAO-56, ec. 47)"}


# --------------------------------------------------------------------------- GloFAS (Open-Meteo)
def fetch_glofas(rivers: list[dict], start: int, end: int, raw_dir: Path) -> tuple[pd.DataFrame, dict]:
    cache = raw_dir / "glofas"
    cache.mkdir(parents=True, exist_ok=True)
    start = max(start, 1984)                             # se piden desde 1984; en la práctica hay datos desde 1997
    frames, meta = [], {}
    for rv in rivers:
        f = cache / f"glofas_{rv['code']}_{start}_{end}.json"
        if f.exists():
            payload = json.loads(f.read_text(encoding="utf-8"))
        else:
            payload, url = _get_json(GLOFAS_URL, {"latitude": rv["latitude"], "longitude": rv["longitude"], "daily": "river_discharge",
                                                  "start_date": f"{start}-01-01", "end_date": f"{end}-12-31"})
            payload["_url"], payload["_descargado"] = url, _now()
            f.write_text(json.dumps(payload), encoding="utf-8")
            time.sleep(30)
        d = pd.DataFrame(payload["daily"])
        d["date"] = pd.to_datetime(d["time"]).dt.to_period("M").dt.to_timestamp()
        g = d.groupby("date")["river_discharge"]
        m = g.mean().where(g.count() >= 25)              # media mensual sólo con ≥ 25 días válidos
        # Open-Meteo sólo sirve GloFAS desde 1997 (antes devuelve nulos): se recortan los meses vacíos del inicio
        # y del final; los huecos intermedios se conservan como faltantes.
        valid = m.dropna()
        if not valid.empty:
            m = m.loc[valid.index.min():valid.index.max()]
        frames.append(pd.DataFrame({"station_code": rv["code"], "date": m.index, "caudal_m3s": m.round(3).to_numpy()}))
        meta[rv["code"]] = {"nombre": rv["name"], "celda": [payload.get("latitude"), payload.get("longitude")], "url": payload.get("_url"),
                            "descargado": payload.get("_descargado")}
    df = pd.concat(frames, ignore_index=True)
    return df, {**META["GLOFAS"], "rios": meta, "agregacion": "media mensual de caudal diario (≥ 25 días válidos)",
                "advertencia": ("Caudal SIMULADO por GloFAS (modelo LISFLOOD forzado con ERA5), no aforado. En ríos costeros "
                                "regulados o con derivaciones de riego (p. ej. Chavimochic en el Santa, Gallito Ciego en el "
                                "Jequetepeque) puede sobrestimar el caudal. Úsese como referencia hasta disponer de datos de ANA.")}


# --------------------------------------------------------------------------- índices climáticos
def parse_nino12(text: str) -> pd.DataFrame:
    rows = []
    for line in text.splitlines()[1:]:
        p = line.split()
        if len(p) >= 4 and p[0].isdigit():
            rows.append({"date": pd.Timestamp(int(p[0]), int(p[1]), 1), "nino12": float(p[2]), "nino12_anom": float(p[3])})
    return pd.DataFrame(rows)


_NUM = re.compile(r"-?\d+(?:\.\d+)?")


def _year_rows(line: str) -> tuple[int, list[float]] | None:
    """«AAAA v1 … v12»; tolera valores pegados como «-1.7-999.9» (formato de ancho fijo de NOAA)."""
    s = line.strip()
    if len(s) < 5 or not s[:4].isdigit():
        return None
    vals = [float(v) for v in _NUM.findall(s[4:])]
    return (int(s[:4]), vals) if len(vals) == 12 else None


def parse_soi(text: str) -> pd.DataFrame:
    """Primer bloque del archivo CPC (anomalía estandarizada Tahití − Darwin)."""
    rows, started = [], False
    for line in text.splitlines():
        if line.strip().startswith("YEAR"):
            if started:
                break
            started = True
            continue
        yr = _year_rows(line) if started else None
        if yr:
            rows += [{"date": pd.Timestamp(yr[0], m, 1), "soi": v} for m, v in enumerate(yr[1], 1) if v > -99]
    return pd.DataFrame(rows)


def parse_pdo(text: str) -> pd.DataFrame:
    rows = []
    for line in text.splitlines():
        yr = _year_rows(line)
        if yr:
            rows += [{"date": pd.Timestamp(yr[0], m, 1), "pdo": v} for m, v in enumerate(yr[1], 1) if abs(v) < 90]
    return pd.DataFrame(rows)


def fetch_indices(raw_dir: Path) -> tuple[pd.DataFrame, dict]:
    cache = raw_dir / "indices"
    cache.mkdir(parents=True, exist_ok=True)
    texts = {}
    for name, url in {"nino12": NINO_URL, "soi": SOI_URL, "pdo": PDO_URL}.items():
        r = _get(url)
        texts[name] = r.text
        (cache / Path(url).name).write_text(r.text, encoding="utf-8")
    oni = fetch_oni(cache)
    df = parse_nino12(texts["nino12"])[["date", "nino12_anom"]]
    for extra in (parse_soi(texts["soi"]), parse_pdo(texts["pdo"]), oni):
        df = df.merge(extra, on="date", how="outer")
    df = df.sort_values("date").reset_index(drop=True)
    return df, {**META["NOAA_IDX"], "urls": {"nino12": NINO_URL, "soi": SOI_URL, "pdo": PDO_URL}, "descargado": _now(),
                "nota": "Niño 1+2 es la región frente a la costa norte del Perú (El Niño costero); base de anomalía 1991–2020."}


# --------------------------------------------------------------------------- ensamblado
def build_multisource(points: list[dict], start: int, end: int, raw_root: Path, progress=None) -> dict:
    """Descarga todo y devuelve los datasets listos para registrar (esquema canónico)."""
    log = progress or (lambda f, m: None)
    chirps, p_chirps = fetch_chirps(points, start, end, raw_root, progress=lambda f, m: log(0.05 + 0.55 * f, m))
    era5, p_era5 = fetch_era5(points, start, end, raw_root, progress=lambda f, m: log(0.60 + 0.20 * f, m))
    idx, p_idx = fetch_indices(raw_root)
    log(0.85, "Índices NOAA descargados")
    glofas, p_glofas = fetch_glofas(RIVERS, start, end, raw_root)
    log(0.95, "GloFAS descargado")
    oni = idx[["date", "oni"]].dropna()
    met = era5.drop(columns=["precip_mm"]).copy()
    # evap_flux_mj: ET0 FAO-56 de ERA5 (mm/día) expresada como equivalente energético con λ = 2,45 MJ/kg
    # (FAO-56, ec. 20). Es evapotranspiración de REFERENCIA, no la real de NASA POWER (EVPTRNS).
    days = met["date"].dt.days_in_month
    met["evap_flux_mj"] = (met.pop("et0_mm") / days * 2.45).round(3)
    # Dataset A: precipitación CHIRPS + meteorología ERA5 + ONI
    a = chirps.merge(met, on=["station_code", "date"], how="left").merge(oni, on="date", how="left")
    # Dataset B: todo ERA5 (análisis de sensibilidad a la fuente de precipitación)
    b = era5[["station_code", "date", "precip_mm"]].merge(met, on=["station_code", "date"], how="left").merge(oni, on="date", how="left")
    advert = ("Celdas de reanálisis/satélite, no estaciones in situ. CHIRPS mezcla satélite con pluviómetros (incluidos de "
              "SENAMHI) y representa mejor la lluvia andina que MERRA-2; ERA5 tiene 0,25° y suaviza la orografía. "
              "evap_flux_mj = ET0 FAO-56 (ERA5) × 2,45 MJ/kg: evapotranspiración de referencia, no real; no es comparable "
              "directamente con el EVPTRNS de NASA POWER.")
    return {
        "chirps_era5": (a, {"fuentes": {"precipitacion": p_chirps, "meteorologia": p_era5, "oni": p_idx}, "advertencia": advert}),
        "era5": (b, {"fuentes": {"todo": p_era5, "oni": p_idx}, "advertencia": advert}),
        "indices": (idx, p_idx),
        "et0": (era5[["station_code", "date", "et0_mm"]], p_era5),
        "glofas": (glofas, p_glofas),
    }
