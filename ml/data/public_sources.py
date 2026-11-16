"""Integración de fuentes públicas verificables.

* NASA POWER (Prediction Of Worldwide Energy Resources), NASA Langley Research
  Center – API mensual por punto. https://power.larc.nasa.gov/ . Datos de libre uso
  (política de datos abiertos de la NASA; se solicita citar la fuente).
* NOAA CPC – Oceanic Niño Index (ONI), ERSSTv5.
  https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt . Dominio público (EE. UU.).

Las respuestas crudas se guardan en ``datasets/raw`` con fecha de descarga y URL
para garantizar procedencia y reproducibilidad.
"""
from __future__ import annotations

import calendar
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

POWER_URL = "https://power.larc.nasa.gov/api/temporal/monthly/point"
ONI_URL = "https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt"
POWER_PARAMS = {
    "PRECTOTCORR": "precip_mm",
    "T2M": "t2m_c",
    "T2M_MAX": "tmax_c",
    "T2M_MIN": "tmin_c",
    "RH2M": "rh_pct",
    "WS2M": "wind_ms",
    "ALLSKY_SFC_SW_DWN": "radiation_mj",
    "EVPTRNS": "evap_flux_mj",
}
SEASON_CENTER = {"DJF": 1, "JFM": 2, "FMA": 3, "MAM": 4, "AMJ": 5, "MJJ": 6,
                 "JJA": 7, "JAS": 8, "ASO": 9, "SON": 10, "OND": 11, "NDJ": 12}

SOURCE_METADATA = {
    "NASA_POWER": {
        "name": "NASA POWER – Datos meteorológicos mensuales por punto (MERRA-2 / GEOS, precipitación corregida)",
        "institution": "NASA Langley Research Center – Prediction Of Worldwide Energy Resources",
        "url": "https://power.larc.nasa.gov/",
        "license": "Datos abiertos de la NASA, uso libre con cita de la fuente",
    },
    "NOAA_ONI": {
        "name": "Oceanic Niño Index (ONI) – ERSSTv5",
        "institution": "NOAA Climate Prediction Center",
        "url": ONI_URL,
        "license": "Dominio público (Gobierno de EE. UU.)",
    },
}


def fetch_power_point(lat: float, lon: float, start: int, end: int, raw_dir: Path, code: str,
                      timeout: int = 90) -> tuple[pd.DataFrame, dict]:
    params = {"parameters": ",".join(POWER_PARAMS), "community": "AG", "latitude": lat,
              "longitude": lon, "start": start, "end": end, "format": "JSON"}
    r = requests.get(POWER_URL, params=params, timeout=timeout)
    r.raise_for_status()
    payload = r.json()
    raw_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / f"power_{code}.json").write_text(json.dumps(payload), encoding="utf-8")
    df = power_payload_to_df(payload, code)
    meta = {"url": r.url, "grid_elevation_m": payload["geometry"]["coordinates"][2],
            "units": payload.get("parameters", {}),
            "downloaded_at": datetime.now(timezone.utc).isoformat()}
    return df, meta


def power_payload_to_df(payload: dict, code: str) -> pd.DataFrame:
    """Respuesta JSON mensual de NASA POWER (descargada o en caché) → tabla canónica de un punto."""
    fill = payload.get("header", {}).get("fill_value", -999.0)
    pdata = payload["properties"]["parameter"]
    records: dict[str, dict] = {}
    for p, col in POWER_PARAMS.items():
        for key, val in pdata.get(p, {}).items():
            if key.endswith("13"):  # valor anual
                continue
            records.setdefault(key, {})[col] = np.nan if val == fill else val
    df = pd.DataFrame.from_dict(records, orient="index")
    df.index = pd.to_datetime(df.index, format="%Y%m")
    df = df.sort_index().rename_axis("date").reset_index()
    # PRECTOTCORR viene en mm/día (media mensual) → total mensual en mm
    days = df["date"].apply(lambda d: calendar.monthrange(d.year, d.month)[1])
    df["precip_mm"] = (df["precip_mm"] * days).round(2)
    df.insert(0, "station_code", code)
    return df


def fetch_oni(raw_dir: Path, timeout: int = 60) -> pd.DataFrame:
    r = requests.get(ONI_URL, timeout=timeout)
    r.raise_for_status()
    raw_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / "oni.ascii.txt").write_text(r.text, encoding="utf-8")
    return parse_oni(r.text)


def parse_oni(text: str) -> pd.DataFrame:
    rows = []
    for line in text.splitlines()[1:]:
        parts = line.split()
        if len(parts) != 4 or parts[0] not in SEASON_CENTER:
            continue
        rows.append({"date": pd.Timestamp(int(parts[1]), SEASON_CENTER[parts[0]], 1), "oni": float(parts[3])})
    return pd.DataFrame(rows)


def build_public_dataset(stations: list[dict], start: int, end: int, raw_dir: Path,
                         progress=None) -> tuple[pd.DataFrame, dict]:
    frames, provenance = [], {"fuentes": SOURCE_METADATA, "puntos": {}}
    for i, st in enumerate(stations):
        df, meta = fetch_power_point(st["latitude"], st["longitude"], start, end, raw_dir, st["code"])
        frames.append(df)
        provenance["puntos"][st["code"]] = meta
        if progress:
            progress((i + 1) / (len(stations) + 1), f"NASA POWER {st['code']} descargado")
    # Puntos que caen en la misma celda de grilla devuelven series idénticas: se conserva sólo el
    # primero para no duplicar información (inflaría la validación espacial y la estadística).
    kept, excluded = [], {}
    for f in frames:
        code = f["station_code"].iloc[0]
        dup = next((k["station_code"].iloc[0] for k in kept
                    if np.allclose(k["precip_mm"].to_numpy(), f["precip_mm"].to_numpy(), equal_nan=True)
                    and np.allclose(k["t2m_c"].to_numpy(), f["t2m_c"].to_numpy(), equal_nan=True)), None)
        if dup:
            excluded[code] = f"misma celda de grilla que {dup}"
        else:
            kept.append(f)
    provenance["puntos_excluidos"] = excluded
    data = pd.concat(kept, ignore_index=True)
    oni = fetch_oni(raw_dir)
    data = data.merge(oni, on="date", how="left")
    provenance["oni_meses"] = int(oni.shape[0])
    provenance["descargado"] = datetime.now(timezone.utc).isoformat()
    provenance["advertencia"] = ("Los puntos corresponden a celdas de grilla de reanálisis (~0,5°), "
                                 "no a estaciones in situ; la precipitación en celdas costeras puede "
                                 "diferir de la medida en pluviómetros.")
    if progress:
        progress(1.0, "ONI incorporado")
    return data.sort_values(["date", "station_code"]).reset_index(drop=True), provenance
