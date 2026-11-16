"""Datos de la opción D (evaluación PISCOp, 2026-11):

* ENTRADA operativa mensual: lluvia CHIRPS v2.0 0,05° (celda que contiene el punto) + demás variables de NASA POWER
  (misma celda y parámetros que el dataset de producción) + ONI de NOAA.
* OBJETIVO (SPI-3 futuro): lluvia PISCOp v3.0 0,1° de SENAMHI (celda más cercana), que se actualiza una vez al año.

Sin ``download`` sólo se usa la caché local (reproduce exactamente las versiones ya registradas).
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ml.data.public_sources import fetch_oni, fetch_power_point, parse_oni, power_payload_to_df

DATASET_ENTRADA = "CHIRPS + NASA POWER + ONI – La Libertad"
DATASET_OBJETIVO = "PISCOp v3.0 + NASA POWER + ONI – La Libertad"
PISCOP_COLS = ["month", "grid_latitude", "grid_longitude", "precipitation_mm_month"]


def _months(start: pd.Timestamp, end: pd.Timestamp) -> list[pd.Timestamp]:
    return list(pd.date_range(start, end, freq="MS"))


def chirps_points(points: list[dict], start: pd.Timestamp, end: pd.Timestamp, raw_dir: Path, download: bool) -> tuple[pd.DataFrame, dict]:
    """Lluvia CHIRPS mensual en la celda de cada punto. Se detiene en el primer mes no disponible (aún no publicado
    o, sin descarga, ausente de la caché): la serie queda continua."""
    from ml.data.public_multi import _chirps_month   # importa rasterio sólo al descargar
    cache = raw_dir / "chirps"
    months, last = [], None
    for t in _months(start, end):
        f = cache / f"chirps_{t.year}_{t.month:02d}.npy"
        if not f.exists():
            if not download:
                break
            try:
                _chirps_month(t.year, t.month, cache)
            except Exception:  # noqa: BLE001 – mes todavía no publicado por el CHC
                break
        months.append(t); last = t
    win = json.loads((cache / "ventana.json").read_text(encoding="utf-8"))
    a0, _, c0, _, e0, f0 = win["transform"]
    idx = {p["code"]: (int((p["latitude"] - f0) // e0), int((p["longitude"] - c0) // a0)) for p in points}
    rows = []
    for t in months:
        a = np.load(cache / f"chirps_{t.year}_{t.month:02d}.npy")
        rows += [{"station_code": c, "date": t, "precip_mm": float(np.round(a[r, k], 2))} for c, (r, k) in idx.items()]
    prov = {"fuente": "CHIRPS v2.0 mensual (Climate Hazards Center, UCSB), CC BY 4.0 – Funk et al. (2015)",
            "metodo": "celda 0,05° que contiene el punto", "ultimo_mes": str(last.date()) if last is not None else None,
            "celdas": {c: {"fila": r, "columna": k} for c, (r, k) in idx.items()}}
    return pd.DataFrame(rows), prov


def nasa_points(points: list[dict], start: int, end: int, raw_dir: Path, download: bool) -> tuple[pd.DataFrame, dict]:
    """Variables NASA POWER (todas menos la lluvia) por punto. Con descarga se guarda en raw/chirps_nasa/nasa
    (no se sobrescribe la caché del dataset de producción); sin descarga se lee esa caché o la de producción."""
    own, prod = raw_dir / "chirps_nasa" / "nasa", raw_dir / "nasa_power"
    frames, meta = [], {}
    for p in points:
        if download:
            df, m = fetch_power_point(p["latitude"], p["longitude"], start, end, own, p["code"])
            meta[p["code"]] = {"url": m["url"], "descargado": m["downloaded_at"]}
        else:
            f = own / f"power_{p['code']}.json"
            f = f if f.exists() else prod / f"power_{p['code']}.json"
            df = power_payload_to_df(json.loads(f.read_text(encoding="utf-8")), p["code"])
            meta[p["code"]] = {"cache": f"{f.parent.name}/{f.name}"}
        frames.append(df.drop(columns=["precip_mm"]))
    return pd.concat(frames, ignore_index=True), {"fuente": "NASA POWER (MERRA-2/CERES), comunidad AG", "puntos": meta}


def oni_table(raw_dir: Path, download: bool) -> pd.DataFrame:
    if download:
        return fetch_oni(raw_dir / "chirps_nasa")
    f = raw_dir / "chirps_nasa" / "oni.ascii.txt"
    f = f if f.exists() else raw_dir / "nasa_power" / "oni.ascii.txt"
    return parse_oni(f.read_text(encoding="utf-8"))


def build_chirps_nasa(points: list[dict], start: str, end: str, raw_dir: Path, download: bool = False) -> tuple[pd.DataFrame, dict]:
    """Tabla canónica de ENTRADA de la opción D. ``end`` = último mes deseado (AAAA-MM); se corta en el último mes
    con lluvia CHIRPS. Las variables NASA POWER faltantes en meses recientes quedan vacías (el modelo las imputa)."""
    t0, t1 = pd.Timestamp(start), pd.Timestamp(end)
    ch, p_ch = chirps_points(points, t0, t1, raw_dir, download)
    if ch.empty:
        raise ValueError("No hay meses CHIRPS disponibles en el rango pedido")
    na, p_na = nasa_points(points, t0.year, int(ch["date"].max().year), raw_dir, download)
    df = ch.merge(na, on=["station_code", "date"], how="left").merge(oni_table(raw_dir, download), on="date", how="left")
    prov = {"lluvia": p_ch, "meteorologia": p_na, "oni": "NOAA CPC oni.ascii.txt", "descarga": download,
            "generado": datetime.now(timezone.utc).isoformat()}
    return df.sort_values(["date", "station_code"]).reset_index(drop=True), prov


def piscop_points(points: list[dict], csv_path: Path) -> tuple[pd.DataFrame, dict]:
    """Lluvia PISCOp mensual (celda 0,1° más cercana) desde el CSV de grilla (month, grid_latitude, grid_longitude,
    precipitation_mm_month), p. ej. el recorte de PISCOp_m.nc. Valida columnas y que cada punto tenga celda con datos."""
    raw = csv_path.read_bytes()
    pis = pd.read_csv(csv_path, parse_dates=["month"])
    missing = [c for c in PISCOP_COLS if c not in pis.columns]
    if missing:
        raise ValueError(f"Al CSV de PISCOp le faltan columnas: {', '.join(missing)}")
    pis = pis.dropna(subset=["precipitation_mm_month"])
    if (pis["precipitation_mm_month"] < 0).any():
        raise ValueError("PISCOp contiene lluvias negativas")
    cells = pis[["grid_latitude", "grid_longitude"]].drop_duplicates().to_numpy()
    out, used = [], {}
    for p in points:
        d = np.hypot(cells[:, 0] - p["latitude"], (cells[:, 1] - p["longitude"]) * np.cos(np.radians(p["latitude"])))
        i = int(np.argmin(d))
        if d[i] > 0.1:   # ~11 km: el punto queda fuera del recorte
            raise ValueError(f"El punto {p['code']} no tiene celda PISCOp cercana (¿recorte distinto?)")
        la, lo = cells[i]
        s = pis[(pis.grid_latitude == la) & (pis.grid_longitude == lo)]
        out.append(pd.DataFrame({"station_code": p["code"], "date": s["month"].to_numpy(), "precip_mm": s["precipitation_mm_month"].round(2).to_numpy()}))
        used[p["code"]] = [float(lo), float(la)]
    df = pd.concat(out, ignore_index=True)
    prov = {"lluvia": "PISCOp v3.0 mensual 0,1°, celda más cercana", "archivo": csv_path.name,
            "sha256_archivo": hashlib.sha256(raw).hexdigest(), "celdas_lon_lat": used, "ultimo_mes": str(df["date"].max().date()),
            "cita": "Gutierrez y Lavado-Casimiro (2026), doi:10.6084/m9.figshare.32411886.v2", "licencia": "GPL 3.0+"}
    return df, prov
