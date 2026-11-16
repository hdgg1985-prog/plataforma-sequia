"""Disponibilidad hídrica superficial: cuencas aforadas, lluvia media de cuenca (CHIRPS) y caudal observado (ANA).

* Cuencas: contornos aguas arriba de cada estación hidrométrica (Global Watersheds / MERIT-Hydro) guardados en
  ``datasets/raw/validacion/cuencas/cuenca_<CODIGO>.geojson``.
* Lluvia: CHIRPS v2.0 mensual 0,05° en una ventana que cubre las 4 cuencas (caché ``datasets/raw/chirps_cuencas``);
  la media de cuenca es el promedio de los píxeles cuyo centro cae dentro del contorno.
* Caudal: serie mensual de ANA registrada en la plataforma (HydroDataset «ANA – caudal observado mensual…»).
"""
from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from ml.data.public_multi import CHIRPS_COG, UA

BBOX_CUENCAS = (-79.2, -10.3, -77.1, -6.7)          # oeste, sur, este, norte
CACHE = "chirps_cuencas"
# estación ANA → (archivo de cuenca, nombre del río, sistema que abastece)
GAUGES = {
    "A_CONDORCERRO": ("CONDORCERRO_54", "Santa (Condorcerro)", "Proyecto Especial Chavimochic"),
    "A_YONANGORE": ("YONAN_GORE_36", "Jequetepeque (Yonán)", "Reservorio Gallito Ciego"),
    "A_HUACAPONGO": ("HUACAPONGO_22", "Virú (Huacapongo)", "Valle de Virú"),
    "A_SALINAR": ("SALINAR_5", "Chicama (Salinar)", "Valle Chicama"),
}


def chirps_month(y: int, m: int, raw_dir: Path, download: bool) -> Path | None:
    """Ventana CHIRPS de un mes (caché .npy). Sin descarga devuelve None si no está en caché."""
    cache = raw_dir / CACHE
    out = cache / f"chirps_{y}_{m:02d}.npy"
    if out.exists():
        return out
    if not download:
        return None
    cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("GDAL_HTTP_USERAGENT", UA["User-Agent"])
    os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
    import rasterio
    from rasterio.windows import from_bounds
    url = "/vsicurl/" + CHIRPS_COG.format(y=y, m=m)
    for i in range(3):
        try:
            with rasterio.open(url) as src:
                w = from_bounds(*BBOX_CUENCAS, src.transform).round_offsets().round_lengths()
                a = src.read(1, window=w).astype("float32"); t = src.window_transform(w)
            break
        except Exception:  # noqa: BLE001 – mes aún no publicado o error de red
            if i == 2:
                return None
            time.sleep(5 * (i + 1))
    a[a < 0] = np.nan
    tmp = out.with_suffix(".tmp.npy"); np.save(tmp, a); tmp.replace(out)
    meta = cache / "ventana.json"
    if not meta.exists():
        meta.write_text(json.dumps({"transform": list(t)[:6], "shape": list(a.shape), "bbox": BBOX_CUENCAS, "crs": "EPSG:4326"}), encoding="utf-8")
    return out


def update_chirps(raw_dir: Path, start: str, end: str, download: bool, workers: int = 8) -> list[pd.Timestamp]:
    """Asegura la ventana CHIRPS de cada mes del rango; devuelve los meses disponibles (serie continua desde start)."""
    months = list(pd.date_range(start, end, freq="MS"))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(lambda t: chirps_month(t.year, t.month, raw_dir, download), months))
    ok = []
    for t, r in zip(months, res):
        if r is None:
            break
        ok.append(t)
    return ok


def basin_polygon(code: str, raw_dir: Path) -> tuple[np.ndarray, float]:
    g = json.loads((raw_dir / "validacion" / "cuencas" / f"cuenca_{GAUGES[code][0]}.geojson").read_text(encoding="utf-8"))
    f = g["features"][0]
    return np.array(f["geometry"]["coordinates"][0]), float(str(f["properties"]["area_km2"]).replace(",", ""))


def basin_rain(raw_dir: Path, months: list[pd.Timestamp], codes: list[str] | None = None) -> pd.DataFrame:
    """Lluvia media mensual de cada cuenca (mm) con la ventana CHIRPS en caché."""
    from matplotlib.path import Path as MPath
    w = json.loads((raw_dir / CACHE / "ventana.json").read_text(encoding="utf-8"))
    a0, _, c0, _, e0, f0 = w["transform"]; H, W = w["shape"]
    lon = c0 + (np.arange(W) + 0.5) * a0; lat = f0 + (np.arange(H) + 0.5) * e0
    LON, LAT = np.meshgrid(lon, lat)
    masks = {c: MPath(basin_polygon(c, raw_dir)[0]).contains_points(np.c_[LON.ravel(), LAT.ravel()]).reshape(H, W) for c in (codes or GAUGES)}
    rows = []
    for t in months:
        arr = np.load(raw_dir / CACHE / f"chirps_{t.year}_{t.month:02d}.npy")
        rows += [{"station_code": c, "date": t, "lluvia_cuenca_mm": float(np.nanmean(arr[m]))} for c, m in masks.items()]
    return pd.DataFrame(rows)


def observed_flow(db) -> tuple[pd.DataFrame, object]:
    """Caudal mensual observado (m³/s) de la serie ANA registrada en la plataforma."""
    from sqlalchemy import select
    from backend.core.config import get_settings
    from backend.models.entities import HydroDataset
    h = db.execute(select(HydroDataset).where(HydroDataset.organization.like("Autoridad Nacional del Agua%"))
                   .order_by(HydroDataset.id.desc())).scalars().first()
    if h is None:
        raise ValueError("No hay serie de caudal observado de ANA registrada (cli.py importar-ana)")
    p = Path(h.file_path)
    q = pd.read_csv(p if p.is_absolute() else get_settings().datasets_dir / p, parse_dates=["date"])
    return q, h
