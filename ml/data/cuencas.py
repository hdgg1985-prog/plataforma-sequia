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


CATEGORIAS = [(10, "Muy bajo"), (20, "Bajo (sequía hidrológica)"), (80, "Normal"), (90, "Alto"), (101, "Muy alto")]


def _percentile(ref: np.ndarray, x: float) -> float:
    """Posición de x en la distribución de referencia del mismo mes (Gringorten), en %."""
    n = len(ref)
    r = np.sum(ref < x) + 0.5 * np.sum(ref == x)
    return float(np.clip((r + 0.5 - 0.44) / (n + 0.12), 0.0, 1.0) * 100)


def water_status(q: pd.DataFrame, ref_years: tuple[int, int] = (1991, 2020), today: pd.Timestamp | None = None) -> dict:
    """Disponibilidad hídrica superficial observada por río: último caudal frente a lo normal del mismo mes.

    Normal = mediana del mes calendario en el periodo de referencia (1991–2020 si cada mes tiene ≥ 10 años; si no,
    todo el registro, marcado como referencia corta). Banda normal = percentiles 20–80. Índice estandarizado de caudal
    (SSI-1) = Φ⁻¹ del percentil. Volumen = caudal × días del mes. Series sin datos en los últimos 12 meses se
    informan como históricas."""
    from scipy.stats import norm
    today = (today or pd.Timestamp.today()).to_period("M").to_timestamp()
    out = []
    series = {}
    for code, (_, rio, sistema) in GAUGES.items():
        g = q[q.station_code == code].dropna(subset=["caudal_m3s"]).set_index("date")["caudal_m3s"].sort_index()
        if g.empty:
            continue
        ref = g[(g.index.year >= ref_years[0]) & (g.index.year <= ref_years[1])]
        corta = ref.groupby(ref.index.month).size().reindex(range(1, 13), fill_value=0).min() < 10
        if corta:
            ref = g
        by_m = {m: ref[ref.index.month == m].to_numpy() for m in range(1, 13)}
        last = g.index.max()
        x = float(g.iloc[-1]); m = last.month
        pct = _percentile(by_m[m], x)
        cat = next(c for lim, c in CATEGORIAS if pct < lim) if pct < 100 else "Muy alto"
        normal = float(np.median(by_m[m]))
        if normal < 0.05 and x < 0.05:      # ríos que se secan en estiaje (p. ej. Virú): no tiene sentido un porcentaje
            cat = "Estiaje: sin caudal (habitual en este mes)"
        days = last.days_in_month
        tri = g[g.index > last - pd.DateOffset(months=3)]
        tri_norm = np.mean([np.median(by_m[t.month]) for t in tri.index])
        edad = (today.year - last.year) * 12 + today.month - last.month
        out.append({"estacion": code, "rio": rio, "abastece": sistema, "ultimo_mes": str(last.date()), "meses_de_atraso": int(edad),
                    "historica": bool(edad > 12), "caudal_m3s": round(x, 2), "normal_m3s": round(normal, 2),
                    "pct_de_lo_normal": round(100 * x / normal, 1) if normal >= 0.05 else None, "percentil": round(pct, 1),
                    "ssi1": round(float(norm.ppf(np.clip(pct / 100, 0.01, 0.99))), 2), "categoria": cat,
                    "volumen_hm3": round(x * days * 86400 / 1e6, 1), "volumen_normal_hm3": round(float(np.median(by_m[m])) * days * 86400 / 1e6, 1),
                    "trimestre_pct_de_lo_normal": round(100 * float(tri.mean()) / tri_norm, 1) if tri_norm >= 0.05 else None,
                    "referencia": "todo el registro (referencia corta)" if corta else f"{ref_years[0]}–{ref_years[1]}"})
        s = g[g.index > last - pd.DateOffset(months=36)]
        series[code] = [{"date": str(t.date()), "caudal_m3s": round(float(v), 2), "normal_m3s": round(float(np.median(by_m[t.month])), 2),
                         "p20_m3s": round(float(np.percentile(by_m[t.month], 20)), 2), "p80_m3s": round(float(np.percentile(by_m[t.month], 80)), 2)}
                        for t, v in s.items()]
    return {"rios": out, "series": series}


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
