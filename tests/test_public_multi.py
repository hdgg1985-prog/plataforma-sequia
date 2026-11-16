"""Importador multifuente (CHIRPS, ERA5, GloFAS, índices NOAA) sin red: usa la caché cruda."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ml.data import public_multi as PM
from ml.data.schema import coerce, validate
from ml.data.stations import STATIONS


def test_parsers_indices():
    nino = " YR   MON  NINO1+2  ANOM   NINO3    ANOM\n1982   1   24.10   0.50   25.0  0.1\n1982   2   26.00   1.20   25.5  0.2\n"
    soi = ("SOI\n YEAR   JAN   FEB   MAR   APR   MAY   JUN   JUL   AUG   SEP   OCT   NOV   DEC\n"
           " 1982   1.0  -0.5   0.2   0.3   0.1   0.0  -1.0  -2.0  -1.5  -1.1  -2.2-999.9\n"
           " YEAR   JAN   FEB   MAR   APR   MAY   JUN   JUL   AUG   SEP   OCT   NOV   DEC\n 1982   9.9   9.9   9.9   9.9   9.9   9.9   9.9   9.9   9.9   9.9   9.9   9.9\n")
    pdo = "ERSST PDO Index:\nYear  Jan  Feb  Mar  Apr  May  Jun  Jul  Aug  Sep  Oct  Nov  Dec\n1982 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0 1.1 99.99\n"
    n = PM.parse_nino12(nino)
    assert list(n["nino12_anom"]) == [0.5, 1.2] and n["date"].iloc[1] == pd.Timestamp(1982, 2, 1)
    s = PM.parse_soi(soi)
    assert len(s) == 11 and s["soi"].max() < 9                    # sólo el primer bloque; -999.9 = faltante
    p = PM.parse_pdo(pdo)
    assert len(p) == 11 and p["pdo"].iloc[-1] == 1.1              # 99.99 = faltante


def test_chirps_desde_cache(tmp_path):
    cache = tmp_path / "chirps"
    cache.mkdir()
    a = np.arange(54 * 64, dtype="float32").reshape(54, 64)
    a[0, 0] = np.nan
    for m in range(1, 13):
        np.save(cache / f"chirps_2000_{m:02d}.npy", a + m)
    (cache / "ventana.json").write_text(json.dumps({"transform": [0.05, 0, -80.0, 0, -0.05, -6.8], "shape": [54, 64]}))
    df, prov = PM.fetch_chirps(STATIONS, 2000, 2000, tmp_path)
    assert len(df) == 12 * len(STATIONS) and df["precip_mm"].notna().all()
    tru = prov["celdas"]["TRU"]                                     # lat −8,11 → fila 26; lon −79,03 → col 19
    assert (tru["fila"], tru["columna"]) == (26, 19)
    assert df.query("station_code == 'TRU'")["precip_mm"].iloc[0] == a[26, 19] + 1


def _era5_cache(tmp_path, code, days):
    d = pd.date_range("2000-01-01", periods=days, freq="D")
    payload = {"latitude": -8.0, "longitude": -79.0, "elevation": 30, "_url": "x", "_descargado": "hoy",
               "daily": {"time": [str(x.date()) for x in d], "precipitation_sum": [1.0] * days, "temperature_2m_mean": [20.0] * days,
                         "temperature_2m_max": [25.0] * days, "temperature_2m_min": [15.0] * days,
                         "relative_humidity_2m_mean": [80.0] * days, "wind_speed_10m_mean": [3.0] * days,
                         "shortwave_radiation_sum": [20.0] * days, "et0_fao_evapotranspiration": [4.0] * days}}
    (tmp_path / "era5").mkdir(exist_ok=True)
    (tmp_path / "era5" / f"era5_{code}_2000_2000.json").write_text(json.dumps(payload))


def test_era5_mensual_y_viento_a_2m(tmp_path):
    _era5_cache(tmp_path, "TRU", 45)                               # enero completo + febrero incompleto
    df, meta = PM.fetch_era5_point({"code": "TRU", "latitude": -8.1, "longitude": -79.0}, 2000, 2000, tmp_path)
    ene, feb = df.iloc[0], df.iloc[1]
    assert ene["precip_mm"] == 31.0 and np.isnan(feb["precip_mm"])  # mes incompleto → faltante, no se extrapola
    assert abs(ene["wind_ms"] - 3.0 * 0.748) < 0.01                 # FAO-56: u2 ≈ 0,748·u10
    assert ene["et0_mm"] == 124.0 and meta["celda"] == [-8.0, -79.0]


def test_dataset_canonico_valida(tmp_path):
    _era5_cache(tmp_path, "TRU", 366)
    era5, _ = PM.fetch_era5_point({"code": "TRU", "latitude": -8.1, "longitude": -79.0}, 2000, 2000, tmp_path)
    met = era5.drop(columns=["precip_mm"])
    met["evap_flux_mj"] = met.pop("et0_mm") / met["date"].dt.days_in_month * 2.45
    df = pd.DataFrame({"station_code": "TRU", "date": met["date"], "precip_mm": 10.0}).merge(met, on=["station_code", "date"])
    df["oni"] = 0.5
    rep = validate(coerce(df), {s["code"] for s in STATIONS})
    assert rep.ok and not rep.out_of_range
    assert abs(df["evap_flux_mj"].iloc[0] - 4.0 * 2.45) < 1e-6      # ET0 4 mm/día → 9,8 MJ/m²/día


def test_glofas_media_mensual(tmp_path):
    (tmp_path / "glofas").mkdir()
    d = pd.date_range("1990-01-01", "1990-04-30", freq="D")
    # enero sin datos (como GloFAS antes de 1997) → se recorta; marzo con 18 días válidos → faltante intermedio
    q = [None] * 31 + [10.0] * 28 + [None] * 13 + [20.0] * 18 + [30.0] * 30
    payload = {"latitude": -8.1, "longitude": -79.0, "_url": "x", "_descargado": "hoy",
               "daily": {"time": [str(x.date()) for x in d], "river_discharge": q}}
    (tmp_path / "glofas" / "glofas_QMOC_1990_1990.json").write_text(json.dumps(payload))
    df, prov = PM.fetch_glofas([{"code": "QMOC", "name": "Moche", "latitude": -8.1, "longitude": -79.0}], 1990, 1990, tmp_path)
    assert df["date"].iloc[0] == pd.Timestamp(1990, 2, 1) and len(df) == 3
    assert df["caudal_m3s"].iloc[0] == 10.0 and np.isnan(df["caudal_m3s"].iloc[1]) and df["caudal_m3s"].iloc[2] == 30.0
    assert "SIMULADO" in prov["advertencia"]
