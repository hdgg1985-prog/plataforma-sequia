"""Registra (SIN activar) dos datasets que sólo cambian la lluvia del dataset de producción (NASA POWER + ONI, v3):
  B: «CHIRPS + NASA POWER + ONI – La Libertad»       lluvia CHIRPS v2.0 0,05° (caché local)
  T: «PISCOp v3.0 + NASA POWER + ONI – La Libertad»  lluvia PISCOp v3.0 0,1° (datasets/PISCOp.csv), objetivo de la opción D
Mismos 8 puntos, mismo periodo (1981–2024) y mismas demás variables que producción.

  .venv/Scripts/python.exe scripts/evaluacion_piscop/construir_datasets.py
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import pandas as pd
from sqlalchemy import select

from backend.audit import service as audit
from backend.core.database import session_scope
from backend.models.entities import Dataset, User
from backend.services.datasets import load_observations, register_version
from ml.data.stations import STATION_BY_CODE

BASE_VERSION = 3        # NASA POWER + ONI – La Libertad (producción)
RAW = ROOT / "datasets/raw"
PISCO = ROOT / "datasets/PISCOp.csv"


def chirps_at(lat, lon, dates):
    w = json.loads((RAW / "chirps/ventana.json").read_text(encoding="utf-8"))
    a0, _, c0, _, e0, f0 = w["transform"]
    r, c = int((lat - f0) // e0), int((lon - c0) // a0)
    return [float(np.load(RAW / f"chirps/chirps_{d.year}_{d.month:02d}.npy")[r, c]) for d in dates], \
        [round(c0 + (c + 0.5) * a0, 3), round(f0 + (r + 0.5) * e0, 3)]


def main():
    pis = pd.read_csv(PISCO, parse_dates=["month"]).dropna()
    cells = pis[["grid_latitude", "grid_longitude"]].drop_duplicates().to_numpy()
    with session_scope() as db:
        u = db.execute(select(User).where(User.username == "superadmin")).scalar_one()
        for name in ("CHIRPS + NASA POWER + ONI – La Libertad", "PISCOp v3.0 + NASA POWER + ONI – La Libertad"):
            if db.execute(select(Dataset).where(Dataset.name == name)).scalar():
                raise SystemExit(f"Ya existe el dataset «{name}»: no se duplica")
        base = load_observations(db, BASE_VERSION)
        b, t, celdas_b, celdas_t = [], [], {}, {}
        for code, g in base.groupby("station_code"):
            st = STATION_BY_CODE[code]
            g = g.sort_values("date").copy()
            vals, cell = chirps_at(st["latitude"], st["longitude"], g["date"])
            b.append(g.assign(precip_mm=np.round(vals, 2))); celdas_b[code] = cell
            d = np.hypot(cells[:, 0] - st["latitude"], (cells[:, 1] - st["longitude"]) * np.cos(np.radians(st["latitude"])))
            la, lo = cells[int(np.argmin(d))]
            s = pis[(pis.grid_latitude == la) & (pis.grid_longitude == lo)].set_index("month")["precipitation_mm_month"]
            t.append(g.assign(precip_mm=np.round(s.reindex(g["date"]).to_numpy(), 2))); celdas_t[code] = [float(lo), float(la)]
        B, T = pd.concat(b), pd.concat(t)
        common = {"version_base": BASE_VERSION, "variables_no_lluvia": "idénticas a la versión base (NASA POWER) y ONI",
                  "puntos": sorted(base.station_code.unique().tolist()), "uso": "evaluación PISCOp – opciones B y D"}
        dvb = register_version(db, dataset_name="CHIRPS + NASA POWER + ONI – La Libertad", df_raw=B, source_code="CHIRPS_NASA", user_id=u.id,
                               provenance={**common, "lluvia": "CHIRPS v2.0 mensual 0,05°, celda que contiene el punto (caché local)",
                                           "celdas_lon_lat": celdas_b}, notes="Opción B (evaluación PISCOp)", activate=False)
        dvt = register_version(db, dataset_name="PISCOp v3.0 + NASA POWER + ONI – La Libertad", df_raw=T, source_code="PISCOP_NASA",
                               user_id=u.id, provenance={**common, "lluvia": "PISCOp v3.0 mensual 0,1°, celda más cercana",
                                                         "archivo": PISCO.name, "sha256_archivo": hashlib.sha256(PISCO.read_bytes()).hexdigest(),
                                                         "celdas_lon_lat": celdas_t, "cita": "Gutierrez y Lavado-Casimiro (2026), doi:10.6084/m9.figshare.32411886.v2"},
                               notes="Objetivo de la opción D (evaluación PISCOp)", activate=False)
        for dv in (dvb, dvt):
            audit.record(module="datos", operation="importar_evaluacion_piscop", user=u,
                         output_summary={"version_id": dv.id, "filas": dv.n_rows, "activo": False})
        print(f"B: versión {dvb.id} ({dvb.n_rows} filas) · objetivo D: versión {dvt.id} ({dvt.n_rows} filas) · ninguna activada")
        print("Advertencias B:", dvb.quality["validacion"]["warnings"]); print("Advertencias T:", dvt.quality["validacion"]["warnings"])


if __name__ == "__main__":
    main()
