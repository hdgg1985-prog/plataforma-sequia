"""Gestión de datasets: importación, validación, versionado, procedencia y ETL."""
from __future__ import annotations

import hashlib
import io
import re
import uuid
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import HTTPException
from sqlalchemy import delete, func, insert, select, update
from sqlalchemy.orm import Session

from backend.core.config import get_settings
from backend.models.entities import DataSource, Dataset, DatasetVersion, Observation, Station
from ml.data.schema import CANONICAL, clean, coerce, validate
from ml.data.stations import STATIONS

ALLOWED_EXT = {".csv", ".xlsx", ".xls"}

SOURCES = {
    "SEMILLA": {"name": "Datos semilla sintéticos reproducibles (semilla 42)", "institution": "Generado por la plataforma",
                "url": None, "license": "No aplica – datos SINTÉTICOS, no representan observaciones reales", "kind": "SINTETICO",
                "description": "Generador estocástico con estacionalidad, persistencia y efecto ENSO simplificados."},
    "NASA_POWER": {"name": "NASA POWER + NOAA ONI", "institution": "NASA Langley Research Center; NOAA Climate Prediction Center",
                   "url": "https://power.larc.nasa.gov/", "license": "Datos abiertos NASA (cita requerida); ONI dominio público",
                   "kind": "PUBLICO", "description": "Precipitación corregida, temperatura, humedad, viento y radiación mensuales por celda de grilla; índice ONI."},
    "CHIRPS_ERA5": {"name": "CHIRPS v2.0 + ERA5 + NOAA ONI", "institution": "Climate Hazards Center (UCSB); ECMWF/Copernicus C3S vía Open-Meteo; NOAA CPC",
                    "url": "https://www.chc.ucsb.edu/data/chirps", "license": "CC BY 4.0 (CHIRPS, ERA5/Open-Meteo); ONI dominio público",
                    "kind": "PUBLICO", "description": "Precipitación mensual CHIRPS 0,05° (satélite + pluviómetros); temperatura, humedad, viento, radiación y ET0 de ERA5 0,25°; ONI."},
    "ERA5": {"name": "ERA5 (Open-Meteo) + NOAA ONI", "institution": "ECMWF/Copernicus C3S vía Open-Meteo; NOAA CPC",
             "url": "https://open-meteo.com/en/docs/historical-weather-api", "license": "CC BY 4.0; ONI dominio público",
             "kind": "PUBLICO", "description": "Todas las variables de ERA5 0,25° agregadas de diario a mensual; ONI. Para análisis de sensibilidad."},
    "CHIRPS_NASA": {"name": "CHIRPS v2.0 (lluvia) + NASA POWER (meteorología) + NOAA ONI",
                    "institution": "Climate Hazards Center (UCSB); NASA Langley Research Center; NOAA CPC",
                    "url": "https://www.chc.ucsb.edu/data/chirps", "license": "CC BY 4.0 (CHIRPS); datos abiertos NASA; ONI dominio público",
                    "kind": "PUBLICO", "description": "Precipitación mensual CHIRPS 0,05° (celda del punto); demás variables de NASA POWER; ONI."},
    "PISCOP_NASA": {"name": "PISCOp v3.0 (lluvia) + NASA POWER (meteorología) + NOAA ONI",
                    "institution": "SENAMHI (Gutierrez y Lavado-Casimiro, 2026); NASA Langley Research Center; NOAA CPC",
                    "url": "https://doi.org/10.6084/m9.figshare.32411886", "license": "GPL 3.0+ (PISCOp, Figshare); datos abiertos NASA; ONI dominio público",
                    "kind": "PUBLICO", "description": "Precipitación mensual PISCOp v3.0 0,1° (celda del punto); demás variables de NASA POWER; ONI."},
    "USUARIO": {"name": "Archivo cargado por el usuario", "institution": "Usuario de la plataforma", "url": None,
                "license": "Según el proveedor del archivo", "kind": "USUARIO", "description": "CSV/Excel con el esquema canónico."},
    "SENAMHI": {"name": "SENAMHI – Datos hidrometeorológicos de estaciones", "institution": "Servicio Nacional de Meteorología e Hidrología del Perú",
                "url": "https://www.senamhi.gob.pe/?p=descarga-datos-hidrometeorologicos", "license": "Según términos de uso de SENAMHI",
                "kind": "PUBLICO", "description": "Series diarias agregadas a mensuales por la plataforma."},
}


def ensure_reference_data(db: Session) -> None:
    for code, meta in SOURCES.items():
        if not db.execute(select(DataSource).where(DataSource.code == code)).scalar():
            db.add(DataSource(code=code, **meta))
    for st in STATIONS:
        if not db.execute(select(Station).where(Station.code == st["code"])).scalar():
            db.add(Station(**st))
    db.commit()


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def safe_filename(name: str) -> str:
    base = Path(name).name
    return re.sub(r"[^A-Za-z0-9._-]", "_", base)[:80]


def read_upload(filename: str, content: bytes) -> pd.DataFrame:
    s = get_settings()
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXT:
        raise HTTPException(400, f"Extensión no permitida ({ext}). Use CSV o Excel")
    if len(content) > s.max_upload_mb * 1024 * 1024:
        raise HTTPException(413, f"Archivo mayor a {s.max_upload_mb} MB")
    try:
        if ext == ".csv":
            text = content.decode("utf-8-sig", errors="strict")
            sep = ";" if text.count(";") > text.count(",") else ","
            return pd.read_csv(io.StringIO(text), sep=sep)
        return pd.read_excel(io.BytesIO(content), engine="openpyxl")
    except UnicodeDecodeError as e:
        raise HTTPException(400, "El CSV debe estar codificado en UTF-8") from e
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, "No se pudo leer el archivo: formato inválido") from e


def register_version(db: Session, *, dataset_name: str, df_raw: pd.DataFrame, source_code: str, user_id: int | None,
                     provenance: dict | None = None, notes: str | None = None, description: str | None = None,
                     activate: bool = False) -> DatasetVersion:
    s = get_settings()
    ensure_reference_data(db)
    known = set(db.execute(select(Station.code)).scalars())
    df = coerce(df_raw)
    report = validate(df, known_stations=known)
    if not report.ok:
        raise HTTPException(422, {"mensaje": "El dataset no supera la validación de esquema", "errores": report.errors,
                                  "advertencias": report.warnings})
    cleaned, etl_log = clean(df)
    source = db.execute(select(DataSource).where(DataSource.code == source_code)).scalar_one()
    ds = db.execute(select(Dataset).where(Dataset.name == dataset_name)).scalar()
    if ds is None:
        ds = Dataset(name=dataset_name, description=description or source.description, source_id=source.id,
                     is_synthetic=source.kind == "SINTETICO", created_by=user_id)
        db.add(ds)
        db.flush()
    version = (db.execute(select(func.max(DatasetVersion.version)).where(DatasetVersion.dataset_id == ds.id)).scalar() or 0) + 1
    folder = s.datasets_dir / ("synthetic" if ds.is_synthetic else "processed")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{safe_filename(dataset_name)}_v{version}.csv"
    payload = cleaned.to_csv(index=False, date_format="%Y-%m-%d").encode("utf-8")
    path.write_bytes(payload)
    dv = DatasetVersion(
        dataset_id=ds.id, version=version, file_path=str(path), sha256=_sha256_bytes(payload), n_rows=len(cleaned),
        n_cols=cleaned.shape[1], schema_info={"columnas": list(cleaned.columns)},
        quality={"validacion": report.to_dict(), "etl": etl_log}, provenance=provenance or {},
        date_start=cleaned["date"].min().date(), date_end=cleaned["date"].max().date(), notes=notes, created_by=user_id,
    )
    db.add(dv)
    db.flush()
    st_ids = dict(db.execute(select(Station.code, Station.id)).all())
    recs = []
    cols = {"precip_mm": "precip_mm", "t2m_c": "t2m_c", "tmax_c": "tmax_c", "tmin_c": "tmin_c", "rh_pct": "rh_pct",
            "wind_ms": "wind_ms", "radiation_mj": "radiation_mj", "evap_flux_mj": "evap_flux_mj", "oni": "oni"}
    for r in cleaned.itertuples(index=False):
        rec = {"dataset_version_id": dv.id, "station_id": st_ids[r.station_code], "obs_date": r.date.date()}
        for c in cols:
            v = getattr(r, c, np.nan)
            rec[c] = None if v is None or (isinstance(v, float) and np.isnan(v)) else float(v)
        recs.append(rec)
    for i in range(0, len(recs), 2000):
        db.execute(insert(Observation), recs[i:i + 2000])
    if activate:
        set_active(db, ds.id, commit=False)
    db.commit()
    db.refresh(dv)
    return dv


def set_active(db: Session, dataset_id: int, commit: bool = True) -> None:
    db.execute(update(Dataset).values(is_active=False))
    db.execute(update(Dataset).where(Dataset.id == dataset_id).values(is_active=True))
    if commit:
        db.commit()


SYNTHETIC_BLOCKED = "Los datos semilla SINTÉTICOS están deshabilitados: la plataforma opera sólo con datos reales (ALLOW_SYNTHETIC=0)"


def synthetic_allowed() -> bool:
    from backend.core.config import get_settings
    return get_settings().allow_synthetic


def latest_version_of(db: Session, dataset_version_id: int) -> DatasetVersion | None:
    """Última versión del MISMO dataset al que pertenece ``dataset_version_id`` (p. ej. tras agregar meses nuevos)."""
    dv = db.get(DatasetVersion, dataset_version_id)
    if dv is None:
        return None
    return db.execute(select(DatasetVersion).where(DatasetVersion.dataset_id == dv.dataset_id)
                      .order_by(DatasetVersion.version.desc())).scalars().first()


def active_version(db: Session) -> DatasetVersion | None:
    ds = db.execute(select(Dataset).where(Dataset.is_active.is_(True))).scalar()
    if ds is None or not ds.versions:
        return None
    return ds.versions[-1]


def load_observations(db: Session, version_id: int, station: str | None = None, start: date | None = None,
                      end: date | None = None) -> pd.DataFrame:
    q = (select(Station.code.label("station_code"), Observation.obs_date.label("date"), Observation.precip_mm, Observation.t2m_c,
                Observation.tmax_c, Observation.tmin_c, Observation.rh_pct, Observation.wind_ms, Observation.radiation_mj,
                Observation.evap_flux_mj, Observation.oni)
         .join(Station, Station.id == Observation.station_id)
         .where(Observation.dataset_version_id == version_id))
    if station:
        q = q.where(Station.code == station)
    if start:
        q = q.where(Observation.obs_date >= start)
    if end:
        q = q.where(Observation.obs_date <= end)
    rows = db.execute(q.order_by(Observation.obs_date, Station.code)).mappings().all()
    df = pd.DataFrame(rows, columns=CANONICAL)
    if len(df):
        df["date"] = pd.to_datetime(df["date"])
        for c in CANONICAL[2:]:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def delete_version(db: Session, version_id: int) -> None:
    dv = db.get(DatasetVersion, version_id)
    if dv is None:
        raise HTTPException(404, "Versión no encontrada")
    db.execute(delete(Observation).where(Observation.dataset_version_id == version_id))
    db.delete(dv)
    db.commit()


def new_batch_id() -> str:
    return uuid.uuid4().hex[:12]
