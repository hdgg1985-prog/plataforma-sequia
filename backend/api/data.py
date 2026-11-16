"""Datasets, estaciones, ETL de fuentes públicas y EDA."""
from __future__ import annotations

import io
from datetime import date, datetime, timezone

import pandas as pd
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import StreamingResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.audit import service as audit
from backend.core.config import get_settings
from backend.core.database import get_db, session_scope
from backend.models.entities import Dataset, DatasetVersion, Job, Station, User
from backend.schemas.schemas import PublicImportIn
from backend.security.deps import Principal, require
from backend.services import datasets as svc
from backend.services.mlops import _executor, notify
from ml.data.public_sources import build_public_dataset
from ml.data.schema import DICTIONARY
from ml.data.senamhi import daily_to_monthly, read_senamhi
from ml.data.stations import STATIONS
from ml.data.synthetic import generate
from ml.eda.eda import run_eda

router = APIRouter(tags=["Datos y EDA"])


def _cid(r: Request):
    return getattr(r.state, "correlation_id", None)


def _ds_out(d: Dataset) -> dict:
    return {"id": d.id, "name": d.name, "description": d.description, "is_synthetic": d.is_synthetic, "is_active": d.is_active,
            "source": {"code": d.source.code, "name": d.source.name, "institution": d.source.institution, "url": d.source.url,
                       "license": d.source.license, "kind": d.source.kind},
            "created_at": d.created_at,
            "versions": [{"id": v.id, "version": v.version, "n_rows": v.n_rows, "n_cols": v.n_cols, "sha256": v.sha256,
                          "date_start": v.date_start, "date_end": v.date_end, "created_at": v.created_at, "notes": v.notes,
                          "quality": v.quality, "provenance": v.provenance} for v in d.versions]}


@router.get("/stations")
def stations(p: Principal = Depends(require("dashboard:ver")), db: Session = Depends(get_db)):
    svc.ensure_reference_data(db)
    return [{"code": s.code, "name": s.name, "basin": s.basin, "province": s.province, "latitude": s.latitude,
             "longitude": s.longitude, "elevation_m": s.elevation_m, "region_type": s.region_type}
            for s in db.execute(select(Station).order_by(Station.code)).scalars()]


@router.get("/data-dictionary")
def dictionary(p: Principal = Depends(require("datos:ver"))):
    return DICTIONARY


@router.get("/datasets")
def list_datasets(p: Principal = Depends(require("datos:ver")), db: Session = Depends(get_db)):
    from backend.services.datasets import synthetic_allowed
    ok = synthetic_allowed()
    return [_ds_out(d) | {"ejecutable": ok or not d.is_synthetic} for d in db.execute(select(Dataset).order_by(Dataset.id)).scalars()]


@router.get("/datasets/seed/status")
def seed_status(p: Principal = Depends(require("datos:ver"))):
    """Los datos semilla SINTÉTICOS se muestran pero sólo se pueden cargar o usar con ALLOW_SYNTHETIC=1 (pruebas)."""
    from backend.services.datasets import SYNTHETIC_BLOCKED, synthetic_allowed
    return {"habilitado": synthetic_allowed(), "mensaje": None if synthetic_allowed() else SYNTHETIC_BLOCKED}


@router.post("/datasets/seed", status_code=201)
def load_seed(request: Request, activate: bool = True, p: Principal = Depends(require("datos:crear")), db: Session = Depends(get_db)):
    from backend.services.datasets import SYNTHETIC_BLOCKED, synthetic_allowed
    if not synthetic_allowed():
        raise HTTPException(403, SYNTHETIC_BLOCKED)
    df = generate(seed=get_settings().random_seed)
    dv = svc.register_version(db, dataset_name="Semilla sintética La Libertad", df_raw=df, source_code="SEMILLA", user_id=p.user.id,
                              provenance={"generador": "ml.data.synthetic.generate", "semilla": get_settings().random_seed,
                                          "advertencia": "DATOS SINTÉTICOS – no representan observaciones reales"},
                              notes="Datos semilla reproducibles para pruebas", activate=activate)
    audit.record(module="datos", operation="cargar_semilla", user=p.user, correlation_id=_cid(request),
                 output_summary={"version_id": dv.id, "filas": dv.n_rows})
    return {"version_id": dv.id, "n_rows": dv.n_rows, "quality": dv.quality}


@router.post("/datasets/import-public", status_code=202)
def import_public(body: PublicImportIn, request: Request, p: Principal = Depends(require("datos:crear")), db: Session = Depends(get_db)):
    if body.end_year < body.start_year:
        raise HTTPException(422, "Año final menor que el inicial")
    job = Job(kind="importacion_publica", status="PENDIENTE", user_id=p.user.id, message="En cola")
    db.add(job)
    db.commit()
    cid, uid = _cid(request), p.user.id
    _executor.submit(_import_job, job.id, body.start_year, body.end_year, body.activate, uid, cid)
    audit.record(module="datos", operation="importar_publico_solicitado", user=p.user, correlation_id=cid, input_summary=body.model_dump())
    return {"job_id": job.id}


def _import_job(job_id, start, end, activate, user_id, cid):
    s = get_settings()

    def prog(f, m):
        with session_scope() as d:
            j = d.get(Job, job_id)
            j.status, j.progress, j.message = "EJECUTANDO", round(f * 0.8, 3), m

    try:
        df, prov = build_public_dataset(STATIONS, start, end, s.datasets_dir / "raw" / "nasa_power", prog)
        with session_scope() as d:
            dv = svc.register_version(d, dataset_name="NASA POWER + ONI – La Libertad", df_raw=df, source_code="NASA_POWER",
                                      user_id=user_id, provenance=prov, notes=f"Descarga {start}–{end}", activate=activate)
            j = d.get(Job, job_id)
            j.status, j.progress, j.ref_id, j.finished_at = "FINALIZADO", 1.0, dv.id, datetime.now(timezone.utc)
            j.message = f"Versión {dv.version} registrada ({dv.n_rows} filas)"
            notify(d, "info", "Dataset público importado", j.message, user_id)
            user = d.get(User, user_id)
            vid, n = dv.id, dv.n_rows
        audit.record(module="datos", operation="importar_publico", user=user, correlation_id=cid, output_summary={"version_id": vid, "filas": n})
    except Exception as e:  # noqa: BLE001
        msg = e.detail if isinstance(e, HTTPException) else f"{type(e).__name__}: {e}"
        with session_scope() as d:
            j = d.get(Job, job_id)
            j.status, j.message, j.finished_at = "ERROR", str(msg)[:1000], datetime.now(timezone.utc)
            user = d.get(User, user_id)
        audit.record(module="datos", operation="importar_publico", status="ERROR", user=user, correlation_id=cid, result=str(msg)[:1000])


@router.post("/datasets/upload", status_code=201)
async def upload(request: Request, file: UploadFile = File(...), dataset_name: str = Form(..., min_length=3, max_length=160),
                 fmt: str = Form("canonico"), station_code: str | None = Form(None), activate: bool = Form(False),
                 p: Principal = Depends(require("datos:crear")), db: Session = Depends(get_db)):
    content = await file.read()
    if fmt == "senamhi":
        if not station_code:
            raise HTTPException(422, "Indique el código de estación para archivos SENAMHI")
        if len(content) > get_settings().max_upload_mb * 1024 * 1024:
            raise HTTPException(413, f"Archivo mayor a {get_settings().max_upload_mb} MB")
        try:
            df = daily_to_monthly(read_senamhi(file.filename or "archivo.txt", content), station_code)
        except ValueError as e:
            raise HTTPException(422, str(e)) from e
        except Exception as e:  # noqa: BLE001
            raise HTTPException(400, "No se pudo leer el archivo SENAMHI: formato inválido") from e
        source = "SENAMHI"
    else:
        df = svc.read_upload(file.filename or "archivo.csv", content)
        source = "USUARIO"
    raw_dir = get_settings().datasets_dir / "raw" / "uploads"
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_path = raw_dir / f"{svc.new_batch_id()}_{svc.safe_filename(file.filename or 'archivo')}"
    raw_path.write_bytes(content)
    dv = svc.register_version(db, dataset_name=dataset_name, df_raw=df, source_code=source, user_id=p.user.id,
                              provenance={"archivo_original": raw_path.name, "formato": fmt, "bytes": len(content)}, activate=activate)
    audit.record(module="datos", operation="importar_archivo", user=p.user, correlation_id=_cid(request),
                 input_summary={"archivo": file.filename, "formato": fmt, "bytes": len(content)}, output_summary={"version_id": dv.id, "filas": dv.n_rows})
    return {"version_id": dv.id, "n_rows": dv.n_rows, "quality": dv.quality}


@router.post("/datasets/validate")
async def validate_only(file: UploadFile = File(...), p: Principal = Depends(require("datos:ver")), db: Session = Depends(get_db)):
    from ml.data.schema import coerce, validate
    df = svc.read_upload(file.filename or "x.csv", await file.read())
    known = set(db.execute(select(Station.code)).scalars())
    return validate(coerce(df), known).to_dict()


@router.post("/datasets/{dataset_id}/activate")
def activate(dataset_id: int, request: Request, p: Principal = Depends(require("datos:editar")), db: Session = Depends(get_db)):
    d = db.get(Dataset, dataset_id)
    if d is None:
        raise HTTPException(404, "Dataset no encontrado")
    if d.is_synthetic and not svc.synthetic_allowed():
        raise HTTPException(409, svc.SYNTHETIC_BLOCKED)
    svc.set_active(db, dataset_id)
    audit.record(module="datos", operation="activar_dataset", user=p.user, correlation_id=_cid(request), input_summary={"dataset_id": dataset_id})
    return {"mensaje": "Dataset activado"}


@router.delete("/datasets/versions/{version_id}")
def delete_version(version_id: int, request: Request, p: Principal = Depends(require("datos:eliminar")), db: Session = Depends(get_db)):
    from backend.models.entities import Experiment
    if db.execute(select(Experiment).where(Experiment.dataset_version_id == version_id)).first():
        raise HTTPException(409, "La versión está referenciada por experimentos: no puede eliminarse (trazabilidad)")
    svc.delete_version(db, version_id)
    audit.record(module="datos", operation="eliminar_version", user=p.user, correlation_id=_cid(request), input_summary={"version_id": version_id})
    return {"mensaje": "Versión eliminada"}


@router.get("/datasets/versions/{version_id}/observations")
def observations(version_id: int, station: str | None = None, start: date | None = None, end: date | None = None,
                 page: int = Query(1, ge=1), size: int = Query(500, ge=1, le=20000),
                 p: Principal = Depends(require("datos:ver")), db: Session = Depends(get_db)):
    if db.get(DatasetVersion, version_id) is None:
        raise HTTPException(404, "Versión no encontrada")
    df = svc.load_observations(db, version_id, station, start, end)
    total = len(df)
    df = df.iloc[(page - 1) * size: page * size]
    df["date"] = df["date"].dt.strftime("%Y-%m-%d")
    return {"total": total, "items": df.astype(object).where(df.notna(), None).to_dict("records")}


@router.get("/datasets/versions/{version_id}/export")
def export_version(version_id: int, request: Request, p: Principal = Depends(require("datos:exportar")), db: Session = Depends(get_db)):
    df = svc.load_observations(db, version_id)
    buf = io.BytesIO()
    df.to_excel(buf, index=False)
    audit.record(module="datos", operation="exportar_dataset", user=p.user, correlation_id=_cid(request),
                 input_summary={"version_id": version_id}, output_summary={"filas": len(df)})
    return StreamingResponse(io.BytesIO(buf.getvalue()), media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                             headers={"Content-Disposition": f"attachment; filename=dataset_v{version_id}.xlsx"})


_eda_cache: dict[int, dict] = {}


@router.get("/eda/{version_id}")
def eda(version_id: int, p: Principal = Depends(require("eda:ver")), db: Session = Depends(get_db)):
    if db.get(DatasetVersion, version_id) is None:
        raise HTTPException(404, "Versión no encontrada")
    if version_id not in _eda_cache:
        obs = svc.load_observations(db, version_id)
        if obs.empty:
            raise HTTPException(404, "La versión no tiene observaciones")
        from ml.training.experiment import _jsonable
        _eda_cache[version_id] = _jsonable(run_eda(obs))
    return _eda_cache[version_id]


@router.get("/eda-active")
def eda_active(p: Principal = Depends(require("dashboard:ver")), db: Session = Depends(get_db)):
    dv = svc.active_version(db)
    if dv is None:
        raise HTTPException(404, "No hay dataset activo")
    return {"version_id": dv.id, **eda(dv.id, p, db)}
