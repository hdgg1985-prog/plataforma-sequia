"""API del entrenamiento con validación cruzada anidada 5×3."""
from __future__ import annotations

import hashlib
import io
import json
import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.audit import service as audit
from backend.core.config import get_settings
from backend.core.database import get_db
from backend.models.entities import DatasetVersion, HydroDataset, NestedRun
from backend.security.deps import Principal, require
from backend.services import nested as svc
from ml.nested import data as D
from ml.nested.engine import PRIMARY
from ml.nested.models import LABELS, MODELS, SPACES_DOC

router = APIRouter(prefix="/nested", tags=["Entrenamiento anidado 5×3"])


def _cid(r: Request):
    return getattr(r.state, "correlation_id", None)


def _no_guest(p: Principal) -> None:
    if p.user.username == get_settings().guest_username:
        raise HTTPException(403, "El acceso de invitado es de sólo lectura: no puede iniciar ni cancelar entrenamientos")


@router.get("/options")
def options(p: Principal = Depends(require("anidado:ver"))):
    return {"modelos": {t: [{"id": m, "etiqueta": LABELS[m], "espacio": SPACES_DOC[t][m]} for m in ms] for t, ms in MODELS.items()},
            "metricas": PRIMARY, "horizontes": [1, 2, 4], "objetivos": D.TARGETS,
            "ensayos": {"prueba_rapida": [1, 2, 3], "evaluacion_predeterminado": 20, "rango_evaluacion": [5, 50]},
            "validacion": {"externos": 5, "internos": 3, "fraccion_validacion_externa": 0.5, "fraccion_validacion_interna": 0.4,
                           "purga": "fecha objetivo de entrenamiento < inicio de la validación (≥ horizonte)"},
            "costo_ajustes_por_ensayo": "modelos × 5 externos × 3 internos × ensayos (+ 3 ajustes de umbral en clasificación + 1 reentrenamiento por pliegue)"}


@router.get("/datasets")
def datasets(p: Principal = Depends(require("anidado:ver")), db: Session = Depends(get_db)):
    spi = [{"fuente": "spi", "id": v.id, "nombre": f"{v.dataset.name} v{v.version}", "sha256": v.sha256, "sintetico": v.dataset.is_synthetic,
            "frecuencia": "mensual", "filas": v.n_rows, "desde": v.date_start, "hasta": v.date_end, "activo": v.dataset.is_active}
           for v in db.execute(select(DatasetVersion).order_by(DatasetVersion.id)).scalars()]
    hyd = [{"fuente": "caudal", "id": h.id, "nombre": h.name, "sha256": h.sha256, "sintetico": h.is_synthetic,
            "frecuencia": "semanal" if h.frequency == "W" else "mensual", "filas": h.n_rows, "desde": h.date_start, "hasta": h.date_end,
            "estaciones": h.stations, "organizacion": h.organization, "url": h.url, "licencia": h.license}
           for h in db.execute(select(HydroDataset).order_by(HydroDataset.id)).scalars()]
    return {"spi": spi, "caudal": hyd}


def _store_hydro(db: Session, df, q: dict, name: str, user_id: int, synthetic: bool, org=None, url=None, lic=None) -> HydroDataset:
    if db.execute(select(HydroDataset).where(HydroDataset.name == name)).scalar():
        raise HTTPException(409, "Ya existe una serie con ese nombre")
    folder = get_settings().datasets_dir / "hidrometria"
    folder.mkdir(parents=True, exist_ok=True)
    csv = df.assign(date=df["date"].dt.strftime("%Y-%m-%d")).to_csv(index=False).encode("utf-8")
    sha = hashlib.sha256(csv).hexdigest()
    rel = f"hidrometria/{uuid.uuid4().hex[:12]}_{sha[:8]}.csv"
    (get_settings().datasets_dir / rel).write_bytes(csv)
    h = HydroDataset(name=name, organization=org, url=url, license=lic, frequency=q.pop("_freq"), file_path=rel, sha256=sha, n_rows=len(df),
                     stations=sorted(df["station_code"].unique().tolist()), date_start=df["date"].min().date(), date_end=df["date"].max().date(),
                     is_synthetic=synthetic, quality=q, created_by=user_id)
    db.add(h)
    db.commit()
    return h


@router.post("/hydro", status_code=201)
async def upload_hydro(request: Request, file: UploadFile = File(...), name: str = Form(..., min_length=3, max_length=200),
                       organization: str | None = Form(None), url: str | None = Form(None), license: str | None = Form(None),
                       p: Principal = Depends(require("anidado:crear")), db: Session = Depends(get_db)):
    content = await file.read()
    if len(content) > get_settings().max_upload_mb * 1024 * 1024:
        raise HTTPException(413, f"Archivo mayor a {get_settings().max_upload_mb} MB")
    try:
        df, q = D.read_hydro(file.filename or "serie.csv", content)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    h = _store_hydro(db, df, q, name, p.user.id, False, organization, url, license)
    audit.record(module="anidado", operation="cargar_serie_caudal", user=p.user, correlation_id=_cid(request),
                 input_summary={"archivo": file.filename, "bytes": len(content)}, output_summary={"id": h.id, "sha256": h.sha256, "filas": h.n_rows})
    return {"id": h.id, "sha256": h.sha256, "calidad": h.quality}


@router.post("/hydro/seed", status_code=201)
def seed_hydro(request: Request, p: Principal = Depends(require("anidado:crear")), db: Session = Depends(get_db)):
    df = D.synthetic_hydro(get_settings().random_seed)
    q = {"frecuencia": "semanal", "filas": len(df), "_freq": "W", "advertencia": "SINTÉTICO – sólo para comprobar el flujo; no representa La Libertad"}
    name = f"Semilla sintética de caudal semanal ({datetime.now():%Y%m%d-%H%M%S})"
    h = _store_hydro(db, df, q, name, p.user.id, True, "Plataforma (generador sintético)", None, "No aplica (sintético)")
    audit.record(module="anidado", operation="crear_semilla_caudal", user=p.user, correlation_id=_cid(request), output_summary={"id": h.id, "sha256": h.sha256})
    return {"id": h.id, "sha256": h.sha256, "nombre": name}


class CheckIn(BaseModel):
    source: str = Field(pattern="^(spi|caudal)$")
    dataset_id: int
    task: str = Field(pattern="^(clasificacion|regresion)$")
    horizon: int = Field(ge=1, le=4)


def _load(db: Session, source: str, dataset_id: int):
    from backend.services.datasets import load_observations
    if source == "spi":
        dv = db.get(DatasetVersion, dataset_id)
        if dv is None:
            raise HTTPException(404, "Versión de dataset no encontrada")
        return load_observations(db, dv.id), dv.sha256, "MS", dv.dataset.is_synthetic
    h = db.get(HydroDataset, dataset_id)
    if h is None:
        raise HTTPException(404, "Serie hidrométrica no encontrada")
    import pandas as pd
    path = get_settings().datasets_dir / h.file_path
    if hashlib.sha256(path.read_bytes()).hexdigest() != h.sha256:
        raise HTTPException(409, "La huella SHA-256 del archivo no coincide con la registrada")
    return pd.read_csv(path, parse_dates=["date"]), h.sha256, h.frequency, h.is_synthetic


@router.post("/check")
def check(body: CheckIn, p: Principal = Depends(require("anidado:ver")), db: Session = Depends(get_db)):
    """Valida ANTES de ejecutar que existan 5 pliegues externos y 3 internos con purga, y ambas clases."""
    from ml.nested.splits import InsufficientDataError, check_classes
    if body.horizon not in (1, 2, 4):
        raise HTTPException(422, "Horizontes admitidos: 1, 2 o 4 periodos")
    obs, sha, freq, synth = _load(db, body.source, body.dataset_id)
    try:
        tab, plan = D.build(body.source, obs, body.task, body.horizon, freq, synth)
    except InsufficientDataError as e:
        return {"evaluable": False, "problemas": [str(e)], "sha256": sha}
    probs = check_classes(tab.y, plan["outer"], plan["inner"]) if body.task == "clasificacion" else []
    return {"evaluable": not probs, "problemas": probs, "sha256": sha, "sintetico": synth, "frecuencia": "semanal" if tab.freq == "W" else "mensual",
            "periodo": tab.period_name, "filas": len(tab.X), "objetivo": tab.target, "objetivo_etiqueta": tab.target_label, "unidad": tab.unit,
            "referencia_hasta": str(tab.reference_end.date()), "notas": tab.notes,
            "externos": [s.describe() for s in plan["outer"]], "internos": {str(k): [i.describe() for i in v] for k, v in plan["inner"].items()},
            "prevalencia": float(tab.y.mean()) if body.task == "clasificacion" else None}


class RunIn(CheckIn):
    target: str
    models: list[str] = Field(min_length=1)
    primary_metric: str
    trials: int = Field(ge=1, le=50)
    seed: int = Field(42, ge=0, le=2**31 - 1)
    threshold_rule: str = Field("balanced_accuracy", pattern="^(balanced_accuracy|recall_min)$")
    recall_min: float = Field(0.7, ge=0.05, le=0.99)
    n_jobs: int = Field(1, ge=1, le=8)
    time_budget_min: float | None = Field(None, ge=5, le=1440)
    nested_5x3: bool = True
    repetir: bool = False


@router.post("/runs", status_code=202)
def start(body: RunIn, request: Request, p: Principal = Depends(require("anidado:ejecutar")), db: Session = Depends(get_db)):
    _no_guest(p)
    if not body.nested_5x3:
        raise HTTPException(422, "La evaluación temporal anidada 5×3 es obligatoria para resultados científicos")
    if 3 < body.trials < 5:
        raise HTTPException(422, "Ensayos: 1–3 (prueba rápida, no científica) o 5–50 (evaluación)")
    if body.target != D.TARGETS[body.source][body.task][0]:
        raise HTTPException(422, f"Objetivo inválido para {body.source}/{body.task}: use «{D.TARGETS[body.source][body.task][0]}»")
    bad = [m for m in body.models if m not in MODELS[body.task]]
    if bad:
        raise HTTPException(422, f"Modelos no válidos para {body.task}: {bad}")
    if body.primary_metric not in PRIMARY[body.task]:
        raise HTTPException(422, f"Métrica primaria no válida para {body.task}")
    _, sha, _, synth = _load(db, body.source, body.dataset_id)
    cfg = {**body.model_dump(exclude={"repetir"}), "dataset_sha256": sha}
    h = svc.config_hash(cfg)
    dup = db.execute(select(NestedRun).where(NestedRun.config_hash == h).order_by(NestedRun.id.desc())).scalars().first()
    if dup and dup.status in svc.ACTIVE:
        raise HTTPException(409, f"Ya hay una ejecución idéntica en curso ({dup.run_id})")
    if dup and dup.status == "completed" and not body.repetir:
        raise HTTPException(409, {"mensaje": f"Esta configuración ya se ejecutó ({dup.run_id}). Marque «repetir» para volver a ejecutarla.",
                                  "run_id": dup.run_id})
    run = NestedRun(run_id=str(uuid.uuid4()), user_id=p.user.id, username=p.user.username, roles=",".join(p.role_codes), source=body.source,
                    dataset_id=body.dataset_id, dataset_sha256=sha, task=body.task, target=body.target, horizon=body.horizon, models=body.models,
                    seed=body.seed, trials=body.trials, primary_metric=body.primary_metric, config=cfg, config_hash=h, status="queued",
                    is_synthetic=bool(synth))
    db.add(run)
    db.commit()
    audit.record(module="anidado", operation="entrenamiento_anidado_iniciado", user=p.user, correlation_id=_cid(request),
                 input_summary={"run_id": run.run_id, **{k: cfg[k] for k in ("source", "dataset_id", "dataset_sha256", "task", "target", "horizon",
                                                                               "models", "trials", "seed", "primary_metric")}})
    svc.launch_next()
    db.refresh(run)
    return _run_out(run)


def _run_out(r: NestedRun) -> dict:
    return {"run_id": r.run_id, "estado": r.status, "usuario": r.username, "roles": r.roles, "fuente": r.source, "dataset_id": r.dataset_id,
            "dataset_sha256": r.dataset_sha256, "tarea": r.task, "objetivo": r.target, "horizonte": r.horizon, "modelos": r.models, "semilla": r.seed,
            "ensayos": r.trials, "externos": r.outer_splits, "internos": r.inner_splits, "metrica_primaria": r.primary_metric, "configuracion": r.config,
            "pliegues_completados": r.folds_done, "resumen": r.summary, "error": r.error, "sintetico": r.is_synthetic,
            "creado": r.created_at, "inicio": r.started_at, "fin": r.finished_at, "zona_horaria": "UTC", "versiones": r.versions}


@router.get("/runs")
def list_runs(p: Principal = Depends(require("anidado:ver")), db: Session = Depends(get_db)):
    return [_run_out(r) for r in db.execute(select(NestedRun).order_by(NestedRun.id.desc()).limit(200)).scalars()]


def _get(db: Session, run_id: str) -> NestedRun:
    r = db.execute(select(NestedRun).where(NestedRun.run_id == run_id)).scalar()
    if r is None:
        raise HTTPException(404, "Ejecución no encontrada")
    return r


@router.get("/runs/{run_id}")
def get_run(run_id: str, resultados: bool = False, p: Principal = Depends(require("anidado:ver")), db: Session = Depends(get_db)):
    r = _get(db, run_id)
    out = {**_run_out(r), "progreso": svc.progress(run_id)}
    if resultados and r.results_path:
        from pathlib import Path
        f = Path(r.results_path)
        if f.exists():
            out["resultados"] = json.loads(f.read_text(encoding="utf-8"))
    return out


@router.post("/runs/{run_id}/cancel")
def cancel(run_id: str, request: Request, p: Principal = Depends(require("anidado:ejecutar")), db: Session = Depends(get_db)):
    _no_guest(p)
    _get(db, run_id)
    st = svc.cancel(run_id)
    audit.record(module="anidado", operation="entrenamiento_anidado_cancelacion_solicitada", user=p.user, correlation_id=_cid(request),
                 input_summary={"run_id": run_id}, output_summary={"estado": st})
    return {"estado": st}


@router.get("/runs/{run_id}/report.xlsx")
def report(run_id: str, request: Request, p: Principal = Depends(require("anidado:exportar")), db: Session = Depends(get_db)):
    from pathlib import Path

    from ml.nested.report import excel
    r = _get(db, run_id)
    if not r.results_path or not Path(r.results_path).exists():
        raise HTTPException(409, "La ejecución aún no tiene resultados")
    res = json.loads(Path(r.results_path).read_text(encoding="utf-8"))
    data = excel(res)
    audit.record(module="anidado", operation="exportar_reporte_anidado", user=p.user, correlation_id=_cid(request),
                 input_summary={"run_id": run_id, "dataset_sha256": r.dataset_sha256})
    return StreamingResponse(io.BytesIO(data), media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                             headers={"Content-Disposition": f"attachment; filename=anidado_{run_id[:8]}.xlsx"})


class ExportIn(BaseModel):
    run_id: str
    tipo: str = Field(pattern="^(tabla|figura)$")
    nombre: str = Field(max_length=200)
    formato: str = Field(max_length=10)


@router.post("/audit-export")
def audit_export(body: ExportIn, request: Request, p: Principal = Depends(require("anidado:exportar"))):
    audit.record(module="anidado", operation=f"exportar_{body.tipo}", user=p.user, correlation_id=_cid(request), input_summary=body.model_dump())
    return {"registrado": True}


_ = timezone
