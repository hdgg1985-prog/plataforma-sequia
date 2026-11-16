"""Experimentos, registro de modelos, predicción y monitoreo (MLOps)."""
from __future__ import annotations

import io
import json

import pandas as pd
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import StreamingResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.audit import service as audit
from backend.core.database import get_db
from backend.models.entities import (DatasetVersion, Deployment, DriftReport, Experiment, Hyperparameter, Metric, MLModel, ModelVersion,
                                     Prediction, Station)
from backend.schemas.schemas import DriftIn, ExperimentIn, ModelActionIn, PredictIn, RollbackIn
from backend.security.deps import Principal, require
from backend.services import mlops
from backend.services.datasets import read_upload

router = APIRouter(tags=["Modelos, predicción y MLOps"])


def _cid(r: Request):
    return getattr(r.state, "correlation_id", None)


def _dataset_info(db: Session) -> dict[int, dict]:
    """Nombre y carácter sintético de cada versión de dataset (para rotular los experimentos)."""
    return {v.id: {"dataset_nombre": f"{v.dataset.name} v{v.version}", "sintetico": bool(v.dataset.is_synthetic)}
            for v in db.execute(select(DatasetVersion)).scalars()}


def _exp_out(e: Experiment, info: dict[int, dict] | None = None) -> dict:
    out = {"id": e.id, "name": e.name, "task": e.task, "horizon": e.horizon, "dataset_version_id": e.dataset_version_id,
           "status": e.status, "progress": e.progress, "message": e.message, "summary": e.summary, "config": e.config,
           "created_at": e.created_at, "started_at": e.started_at, "finished_at": e.finished_at,
           **((info or {}).get(e.dataset_version_id) or {"dataset_nombre": None, "sintetico": None})}
    tgt = (e.config or {}).get("objetivo_version_id")
    if tgt and out.get("dataset_nombre") and (info or {}).get(int(tgt)):   # opción D: rotula también el objetivo
        out["dataset_nombre"] += f" → objetivo SPI-3 de {info[int(tgt)]['dataset_nombre']}"
    return out


@router.post("/experiments", status_code=202)
def create_experiment(body: ExperimentIn, request: Request, p: Principal = Depends(require("modelos:ejecutar")), db: Session = Depends(get_db)):
    cfg = {k: v for k, v in {"n_trials": body.n_trials, "cv_splits": body.cv_splits, "loso": body.loso, "nested_cv": body.nested_cv,
                             "test_start": str(body.test_start) if body.test_start else None}.items() if v is not None}
    e = mlops.launch_experiment(db, user=p.user, task=body.task, horizon=body.horizon, dataset_version_id=body.dataset_version_id,
                                config=cfg, name=body.name, correlation_id=_cid(request))
    audit.record(module="modelos", operation="entrenamiento_iniciado", user=p.user, correlation_id=_cid(request),
                 input_summary=body.model_dump(mode="json"), output_summary={"experimento": e.id})
    return _exp_out(e)


@router.get("/experiments")
def list_experiments(p: Principal = Depends(require("modelos:ver")), db: Session = Depends(get_db)):
    from backend.services.datasets import synthetic_allowed
    info, show = _dataset_info(db), synthetic_allowed()
    prod = {mv.experiment_id for mv in db.execute(select(ModelVersion).where(ModelVersion.stage == "produccion")).scalars()}
    out = [_exp_out(e, info) | {"en_produccion": e.id in prod} for e in db.execute(select(Experiment).order_by(Experiment.id.desc())).scalars()]
    return [e | {"ejecutable": show or not e["sintetico"]} for e in out]


@router.get("/experiments/{exp_id}")
def get_experiment(exp_id: int, p: Principal = Depends(require("modelos:ver")), db: Session = Depends(get_db)):
    e = db.get(Experiment, exp_id)
    if e is None:
        raise HTTPException(404, "Experimento no encontrado")
    return _exp_out(e, _dataset_info(db))


@router.get("/experiments/{exp_id}/results")
def results(exp_id: int, p: Principal = Depends(require("modelos:ver")), db: Session = Depends(get_db)):
    e = db.get(Experiment, exp_id)
    if e is None:
        raise HTTPException(404, "Experimento no encontrado")
    return mlops.experiment_results(e)


@router.get("/experiments/{exp_id}/predictions")
def exp_predictions(exp_id: int, which: str = Query("prueba", pattern="^(prueba|cv)$"), p: Principal = Depends(require("modelos:ver")),
                    db: Session = Depends(get_db)):
    e = db.get(Experiment, exp_id)
    if e is None or not e.results_path:
        raise HTTPException(404, "Sin resultados")
    df = mlops.experiment_predictions(e, which)
    for c in ("date", "target_date"):
        df[c] = df[c].dt.strftime("%Y-%m-%d")
    return json.loads(df.to_json(orient="records"))


@router.get("/experiments/{exp_id}/trials/{model}")
def trials(exp_id: int, model: str, p: Principal = Depends(require("modelos:ver")), db: Session = Depends(get_db)):
    from pathlib import Path
    e = db.get(Experiment, exp_id)
    if e is None or not e.results_path:
        raise HTTPException(404, "Sin resultados")
    f = Path(e.results_path).parent / f"optuna_{Path(model).name}.csv"
    if not f.exists():
        raise HTTPException(404, "Sin ensayos para ese modelo")
    return json.loads(pd.read_csv(f).to_json(orient="records"))


@router.get("/models")
def registry(p: Principal = Depends(require("modelos:ver")), db: Session = Depends(get_db)):
    from backend.services.datasets import synthetic_allowed
    info, show = _dataset_info(db), synthetic_allowed()
    exp_ds = {e.id: e.dataset_version_id for e in db.execute(select(Experiment)).scalars()}
    out = []
    for mv in db.execute(select(ModelVersion).order_by(ModelVersion.id.desc())).scalars():
        synth = bool((info.get(exp_ds.get(mv.experiment_id)) or {}).get("sintetico"))
        mets = {f"{m.split}_{m.name}": m.value for m in db.execute(select(Metric).where(Metric.model_version_id == mv.id)).scalars()}
        hps = {h.name: json.loads(h.value) for h in db.execute(select(Hyperparameter).where(Hyperparameter.model_version_id == mv.id)).scalars()}
        out.append({"id": mv.id, "model": mv.model.name, "algorithm": mv.model.algorithm, "family": mv.model.family, "task": mv.model.task,
                    "horizon": mv.model.horizon, "version": mv.version, "stage": mv.stage, "is_winner": mv.is_winner,
                    "selection_score": mv.selection_score, "experiment_id": mv.experiment_id, "sha256": mv.sha256,
                    "train_time_s": mv.train_time_s, "infer_time_ms": mv.infer_time_ms, "mlflow_run_id": mv.mlflow_run_id,
                    "created_at": mv.created_at, "metrics": mets, "hyperparameters": hps, "extra": mv.extra,
                    "sintetico": synth, "publicable": show or not synth})
    return out


@router.post("/models/{mv_id}/promote")
def promote(mv_id: int, body: ModelActionIn, request: Request, p: Principal = Depends(require("modelos:editar", "monitoreo:ejecutar")),
            db: Session = Depends(get_db)):
    mv = mlops.promote(db, mv_id, p.user, body.reason)
    audit.record(module="modelos", operation="desplegar_modelo", user=p.user, correlation_id=_cid(request),
                 input_summary={"model_version_id": mv_id, "motivo": body.reason})
    return {"mensaje": f"{mv.model.name} v{mv.version} en producción"}


@router.post("/models/rollback")
def rollback(body: RollbackIn, request: Request, p: Principal = Depends(require("modelos:editar", "monitoreo:ejecutar")),
             db: Session = Depends(get_db)):
    mv = mlops.rollback(db, body.task, body.horizon, p.user, body.reason)
    audit.record(module="modelos", operation="revertir_modelo", user=p.user, correlation_id=_cid(request), input_summary=body.model_dump())
    return {"mensaje": f"Revertido a {mv.model.name} v{mv.version}"}


@router.post("/models/retire")
def retire(body: RollbackIn, request: Request, p: Principal = Depends(require("modelos:editar", "monitoreo:ejecutar")),
           db: Session = Depends(get_db)):
    """Retira de producción (sin reemplazo) el modelo de una tarea y horizonte; queda archivado."""
    mv = mlops.retire(db, body.task, body.horizon, p.user, body.reason)
    audit.record(module="modelos", operation="retirar_modelo", user=p.user, correlation_id=_cid(request),
                 input_summary=body.model_dump(), output_summary={"model_version_id": mv.id})
    return {"mensaje": f"{mv.model.name} v{mv.version} retirado de producción ({body.task}, h = {body.horizon})"}


@router.get("/predictions/available")
def predictions_available(p: Principal = Depends(require("prediccion:ver")), db: Session = Depends(get_db)):
    """Tareas y horizontes que se pueden pronosticar (con modelo en producción)."""
    return mlops.available_forecasts(db)


@router.get("/deployments")
def deployments(p: Principal = Depends(require("monitoreo:ver")), db: Session = Depends(get_db)):
    rows = db.execute(select(Deployment).order_by(Deployment.id.desc())).scalars()
    out = []
    for d in rows:
        mv = db.get(ModelVersion, d.model_version_id)
        out.append({"id": d.id, "fecha": d.created_at, "accion": d.action, "modelo": f"{mv.model.name} v{mv.version}",
                    "tarea": mv.model.task, "horizonte": mv.model.horizon, "version_anterior_id": d.previous_version_id, "motivo": d.reason})
    return out


@router.post("/predictions")
def predict(body: PredictIn, request: Request, p: Principal = Depends(require("prediccion:ejecutar")), db: Session = Depends(get_db)):
    reqs = [(i.station_code.upper(), str(i.ref_date)) for i in body.items]
    res = mlops.predict(db, user=p.user, task=body.task, horizon=body.horizon, requests=reqs, explain=body.explain,
                        correlation_id=_cid(request), batch=len(reqs) != 1)
    ok = sum(r["ok"] for r in res["resultados"])
    audit.record(module="prediccion", operation="prediccion_lote" if len(reqs) != 1 else "prediccion_individual", user=p.user,
                 correlation_id=_cid(request), input_summary={"tarea": body.task, "horizonte": body.horizon, "items": reqs},
                 output_summary={"exitosas": ok, "con_error": len(res["resultados"]) - ok, "modelo": res["modelo"]})
    return res


@router.post("/predictions/batch-file")
async def predict_file(request: Request, file: UploadFile = File(...), task: str = Form("regresion"), horizon: int = Form(1),
                       p: Principal = Depends(require("prediccion:ejecutar")), db: Session = Depends(get_db)):
    df = read_upload(file.filename or "lote.csv", await file.read())
    cols = {c.lower(): c for c in df.columns}
    if "station_code" not in cols or "ref_date" not in cols:
        raise HTTPException(422, "El archivo debe tener columnas station_code y ref_date")
    if len(df) > 500:
        raise HTTPException(413, "Máximo 500 filas por lote")
    body = PredictIn(task=task, horizon=horizon, explain=False,
                     items=[{"station_code": str(r[cols["station_code"]]), "ref_date": pd.Timestamp(r[cols["ref_date"]]).date()} for _, r in df.iterrows()])
    return predict(body, request, p, db)


@router.get("/predictions")
def list_predictions(station: str | None = None, task: str | None = None, batch_id: str | None = None, limit: int = Query(200, le=5000),
                     p: Principal = Depends(require("prediccion:ver")), db: Session = Depends(get_db)):
    q = select(Prediction, Station.code).join(Station, Station.id == Prediction.station_id)
    if station:
        q = q.where(Station.code == station)
    if task:
        q = q.where(Prediction.task == task)
    if batch_id:
        q = q.where(Prediction.batch_id == batch_id)
    rows = db.execute(q.order_by(Prediction.id.desc()).limit(limit)).all()
    return [{"id": pr.id, "estacion": code, "tarea": pr.task, "horizonte": pr.horizon, "mes_referencia": pr.ref_date,
             "mes_objetivo": pr.target_date, "valor": pr.value, "probabilidad": pr.probability, "ic80_inf": pr.interval_low,
             "ic80_sup": pr.interval_high, "alerta": pr.alert_level, "observado": pr.observed, "lote": pr.batch_id,
             "modelo_version_id": pr.model_version_id, "creado": pr.created_at} for pr, code in rows]


@router.get("/predictions/{pred_id}")
def get_prediction(pred_id: int, p: Principal = Depends(require("prediccion:ver")), db: Session = Depends(get_db)):
    pr = db.get(Prediction, pred_id)
    if pr is None:
        raise HTTPException(404, "Predicción no encontrada")
    mv = db.get(ModelVersion, pr.model_version_id)
    return {"id": pr.id, "estacion": db.get(Station, pr.station_id).code, "tarea": pr.task, "horizonte": pr.horizon,
            "mes_referencia": pr.ref_date, "mes_objetivo": pr.target_date, "valor": pr.value, "probabilidad": pr.probability,
            "ic80": [pr.interval_low, pr.interval_high], "alerta": pr.alert_level, "observado": pr.observed,
            "entradas": pr.input_features, "modelo": f"{mv.model.name} v{mv.version}",
            "explicacion": None if pr.explanation is None else {"metodo": pr.explanation.method, "texto": pr.explanation.text,
                                                                 "contribuciones": pr.explanation.contributions}}


@router.get("/predictions-export")
def export_predictions(request: Request, p: Principal = Depends(require("prediccion:exportar")), db: Session = Depends(get_db)):
    df = pd.DataFrame(list_predictions(None, None, None, 5000, p, db))
    if len(df):
        df["creado"] = df["creado"].astype(str)
    buf = io.BytesIO()
    df.to_excel(buf, index=False)
    audit.record(module="prediccion", operation="exportar_predicciones", user=p.user, correlation_id=_cid(request), output_summary={"filas": len(df)})
    return StreamingResponse(io.BytesIO(buf.getvalue()), media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                             headers={"Content-Disposition": "attachment; filename=predicciones.xlsx"})


@router.post("/monitoring/drift")
def drift(body: DriftIn, request: Request, p: Principal = Depends(require("monitoreo:ejecutar")), db: Session = Depends(get_db)):
    dr = mlops.run_drift(db, body.task, body.horizon)
    audit.record(module="monitoreo", operation="analisis_deriva", user=p.user, correlation_id=_cid(request), input_summary=body.model_dump(),
                 output_summary={"alerta": dr.alert, "n_importante": dr.results.get("n_importante")})
    return {"id": dr.id, "alerta": dr.alert, **dr.results}


@router.get("/monitoring/drift")
def drift_list(p: Principal = Depends(require("monitoreo:ver")), db: Session = Depends(get_db)):
    return [{"id": d.id, "fecha": d.created_at, "model_version_id": d.model_version_id, "dataset_version_id": d.dataset_version_id,
             "alerta": d.alert, "n_importante": d.results.get("n_importante"), "degradacion": d.results.get("degradacion")}
            for d in db.execute(select(DriftReport).order_by(DriftReport.id.desc()).limit(50)).scalars()]


@router.get("/monitoring/drift/{drift_id}")
def drift_get(drift_id: int, p: Principal = Depends(require("monitoreo:ver")), db: Session = Depends(get_db)):
    d = db.get(DriftReport, drift_id)
    if d is None:
        raise HTTPException(404, "No encontrado")
    return {"id": d.id, "alerta": d.alert, **d.results}


@router.post("/monitoring/retrain", status_code=202)
def retrain(body: DriftIn, request: Request, p: Principal = Depends(require("modelos:ejecutar", "monitoreo:ejecutar")),
            db: Session = Depends(get_db)):
    """Procedimiento de reentrenamiento: mismo diseño experimental y MISMAS fuentes que el modelo en producción
    (última versión de su dataset de entrada y, si lo tiene, de su dataset objetivo). Sin modelo en producción,
    se usa el último experimento finalizado y el dataset activo. El nuevo ganador queda como candidato."""
    prod = mlops.production_version(db, body.task, body.horizon)
    base = db.get(Experiment, prod.experiment_id) if prod is not None else None
    if base is None:
        base = db.execute(select(Experiment).where(Experiment.task == body.task, Experiment.horizon == body.horizon,
                                                   Experiment.status == "FINALIZADO").order_by(Experiment.id.desc())).scalars().first()
        cfg = {k: v for k, v in (dict(base.config) if base else {}).items() if k != "objetivo_version_id"}
        dv_id = None
    else:
        cfg = dict(base.config)
        dv_id = mlops.model_data_version(db, prod).id
        if cfg.get("objetivo_version_id"):
            cfg["objetivo_version_id"] = mlops.model_target_version(db, prod).id
    e = mlops.launch_experiment(db, user=p.user, task=body.task, horizon=body.horizon, dataset_version_id=dv_id, config=cfg,
                                name=f"reentrenamiento-{body.task}-h{body.horizon}", correlation_id=_cid(request))
    audit.record(module="monitoreo", operation="reentrenamiento", user=p.user, correlation_id=_cid(request),
                 input_summary=body.model_dump(), output_summary={"experimento": e.id})
    return _exp_out(e)


@router.get("/monitoring/performance")
def performance(p: Principal = Depends(require("monitoreo:ver")), db: Session = Depends(get_db)):
    mlops.update_observed(db)
    rows = db.execute(select(Prediction.model_version_id, Prediction.task, func.count(), func.count(Prediction.observed),
                             func.avg(func.abs(Prediction.value - Prediction.observed))).group_by(Prediction.model_version_id, Prediction.task)).all()
    return [{"model_version_id": r[0], "tarea": r[1], "predicciones": r[2], "con_observado": r[3],
             "mae_operacional": float(r[4]) if r[4] is not None and r[1] == "regresion" else None} for r in rows]
