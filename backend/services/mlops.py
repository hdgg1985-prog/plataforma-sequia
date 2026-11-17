"""Experimentos, registro/versionado de modelos, despliegue, inferencia y monitoreo."""
from __future__ import annotations

import json
import logging
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import HTTPException
from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from backend.audit import service as audit
from backend.core.config import get_settings
from backend.core.database import session_scope
from backend.models.entities import (Deployment, DatasetVersion, DriftReport, Experiment, Explanation, Hyperparameter,
                                     Job, Metric, MLModel, ModelVersion, Notification, Prediction, Station, User)
from backend.services.datasets import active_version, latest_version_of, load_observations, new_batch_id
from ml.algorithms.individual import LABELS
from ml.inference.predictor import build_rows, load_bundle, predict_rows
from ml.monitoring.drift import degradation, drift_report
from ml.training.experiment import HYBRIDS, Experiment as MLExperiment

log = logging.getLogger(__name__)
_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="entrenamiento")
_running: dict[int, threading.Thread] = {}


def recover_orphans() -> int:
    """Al iniciar el servicio, los procesos que quedaron PENDIENTE/EJECUTANDO pertenecían a una
    instancia anterior que se detuvo: se marcan como ERROR para liberar la cola (un solo
    trabajador de entrenamiento por instancia de la API)."""
    msg = "Interrumpido: el servicio se reinició durante la ejecución"
    now = datetime.now(timezone.utc)
    with session_scope() as db:
        n = 0
        for e in db.execute(select(Experiment).where(Experiment.status.in_(["PENDIENTE", "EJECUTANDO"]))).scalars():
            e.status, e.finished_at, e.message = "ERROR", now, msg
            n += 1
        for j in db.execute(select(Job).where(Job.status.in_(["PENDIENTE", "EJECUTANDO"]))).scalars():
            j.status, j.finished_at, j.message = "ERROR", now, msg
    if n:
        audit.record(module="modelos", operation="recuperar_procesos_huerfanos", status="EXITO", output_summary={"experimentos": n})
    return n


def notify(db: Session, level: str, title: str, message: str, user_id: int | None = None) -> None:
    db.add(Notification(level=level, title=title, message=message, user_id=user_id))


# ------------------------------------------------------------------ experimentos
def launch_experiment(db: Session, *, user: User, task: str, horizon: int, dataset_version_id: int | None,
                      config: dict, name: str | None, correlation_id: str | None) -> Experiment:
    s = get_settings()
    dv = db.get(DatasetVersion, dataset_version_id) if dataset_version_id else active_version(db)
    if dv is None:
        raise HTTPException(400, "No hay dataset activo: importe un dataset real")
    from backend.services.datasets import SYNTHETIC_BLOCKED, synthetic_allowed
    if dv.dataset.is_synthetic and not synthetic_allowed():
        raise HTTPException(409, SYNTHETIC_BLOCKED)
    running = db.execute(select(func.count()).select_from(Experiment).where(Experiment.status.in_(["PENDIENTE", "EJECUTANDO"]))).scalar()
    if running:
        raise HTTPException(409, "Ya hay un entrenamiento en curso; espere a que finalice")
    cfg = {"n_trials": s.optuna_trials, "cv_splits": s.cv_splits, "seed": s.random_seed, "test_start": s.test_start, **(config or {})}
    exp = Experiment(name=name or f"{task}-h{horizon}-{datetime.now():%Y%m%d-%H%M}", task=task, horizon=horizon,
                     dataset_version_id=dv.id, config=cfg, status="PENDIENTE", created_by=user.id)
    db.add(exp)
    db.flush()
    job = Job(kind="entrenamiento", status="PENDIENTE", ref_id=exp.id, user_id=user.id, message="En cola")
    db.add(job)
    db.commit()
    _executor.submit(_run_experiment, exp.id, job.id, user.id, correlation_id)
    return exp


def _run_experiment(exp_id: int, job_id: int, user_id: int, correlation_id: str | None) -> None:
    s = get_settings()
    with session_scope() as db:
        exp = db.get(Experiment, exp_id)
        exp.status, exp.started_at = "EJECUTANDO", datetime.now(timezone.utc)
        db.get(Job, job_id).status = "EJECUTANDO"
        obs = load_observations(db, exp.dataset_version_id)
        task, horizon, cfg = exp.task, exp.horizon, dict(exp.config)
        if cfg.get("objetivo_version_id"):   # objetivo (SPI-3 futuro) con la lluvia de otra versión de dataset
            tgt = load_observations(db, int(cfg["objetivo_version_id"]))[["station_code", "date", "precip_mm"]]
            obs = obs.merge(tgt.rename(columns={"precip_mm": "precip_obj_mm"}), on=["station_code", "date"], how="left")
        user = db.get(User, user_id)
    out_dir = s.artifacts_dir / "experimentos" / f"exp_{exp_id:04d}"

    def progress(frac: float, msg: str) -> None:
        with session_scope() as db2:
            e = db2.get(Experiment, exp_id)
            e.progress, e.message = round(float(frac), 3), msg
            j = db2.get(Job, job_id)
            j.progress, j.message = e.progress, msg

    try:
        summary = MLExperiment(obs, task, horizon, out_dir, cfg, progress, s.mlflow_tracking_uri).run()
        with session_scope() as db:
            register_models(db, exp_id, summary)
            exp = db.get(Experiment, exp_id)
            exp.status, exp.finished_at, exp.progress = "FINALIZADO", datetime.now(timezone.utc), 1.0
            exp.results_path = str(out_dir / "resultados.json")
            win = summary["seleccion"]["ganador"]
            exp.summary = {"ganador": win, "etiqueta": LABELS[win], "metrica": summary["metrica_principal"],
                           "cv": summary["modelos"][win]["cv_media"],
                           "prueba": summary["modelos"][win]["prueba_metricas"][summary["metrica_principal"]],
                           "duracion_s": summary["duracion_total_s"]}
            exp.mlflow_experiment = "sequia-la-libertad"
            j = db.get(Job, job_id)
            j.status, j.finished_at, j.progress = "FINALIZADO", datetime.now(timezone.utc), 1.0
            notify(db, "info", "Entrenamiento finalizado", f"Experimento {exp.name}: ganador {LABELS[win]}", user_id)
        audit.record(module="modelos", operation="entrenamiento_finalizado", user=user, correlation_id=correlation_id,
                     input_summary={"experimento": exp_id, "tarea": task, "horizonte": horizon},
                     output_summary={"ganador": win, "duracion_s": round(summary["duracion_total_s"], 1)})
    except Exception as e:  # noqa: BLE001
        log.exception("Fallo de entrenamiento")
        with session_scope() as db:
            exp = db.get(Experiment, exp_id)
            exp.status, exp.finished_at, exp.message = "ERROR", datetime.now(timezone.utc), f"{type(e).__name__}: {e}"[:1000]
            j = db.get(Job, job_id)
            j.status, j.finished_at, j.message = "ERROR", datetime.now(timezone.utc), exp.message
            notify(db, "critico", "Entrenamiento con error", exp.message, user_id)
        audit.record(module="modelos", operation="entrenamiento_finalizado", status="ERROR", user=user,
                     correlation_id=correlation_id, input_summary={"experimento": exp_id},
                     result=traceback.format_exc(limit=3)[-1500:])


def register_models(db: Session, exp_id: int, summary: dict) -> None:
    task, h = summary["tarea"], summary["horizonte_meses"]
    winner = summary["seleccion"]["ganador"]
    scores = {c["modelo"]: c["puntaje"] for c in summary["seleccion"]["criterios"]}
    winner_mv = None
    for name, r in summary["modelos"].items():
        m = db.execute(select(MLModel).where(MLModel.algorithm == name, MLModel.task == task, MLModel.horizon == h)).scalar()
        if m is None:
            m = MLModel(name=LABELS[name], algorithm=name, family="hibrido" if name in HYBRIDS else "individual", task=task, horizon=h)
            db.add(m)
            db.flush()
        ver = (db.execute(select(func.max(ModelVersion.version)).where(ModelVersion.model_id == m.id)).scalar() or 0) + 1
        art = summary["artefactos"][name]
        mv = ModelVersion(model_id=m.id, experiment_id=exp_id, version=ver, artifact_path=art["ruta"], sha256=art["sha256"],
                          is_winner=name == winner, selection_score=scores.get(name), train_time_s=r["train_time_s"],
                          infer_time_ms=r["infer_ms_por_registro"], mlflow_run_id=(summary.get("mlflow", {}).get("runs") or {}).get(name),
                          feature_names=summary["datos"]["variables"],
                          extra={"umbral": r.get("umbral"), "pesos_combinacion": r.get("pesos_combinacion")})
        db.add(mv)
        db.flush()
        for k, v in r["tuning"]["best_params"].items():
            db.add(Hyperparameter(model_version_id=mv.id, name=k, value=json.dumps(v)))
        for split, key in (("cv", "cv_metricas"), ("prueba", "prueba_metricas"), ("entrenamiento", "entrenamiento_metricas")):
            for k, v in r[key].items():
                if isinstance(v, (int, float)) or v is None:
                    ci = (r.get("prueba_ic95") or {}).get(k) if split == "prueba" else None
                    db.add(Metric(model_version_id=mv.id, split=split, name=k, value=v,
                                  ci_low=ci[0] if ci else None, ci_high=ci[1] if ci else None))
        if name == winner:
            winner_mv = mv
    # Despliegue automático del ganador SÓLO la primera vez (nunca hubo un despliegue para esa tarea y horizonte).
    # Si la tarea se retiró o se revirtió, un experimento nuevo no vuelve a ponerla en producción por sí solo.
    ever = db.execute(select(func.count()).select_from(Deployment).join(ModelVersion, Deployment.model_version_id == ModelVersion.id)
                      .join(MLModel).where(MLModel.task == task, MLModel.horizon == h)).scalar()
    if winner_mv is not None and production_version(db, task, h) is None and not ever:
        _deploy(db, winner_mv, None, "promover", "Despliegue inicial automático del modelo ganador", None)


def production_version(db: Session, task: str, horizon: int) -> ModelVersion | None:
    return db.execute(select(ModelVersion).join(MLModel).where(MLModel.task == task, MLModel.horizon == horizon,
                                                               ModelVersion.stage == "produccion")).scalar()


def _deploy(db: Session, mv: ModelVersion, prev: ModelVersion | None, action: str, reason: str | None, user_id: int | None):
    if prev is not None:
        prev.stage = "archivado"
    mv.stage = "produccion"
    db.add(Deployment(model_version_id=mv.id, previous_version_id=prev.id if prev else None, action=action, reason=reason, user_id=user_id))
    db.flush()


def _check_real(db: Session, mv: ModelVersion) -> None:
    """Impide poner en producción un modelo entrenado con datos SINTÉTICOS (salvo ALLOW_SYNTHETIC=1)."""
    from backend.services.datasets import SYNTHETIC_BLOCKED, synthetic_allowed
    exp = db.get(Experiment, mv.experiment_id)
    if exp is not None and db.get(DatasetVersion, exp.dataset_version_id).dataset.is_synthetic and not synthetic_allowed():
        raise HTTPException(409, SYNTHETIC_BLOCKED)


def promote(db: Session, mv_id: int, user: User, reason: str | None) -> ModelVersion:
    mv = db.get(ModelVersion, mv_id)
    if mv is None:
        raise HTTPException(404, "Versión de modelo no encontrada")
    if mv.stage == "produccion":
        raise HTTPException(409, "La versión ya está en producción")
    _check_real(db, mv)
    prev = production_version(db, mv.model.task, mv.model.horizon)
    _deploy(db, mv, prev, "promover", reason, user.id)
    db.commit()
    return mv


def rollback(db: Session, task: str, horizon: int, user: User, reason: str | None) -> ModelVersion:
    cur = production_version(db, task, horizon)
    if cur is None:
        raise HTTPException(404, "No hay modelo en producción para esa tarea y horizonte")
    last = db.execute(select(Deployment).where(Deployment.model_version_id == cur.id).order_by(Deployment.id.desc())).scalar()
    if last is None or last.previous_version_id is None:
        raise HTTPException(409, "No existe una versión anterior a la cual revertir")
    prev = db.get(ModelVersion, last.previous_version_id)
    _check_real(db, prev)
    _deploy(db, prev, cur, "revertir", reason, user.id)
    db.commit()
    return prev


def retire(db: Session, task: str, horizon: int, user: User, reason: str | None) -> ModelVersion:
    """Retira de producción el modelo de (tarea, horizonte) SIN reemplazo: queda archivado (no se borra) y la tarea
    deja de ofrecerse. Para reactivarlo, promover de nuevo esa versión (o una nueva)."""
    cur = production_version(db, task, horizon)
    if cur is None:
        raise HTTPException(404, "No hay modelo en producción para esa tarea y horizonte")
    cur.stage = "archivado"
    db.add(Deployment(model_version_id=cur.id, previous_version_id=None, action="retirar", reason=reason, user_id=user.id))
    db.commit()
    return cur


def available_forecasts(db: Session) -> list[dict]:
    """Tareas y horizontes con un modelo en producción (lo único que se ofrece para pronosticar)."""
    rows = db.execute(select(ModelVersion).join(MLModel).where(ModelVersion.stage == "produccion")
                      .order_by(MLModel.task.desc(), MLModel.horizon)).scalars().all()
    return [{"tarea": mv.model.task, "horizonte": mv.model.horizon, "modelo": mv.model.name, "version_id": mv.id,
             **data_label(db, mv)} for mv in rows]


# ------------------------------------------------------------------ inferencia
def _bundle_for(db: Session, task: str, horizon: int):
    mv = production_version(db, task, horizon)
    if mv is None:
        raise HTTPException(404, f"No hay modelo en producción para {task} con horizonte {horizon}; entrene un experimento")
    try:
        return mv, load_bundle(mv.artifact_path, mv.sha256)
    except (FileNotFoundError, ValueError) as e:
        raise HTTPException(500, str(e)) from e


def model_data_version(db: Session, mv: ModelVersion) -> DatasetVersion | None:
    """Datos de ENTRADA de un modelo: última versión del dataset con que se entrenó (misma fuente que en el
    entrenamiento, con los meses nuevos). Si no se puede determinar, el dataset activo."""
    exp = db.get(Experiment, mv.experiment_id)
    dv = latest_version_of(db, exp.dataset_version_id) if exp is not None else None
    return dv or active_version(db)


def model_target_version(db: Session, mv: ModelVersion) -> DatasetVersion | None:
    """Datos del OBJETIVO: la última versión del dataset objetivo si el modelo se entrenó con otra fuente de lluvia
    para el SPI-3 futuro (config «objetivo_version_id», opción D); si no, los mismos datos de entrada."""
    exp = db.get(Experiment, mv.experiment_id)
    tgt = (exp.config or {}).get("objetivo_version_id") if exp is not None else None
    return (latest_version_of(db, int(tgt)) if tgt else None) or model_data_version(db, mv)


def data_label(db: Session, mv: ModelVersion) -> dict:
    dv, tv = model_data_version(db, mv), model_target_version(db, mv)
    return {"datos": f"{dv.dataset.name} v{dv.version}" if dv else None,
            "objetivo": f"SPI-3 de {tv.dataset.name.split(' + ')[0]}" if tv else None,
            "ultimo_mes": str(dv.date_end) if dv else None}


def predict(db: Session, *, user: User, task: str, horizon: int, requests: list[tuple[str, str]], explain: bool,
            correlation_id: str | None, batch: bool = False) -> dict:
    mv, bundle = _bundle_for(db, task, horizon)
    dv = model_data_version(db, mv)
    if dv is None:
        raise HTTPException(400, "No hay dataset activo")
    obs = load_observations(db, dv.id)
    if not requests:  # lote por defecto: último mes disponible, todas las estaciones
        last = obs["date"].max()
        requests = [(st, str(last.date())) for st in sorted(obs["station_code"].unique())]
    rows = build_rows(bundle, obs, [(s.upper(), pd.Timestamp(d)) for s, d in requests])
    results = predict_rows(bundle, rows, explain=explain)
    st_ids = dict(db.execute(select(Station.code, Station.id)).all())
    batch_id = new_batch_id() if batch else None
    for r in results:
        if not r["ok"]:
            continue
        p = Prediction(model_version_id=mv.id, user_id=user.id, station_id=st_ids[r["station_code"]], ref_date=pd.Timestamp(r["ref_date"]).date(),
                       target_date=pd.Timestamp(r["target_date"]).date(), task=task, horizon=horizon, input_features=r["input"],
                       value=r["value"], probability=r.get("probability"), interval_low=_f(r.get("interval_low")),
                       interval_high=_f(r.get("interval_high")), alert_level=r["alert_level"], batch_id=batch_id,
                       correlation_id=correlation_id)
        db.add(p)
        db.flush()
        if "explicacion" in r:
            db.add(Explanation(prediction_id=p.id, method=r["explicacion"]["metodo"],
                               contributions={"valor_base": r["explicacion"]["valor_base"], "items": r["explicacion"]["contribuciones"]},
                               text=r["explicacion"]["texto"]))
        r["prediction_id"] = p.id
        if r["alert_level"].startswith("ALERTA"):
            notify(db, "aviso", f"Alerta de sequía – {r['station_code']}",
                   f"{r['alert_level']} para {r['target_date']} (modelo {mv.model.name} v{mv.version})")
    db.commit()
    update_observed(db)
    return {"modelo": {"id": mv.id, "nombre": mv.model.name, "version": mv.version, "algoritmo": mv.model.algorithm,
                       **data_label(db, mv)},
            "lote": batch_id, "resultados": results}


def _f(v):
    return None if v is None or (isinstance(v, float) and not np.isfinite(v)) else float(v)


def observed_spi(db: Session, mv: ModelVersion) -> pd.DataFrame | None:
    """SPI-3 «observado» para un modelo: datos del objetivo + calculadora SPI del objetivo guardada en su bundle."""
    tv = model_target_version(db, mv)
    if tv is None:
        return None
    fb = load_bundle(mv.artifact_path, mv.sha256)["feature_builder"]
    calc = getattr(fb, "spi_obj_", None)
    if tv.id != (model_data_version(db, mv) or tv).id and calc is None:
        raise ValueError("El modelo usa otro objetivo pero su bundle no guarda la calculadora SPI del objetivo")
    return (calc or fb.spi_).transform(load_observations(db, tv.id))[["station_code", "date", "spi3"]]


def update_observed(db: Session) -> int:
    """Completa el SPI-3 observado de predicciones cuyo mes objetivo ya tiene datos (para monitoreo).
    Se mide contra el OBJETIVO con que se entrenó cada modelo (p. ej. PISCOp en la opción D), con su propio ajuste gamma."""
    pend = db.execute(select(Prediction).where(Prediction.observed.is_(None))).scalars().all()
    if not pend:
        return 0
    n = 0
    cache = {}
    for p in pend:
        mv = db.get(ModelVersion, p.model_version_id)
        if mv.id not in cache:
            try:
                cache[mv.id] = observed_spi(db, mv)
            except Exception:  # noqa: BLE001
                cache[mv.id] = None
        spi = cache[mv.id]
        if spi is None:
            continue
        st = db.get(Station, p.station_id).code
        hit = spi[(spi["station_code"] == st) & (spi["date"] == pd.Timestamp(p.target_date))]["spi3"]
        if len(hit) and pd.notna(hit.iloc[0]):
            p.observed = float(hit.iloc[0])
            n += 1
    db.commit()
    return n


# ------------------------------------------------------------------ monitoreo
def run_drift(db: Session, task: str, horizon: int) -> DriftReport:
    mv, bundle = _bundle_for(db, task, horizon)
    dv = model_data_version(db, mv)
    obs = load_observations(db, dv.id)
    tab = bundle["feature_builder"].transform(obs, with_target=False)
    recent = tab[tab["date"] >= pd.Timestamp(bundle["test_start"])]
    if recent.empty:
        recent = tab.tail(240)
    rep = drift_report(bundle, recent)
    pobs = pd.read_sql(select(Prediction.value, Prediction.observed).where(Prediction.model_version_id == mv.id), db.connection())
    rep["degradacion"] = degradation(pobs, task, bundle.get("cv_mae") if task == "regresion" else None)
    rep["periodo_actual"] = [str(recent["date"].min().date()), str(recent["date"].max().date())]
    dr = DriftReport(model_version_id=mv.id, dataset_version_id=dv.id, results=json.loads(json.dumps(rep, default=_json_default)),
                     alert=bool(rep["alerta"] or rep["degradacion"].get("alerta")))
    db.add(dr)
    if dr.alert:
        notify(db, "critico", "Deriva o degradación detectada", f"Modelo {mv.model.name} v{mv.version}: revisar y considerar reentrenamiento")
    db.commit()
    return dr


def _json_default(o):
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    return str(o)


def experiment_results(exp: Experiment) -> dict:
    if not exp.results_path or not Path(exp.results_path).exists():
        raise HTTPException(404, "El experimento aún no tiene resultados")
    return json.loads(Path(exp.results_path).read_text(encoding="utf-8"))


def experiment_predictions(exp: Experiment, which: str) -> pd.DataFrame:
    folder = Path(exp.results_path).parent
    f = folder / ("prueba_predicciones.csv" if which == "prueba" else "oof_predicciones.csv")
    return pd.read_csv(f, parse_dates=["date", "target_date"])
