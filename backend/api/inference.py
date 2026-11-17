"""Inferencia individual (Fase 6): releases aprobados, validación de la entrada, predicción trazable y ficha exportable."""
from __future__ import annotations

import hashlib
import hmac
import io
import json
import uuid
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.audit import service as audit
from backend.core.config import get_settings
from backend.core.database import get_db
from backend.models.entities import DatasetVersion, Experiment, InferenceRecord, ModelRelease, ModelVersion, SeverityRule, VisionModel
from backend.security.deps import Principal, require
from ml.inference import individual as IND

router = APIRouter(prefix="/inference", tags=["Inferencia individual"])
CALIBRATION = {"svm": ("probabilidad con calibración de Platt interna (SVC)", "Platt sobre validación cruzada interna del entrenamiento (libsvm)"),
               "stacking": ("probabilidad del metamodelo logístico", "regresión logística sobre predicciones OOF temporales"),
               "voting": ("probabilidad no calibrada (combinación ponderada)", "no calibrada"),
               "random_forest": ("probabilidad no calibrada (fracción de votos)", "no calibrada"),
               "xgboost": ("probabilidad no calibrada (salida logística del boosting)", "no calibrada")}


def _cid(r: Request):
    return getattr(r.state, "correlation_id", None)


def _no_guest(p: Principal) -> None:
    if p.user.username == get_settings().guest_username:
        raise HTTPException(403, "El acceso de invitado es de sólo lectura")


def _verify_signature(path: str, signature: str) -> None:
    from ml.nested.artifacts import _key
    actual = hmac.new(_key(), Path(path).read_bytes(), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(actual, signature):
        raise HTTPException(409, "Firma del artefacto inválida: no se carga")


def _bundle(db: Session, rel: ModelRelease):
    from ml.inference.predictor import load_bundle
    mv = db.get(ModelVersion, rel.model_version_id)
    _verify_signature(mv.artifact_path, rel.signature)
    try:
        return mv, load_bundle(mv.artifact_path, rel.artifact_sha256)
    except (FileNotFoundError, ValueError) as e:
        raise HTTPException(409, f"Artefacto no verificable: {e}") from e


def certification(db: Session, mv: ModelVersion) -> dict:
    """Evidencia GLOBAL del modelo (colección de casos, Fase de entrenamiento/evaluación); nunca un test sobre un solo caso."""
    from backend.services.mlops import experiment_results
    exp = db.get(Experiment, mv.experiment_id)
    res = experiment_results(exp)
    m = mv.model.algorithm
    r = res["modelos"].get(m, {})
    metric = res["metrica_principal"]
    st = res.get("pruebas_estadisticas", {})
    dm = res.get("seleccion", {}).get("dm_ganador_vs_persistencia")
    cert = {"esquema": "CV temporal de origen móvil (5 pliegues) + prueba independiente posterior", "metrica_principal": metric,
            "cv_media": r.get("cv_media"), "cv_desv": r.get("cv_desv"), "cv_por_pliegue": r.get("cv_por_pliegue"),
            "prueba": {k: v for k, v in (r.get("prueba_metricas") or {}).items() if isinstance(v, (int, float))},
            "ic95_prueba": (r.get("prueba_ic95") or {}).get(metric), "periodo_entrenamiento": res["datos"].get("periodo_entrenamiento"),
            "periodo_prueba": res["datos"].get("periodo_prueba"), "estaciones": res["datos"].get("estaciones"),
            "referencias": {k: v for k, v in res.get("referencias", {}).items() if k.endswith("_prueba")},
            "friedman": (st.get("friedman") or {}).get("friedman"), "dm_vs_persistencia": dm,
            "nota": "Pruebas sobre pliegues/fechas de la colección de evaluación; con 5 pliegues la potencia es baja y la ausencia de significancia no demuestra equivalencia."}
    if mv.model.task == "clasificacion":
        tipo, metodo = CALIBRATION.get(m, ("probabilidad (calibración no documentada)", "no documentado"))
        cert["calibracion"] = {"tipo": tipo, "metodo": metodo, "ece": cert["prueba"].get("ece"), "brier": cert["prueba"].get("brier")}
    return cert


# --------------------------------------------------------------------------- estado, releases y reglas
@router.get("/status")
def status(p: Principal = Depends(require("prediccion:ver")), db: Session = Depends(get_db)):
    rels = list(db.execute(select(ModelRelease).where(ModelRelease.status != "obsoleto")).scalars())
    vis = db.execute(select(VisionModel)).first()
    return {"tareas": [
        {"tarea": "clasificacion", "objetivo": "riesgo_sequia (SPI-3 ≤ −1 en t+h)", "disponible": any(r.task == "clasificacion" for r in rels),
         "horizontes_meses": sorted({r.horizon for r in rels if r.task == "clasificacion"})},
        {"tarea": "regresion", "objetivo": "SPI-3 en t+h (adimensional)", "disponible": any(r.task == "regresion" for r in rels),
         "horizontes_meses": sorted({r.horizon for r in rels if r.task == "regresion"})},
        {"tarea": "regresion_caudal", "objetivo": "caudal (m³/s)", "disponible": False,
         "motivo": "no hay un modelo de caudal de despliegue registrado ni caudales observados reales (ver Fase 2)"},
        {"tarea": "imagen", "objetivo": "clase de imagen", "disponible": False,
         "motivo": "Inferencia de imagen no disponible: no existe un modelo de visión entrenado, validado y registrado" if not vis else
                   "Inferencia de imagen no disponible: hay modelos de visión registrados, pero ninguno tiene una tarea certificada "
                   "(etiquetas de referencia y validación); sólo se usan en «Explicabilidad de imágenes»"}]}


def _rel_out(r: ModelRelease, mv: ModelVersion | None = None) -> dict:
    return {"id": r.id, "codigo": r.code, "modelo_version_id": r.model_version_id, "algoritmo": mv.model.algorithm if mv else None,
            "version": mv.version if mv else None, "tarea": r.task, "objetivo": r.target, "horizonte_meses": r.horizon, "estado": r.status,
            "sha256_artefacto": r.artifact_sha256, "dataset_version_id": r.dataset_version_id, "sha256_dataset": r.dataset_sha256,
            "sintetico": r.is_synthetic, "entrenado": r.trained_at, "certificacion": r.certification, "notas": r.notes, "aprobado": r.approved_at}


@router.get("/releases")
def releases(p: Principal = Depends(require("prediccion:ver")), db: Session = Depends(get_db)):
    return [_rel_out(r, db.get(ModelVersion, r.model_version_id)) for r in db.execute(select(ModelRelease).order_by(ModelRelease.id)).scalars()]


class ReleaseIn(BaseModel):
    model_version_id: int
    notes: str | None = Field(None, max_length=1000)


@router.post("/releases", status_code=201)
def register_release(body: ReleaseIn, request: Request, p: Principal = Depends(require("modelos:editar")), db: Session = Depends(get_db)):
    from ml.inference.predictor import file_sha256
    from ml.nested.artifacts import sign_file
    mv = db.get(ModelVersion, body.model_version_id)
    if mv is None:
        raise HTTPException(404, "Versión de modelo no encontrada")
    if file_sha256(mv.artifact_path) != mv.sha256:
        raise HTTPException(409, "El artefacto no coincide con el SHA-256 registrado al entrenar: no se registra")
    exp = db.get(Experiment, mv.experiment_id)
    dv = db.get(DatasetVersion, exp.dataset_version_id)
    sig = sign_file(Path(mv.artifact_path))
    rel = ModelRelease(code=f"REL-{mv.model.task[:3].upper()}-H{mv.model.horizon}-{uuid.uuid4().hex[:6].upper()}", model_version_id=mv.id, task=mv.model.task,
                       target="spi3" if mv.model.task == "regresion" else "riesgo_sequia", horizon=mv.model.horizon, status="experimental",
                       artifact_sha256=mv.sha256, signature=sig, dataset_version_id=dv.id, dataset_sha256=dv.sha256, is_synthetic=dv.dataset.is_synthetic,
                       trained_at=mv.created_at, certification=certification(db, mv), notes=body.notes)
    db.add(rel)
    db.commit()
    audit.record(module="prediccion", operation="registrar_release", user=p.user, correlation_id=_cid(request),
                 input_summary={"model_version_id": mv.id}, output_summary={"release": rel.code, "sha256": mv.sha256[:16], "sintetico": rel.is_synthetic})
    return _rel_out(rel, mv)


class EstadoIn(BaseModel):
    estado: str = Field(pattern="^(aprobado|experimental|obsoleto)$")
    motivo: str = Field(min_length=5, max_length=500)


@router.post("/releases/{rid}/estado")
def release_status(rid: int, body: EstadoIn, request: Request, p: Principal = Depends(require("modelos:editar")), db: Session = Depends(get_db)):
    _no_guest(p)
    rel = db.get(ModelRelease, rid)
    if rel is None:
        raise HTTPException(404, "Release no encontrado")
    if body.estado == "aprobado":
        if rel.is_synthetic:
            raise HTTPException(409, "Un modelo entrenado con datos SINTÉTICOS no puede aprobarse: queda como experimental (demostración)")
        if not rel.certification.get("prueba"):
            raise HTTPException(409, "Sin certificación registrada: no puede aprobarse")
        rel.approved_by, rel.approved_at = p.user.id, datetime.now(timezone.utc)
    old, rel.status = rel.status, body.estado
    db.commit()
    audit.record(module="prediccion", operation="cambiar_estado_release", user=p.user, correlation_id=_cid(request),
                 input_summary={"release": rel.code, "anterior": old, "nuevo": body.estado, "motivo": body.motivo})
    return _rel_out(rel, db.get(ModelVersion, rel.model_version_id))


def _rules(db: Session) -> list[dict]:
    return [{c.name: getattr(r, c.name) for c in SeverityRule.__table__.columns} for r in db.execute(select(SeverityRule)).scalars()]


@router.get("/rules")
def rules(p: Principal = Depends(require("prediccion:ver")), db: Session = Depends(get_db)):
    return _rules(db)


# --------------------------------------------------------------------------- validación y predicción
class CaseIn(BaseModel):
    release_id: int
    station: str = Field(min_length=2, max_length=20)
    ref_date: date
    overrides: dict[str, float | int | str] = Field(default_factory=dict)
    confirmar: bool = False


def _data_used(db: Session, rel: ModelRelease) -> DatasetVersion:
    """Datos de entrada de la inferencia: la última versión del MISMO dataset con que se entrenó el release (misma
    fuente y procesamiento, con los meses nuevos). La versión exacta y su SHA-256 quedan en cada registro."""
    from backend.services.datasets import latest_version_of
    return latest_version_of(db, rel.dataset_version_id) or db.get(DatasetVersion, rel.dataset_version_id)


def _used_out(dv: DatasetVersion, rel: ModelRelease) -> dict:
    return {"dataset_version_id": dv.id, "dataset": dv.dataset.name, "version": dv.version, "sha256": dv.sha256,
            "desde": str(dv.date_start), "hasta": str(dv.date_end), "es_la_de_entrenamiento": dv.id == rel.dataset_version_id}


def _case(db: Session, body: CaseIn):
    from backend.services.datasets import load_observations
    rel = db.get(ModelRelease, body.release_id)
    if rel is None:
        raise HTTPException(404, "Release no encontrado: seleccione una versión registrada")
    if rel.status == "obsoleto":
        raise HTTPException(409, "El release está obsoleto")
    mv, bundle = _bundle(db, rel)
    dv = _data_used(db, rel)
    obs = load_observations(db, dv.id)
    try:
        row, notes = IND.build_case(bundle, obs, body.station, body.ref_date, body.overrides)
    except IND.ContractError as e:
        raise HTTPException(422, str(e)) from e
    app = IND.applicability(row, bundle, rel.is_synthetic, body.ref_date)
    if dv.id != rel.dataset_version_id:
        notes = notes + [f"Datos de entrada: {dv.dataset.name} versión {dv.version} (hasta {dv.date_end}), posterior a la usada al "
                         "entrenar; misma fuente y procesamiento. El modelo no se reajusta."]
    return rel, mv, bundle, row, notes, app, dv


@router.post("/validate")
def validate(body: CaseIn, p: Principal = Depends(require("prediccion:ver")), db: Session = Depends(get_db)):
    rel, mv, bundle, row, notes, app, dv = _case(db, body)
    return {"contrato": IND.contract(bundle), "aplicabilidad": app, "notas": notes, "release": _rel_out(rel, mv), "datos_usados": _used_out(dv, rel),
            "entrada": [{"variable": f, "valor": None if pd.isna(row[f]) else float(row[f])} for f in bundle["features"]]}


@router.post("/predict", status_code=201)
def predict(body: CaseIn, request: Request, p: Principal = Depends(require("prediccion:ejecutar")), db: Session = Depends(get_db)):
    if not body.confirmar:
        raise HTTPException(422, "Confirme la predicción (confirmar = true): no se generan inferencias automáticas")
    rel, mv, bundle, row, notes, app, dv = _case(db, body)
    if app["estado"].startswith("No evaluable"):
        raise HTTPException(422, app["estado"])
    out = IND.predict_case(bundle, row, _rules(db), rel.certification, body.station, body.ref_date)
    iid = str(uuid.uuid4())
    ih = IND.input_hash(rel.code, rel.artifact_sha256, body.station, body.ref_date, row, bundle["features"])
    demo = rel.is_synthetic
    warn = [IND_WARN_SCOPE, "La probabilidad no garantiza que el evento ocurra.", "La explicación no establece causalidad."] + notes
    if rel.status != "aprobado":
        warn.insert(0, f"Release {rel.status.upper()}: resultado de demostración, no operacional.")
    if demo:
        warn.insert(0, "DEMOSTRACIÓN — DATOS SINTÉTICOS")
    rec = {"inferencia_id": iid, "hash_entrada": ih, "release": _rel_out(rel, mv), "datos_usados": _used_out(dv, rel),
           "usuario": p.user.username, "roles": ",".join(p.role_codes),
           "fecha": datetime.now(timezone.utc).isoformat(timespec="seconds"), **out, "aplicabilidad": app, "advertencias": warn,
           "estado": "demostracion" if (demo or rel.status != "aprobado") else "operacional_apoyo"}
    rec = json.loads(json.dumps(rec, default=str))
    db.add(InferenceRecord(inference_id=iid, user_id=p.user.id, roles=rec["roles"], release_id=rel.id, task=rel.task, target=rel.target, horizon=rel.horizon,
                           station=body.station, ref_date=pd.Timestamp(body.ref_date).to_period("M").to_timestamp().date(), input_hash=ih,
                           status=rec["estado"], record=rec))
    db.commit()
    res = out["resultado"]
    audit.record(module="prediccion", operation="inferencia_individual", user=p.user, correlation_id=_cid(request),
                 input_summary={"release": rel.code, "sha256_artefacto": rel.artifact_sha256[:16], "dataset_version_id": dv.id,
                                "dataset_sha256": dv.sha256[:16], "dataset_sha256_entrenamiento": rel.dataset_sha256[:16],
                                "estacion": body.station, "fecha_emision": str(body.ref_date), "hash_entrada": ih[:16], "modificaciones": len(body.overrides)},
                 output_summary={"inferencia_id": iid, "valor": res.get("valor", res.get("score_clase_positiva")), "severidad": out["severidad"]["categoria"],
                                 "regla": (out["severidad"].get("regla") or {}).get("rule_set"), "incertidumbre": out["incertidumbre"].get("tipo"),
                                 "aplicabilidad": app["estado"], "estado": rec["estado"]})
    return rec


IND_WARN_SCOPE = ("Pronóstico de un índice de precipitación (SPI-3): no es una estimación de disponibilidad hídrica (caudal, almacenamiento y demanda "
                  "no modelados) ni un aviso oficial de SENAMHI/ANA.")


@router.get("/records")
def records(p: Principal = Depends(require("prediccion:ver")), db: Session = Depends(get_db)):
    return [{"inferencia_id": r.inference_id, "fecha": r.created_at, "tarea": r.task, "horizonte": r.horizon, "estacion": r.station, "emision": r.ref_date,
             "estado": r.status, "hash_entrada": r.input_hash} for r in db.execute(select(InferenceRecord).order_by(InferenceRecord.id.desc()).limit(200)).scalars()]


@router.get("/records/{iid}")
def record(iid: str, p: Principal = Depends(require("prediccion:ver")), db: Session = Depends(get_db)):
    r = db.execute(select(InferenceRecord).where(InferenceRecord.inference_id == iid)).scalar()
    if r is None:
        raise HTTPException(404, "Inferencia no encontrada")
    return r.record


@router.get("/records/{iid}/ficha.{fmt}")
def ficha(iid: str, fmt: str, request: Request, p: Principal = Depends(require("prediccion:exportar")), db: Session = Depends(get_db)):
    from reporting.inference_card import build_card
    from reporting.v2 import RENDERERS
    if fmt not in RENDERERS:
        raise HTTPException(422, "Formato: pdf, docx o xlsx")
    rec = record(iid, p, db)
    data = RENDERERS[fmt](build_card(rec, p.user.full_name, get_settings().app_version))
    audit.record(module="prediccion", operation="exportar_ficha_inferencia", user=p.user, correlation_id=_cid(request), input_summary={"inferencia_id": iid, "formato": fmt})
    mime = {"pdf": "application/pdf", "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"}[fmt]
    return StreamingResponse(io.BytesIO(data), media_type=mime, headers={"Content-Disposition": f"attachment; filename=inferencia_{iid[:8]}.{fmt}"})
