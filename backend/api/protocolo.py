"""API del protocolo 70/15/15 (partición cronológica con purga, CV de ventana expansiva, TPE, prueba única)."""
from __future__ import annotations

import io
import json
import uuid
import zipfile

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.audit import service as audit
from backend.core.config import get_settings
from backend.core.database import get_db
from backend.models.entities import DatasetVersion, ProtocolRun
from backend.security.deps import Principal, require
from backend.services import protocolo as svc
from ml.protocolo.espacios import (BASES, ETIQUETAS, HIBRIDOS, INTERPRETABILIDAD, OPTUNA, espacios_desde_tabla,
                                   tabla_espacios)

router = APIRouter(prefix="/protocolo", tags=["Protocolo 70/15/15"])
ARCHIVOS = {"cv_rmse_pliegues.csv", "seleccion.csv", "metricas_validacion.csv", "metricas_prueba.csv", "diebold_mariano.csv",
            "estabilidad.csv", "deriva.csv", "shap_importancia.csv", "predicciones_prueba.csv", "resumen.json",
            "rejilla_stacking.csv", "rejilla_voting.csv", "optuna_random_forest.csv", "optuna_xgboost.csv", "optuna_svm.csv",
            "metricas_prueba_juez.csv", "diebold_mariano_juez.csv"}
UMBRAL_HUMO = {"ensayos": 10, "n_bootstrap": 500}


def _cid(r: Request):
    return getattr(r.state, "correlation_id", None)


def _no_guest(p: Principal) -> None:
    if p.user.username == get_settings().guest_username:
        raise HTTPException(403, "El acceso de invitado es de sólo lectura: no puede iniciar, cancelar ni registrar")


def _synth_ok() -> bool:
    from backend.services.datasets import synthetic_allowed
    return synthetic_allowed()


def _version(db: Session, vid: int | None) -> DatasetVersion | None:
    if vid is None:
        return None
    v = db.get(DatasetVersion, vid)
    if v is None:
        raise HTTPException(404, f"Versión de datos {vid} no encontrada")
    if v.dataset.is_synthetic and not _synth_ok():
        raise HTTPException(409, "La versión de datos es sintética: no se admite para resultados científicos")
    return v


@router.get("/opciones")
def opciones(p: Principal = Depends(require("protocolo:ver")), db: Session = Depends(get_db)):
    vs = []
    for v in db.execute(select(DatasetVersion).order_by(DatasetVersion.id)).scalars():
        if v.dataset.is_synthetic and not _synth_ok():
            continue
        vs.append({"id": v.id, "nombre": v.dataset.name, "version": v.version, "filas": v.n_rows,
                   "desde": str(v.date_start) if v.date_start else None, "hasta": str(v.date_end) if v.date_end else None,
                   "sintetico": v.dataset.is_synthetic})

    def sugerida(texto: str, hasta_max: str = "2024-12-31"):
        c = [v for v in vs if v["nombre"].startswith(texto) and (v["hasta"] or "9") <= hasta_max]
        return c[-1]["id"] if c else (vs[-1]["id"] if vs else None)

    chirps, piscop, nasa = sugerida("CHIRPS + NASA POWER"), sugerida("PISCOp"), sugerida("NASA POWER")
    sistemas = {"D": {"nombre": "Sistema D · CHIRPS → PISCOp (operativo)", "version_entrada": chirps, "version_objetivo": piscop},
                "B": {"nombre": "Sistema B · CHIRPS → CHIRPS", "version_entrada": chirps, "version_objetivo": None},
                "NASA": {"nombre": "Sistema NASA · NASA POWER → NASA POWER", "version_entrada": nasa, "version_objetivo": None}}
    return {"versiones": vs, "sugerencia": {"version_entrada": chirps, "version_objetivo": piscop, "version_juez": piscop,
                                            "fin_periodo": "2024-12-01"}, "sistemas": sistemas,
            "modelos": [{"id": m, "etiqueta": ETIQUETAS[m], "hibrido": m in HIBRIDOS,
                         "interpretabilidad": INTERPRETABILIDAD[m]} for m in BASES + HIBRIDOS],
            "tabla_espacios": tabla_espacios(), "ensayos": OPTUNA["ensayos"], "umbral_humo": UMBRAL_HUMO}


class ParticionIn(BaseModel):
    modo: str = Field("anclado", pattern="^(anclado|proporcional)$")
    frac_entrenamiento: float = Field(0.70, gt=0.05, lt=0.95)
    frac_validacion: float = Field(0.15, gt=0.02, lt=0.6)
    frac_prueba: float = Field(0.15, gt=0.02, lt=0.6)
    inicio_prueba: str | None = "2015-01-01"
    horizonte: int = Field(1, ge=1, le=12)
    embargo: int = Field(2, ge=0, le=12)


class CVIn(BaseModel):
    n_pliegues: int = Field(5, ge=2, le=10)
    frac_inicial: float = Field(0.40, ge=0.2, le=0.7)
    alinear_anios: bool = False


class VistaIn(BaseModel):
    version_entrada: int
    version_objetivo: int | None = None      # None: el objetivo es la lluvia de la entrada (sistemas NASA y B)
    version_juez: int | None = None          # PISCOp: califica la habilidad real
    fin_periodo: str | None = "2024-12-01"
    particion: ParticionIn = ParticionIn()
    cv: CVIn = CVIn()


def _tabla(db: Session, body: VistaIn):
    from ml.protocolo.particion import ConfigParticion, particion_temporal
    from ml.protocolo.sistema import cargar_desde_bd, preparar_tabla
    from ml.protocolo.validacion import ConfigCV, VentanaExpansiva
    _version(db, body.version_entrada)
    _version(db, body.version_objetivo)
    _version(db, body.version_juez)
    pa = body.particion
    if not np.isclose(pa.frac_entrenamiento + pa.frac_validacion + pa.frac_prueba, 1.0, atol=1e-6):
        raise HTTPException(422, "Las fracciones de entrenamiento, validación y prueba deben sumar 1")
    cp = ConfigParticion(**pa.model_dump())
    try:
        obs = cargar_desde_bd(body.version_entrada, body.version_objetivo, body.fin_periodo, body.version_juez)
        tabla, _, meta = preparar_tabla(obs, cp)
        part = particion_temporal(tabla, cp)
        tr = tabla.iloc[part.entrenamiento]
        cv = VentanaExpansiva(pd.to_datetime(tr["date"]).to_numpy(), pd.to_datetime(tr["target_date"]).to_numpy(),
                              ConfigCV(horizonte=pa.horizonte, embargo=pa.embargo, **body.cv.model_dump()))
    except (ValueError, AssertionError) as e:
        raise HTTPException(422, str(e)) from e
    return tabla, meta, part, cv


@router.post("/vista-previa")
def vista_previa(body: VistaIn, p: Principal = Depends(require("protocolo:ver")), db: Session = Depends(get_db)):
    tabla, meta, part, cv = _tabla(db, body)
    y = tabla["y_spi3"]
    return {"particion": part.resumen, "pliegues": cv.resumen(), "tabla": meta,
            "prueba_con_juez": int(tabla.iloc[part.prueba]["y_juez"].notna().sum()) if "y_juez" in tabla else None,
            "prevalencia_sequia": {k: float((tabla.iloc[getattr(part, a)]["y_spi3"] <= -1).mean())
                                   for k, a in (("entrenamiento", "entrenamiento"), ("validacion", "validacion"),
                                                ("prueba", "prueba"))},
            "objetivo": {"media": float(y.mean()), "de": float(y.std())}}


class RunIn(VistaIn):
    modelos: list[str] = Field(default_factory=lambda: BASES + HIBRIDOS, min_length=1)
    ensayos: dict[str, int] = Field(default_factory=lambda: dict(OPTUNA["ensayos"]))
    semilla: int = Field(42, ge=0, le=2**31 - 1)
    seleccion: str = Field("validacion_parsimonia", pattern="^(validacion_parsimonia|multicriterio|cv)$")
    tabla_espacios: list[dict] | None = None
    n_bootstrap: int = Field(1000, ge=50, le=5000)
    bloque_bootstrap: int = Field(12, ge=3, le=36)
    shap: bool = True
    reentrenar_con_validacion: bool = True
    sensibilidad_loso: bool = False
    semillas_extra: list[int] = Field(default_factory=list, max_length=5)
    etiqueta: str = Field("sistema_D", max_length=60)
    repetir: bool = False


def _run_out(r: ProtocolRun) -> dict:
    return {"run_id": r.run_id, "estado": r.status, "usuario": r.username, "version_entrada": r.input_version_id,
            "version_objetivo": r.target_version_id, "horizonte": r.horizon, "modelos": r.models, "semilla": r.seed,
            "configuracion": r.config, "resumen": r.summary, "error": r.error, "humo": r.is_smoke, "sintetico": r.is_synthetic,
            "modelo_registrado": r.model_version_id, "creado": r.created_at, "inicio": r.started_at, "fin": r.finished_at,
            "zona_horaria": "UTC", "versiones": r.versions}


@router.post("/ejecuciones", status_code=202)
def iniciar(body: RunIn, request: Request, p: Principal = Depends(require("protocolo:ejecutar")), db: Session = Depends(get_db)):
    _no_guest(p)
    malos = [m for m in body.modelos if m not in BASES + HIBRIDOS]
    if malos:
        raise HTTPException(422, f"Modelos no válidos: {malos}")
    if any(m in HIBRIDOS for m in body.modelos) and sum(m in BASES for m in body.modelos) < 2:
        raise HTTPException(422, "Los híbridos necesitan al menos dos modelos base")
    if any(not 2 <= int(v) <= 300 for v in body.ensayos.values()):
        raise HTTPException(422, "Ensayos por modelo: entre 2 y 300")
    if body.tabla_espacios:
        try:
            espacios_desde_tabla(body.tabla_espacios)
        except (ValueError, TypeError, KeyError) as e:
            raise HTTPException(422, f"Espacio de búsqueda inválido: {e}") from e
    ve, vo, vj = _version(db, body.version_entrada), _version(db, body.version_objetivo), _version(db, body.version_juez)
    _tabla(db, body)    # valida datos, partición y pliegues antes de encolar
    sha = (ve.sha256 or "") + "|" + (vo.sha256 if vo else "") + "|" + (vj.sha256 if vj else "")
    import hashlib
    data_sha = hashlib.sha256(sha.encode()).hexdigest()
    cfg = {**body.model_dump(exclude={"repetir"}), "data_sha256": data_sha}
    h = svc.config_hash(cfg)
    dup = db.execute(select(ProtocolRun).where(ProtocolRun.config_hash == h).order_by(ProtocolRun.id.desc())).scalars().first()
    if dup and dup.status in svc.ACTIVE:
        raise HTTPException(409, f"Ya hay una ejecución idéntica en curso ({dup.run_id})")
    if dup and dup.status == "completed" and not body.repetir:
        raise HTTPException(409, {"mensaje": f"Esta configuración ya se ejecutó ({dup.run_id}). Marque «repetir» para volver a "
                                             "ejecutarla: la prueba independiente se evaluaría otra vez.", "run_id": dup.run_id})
    humo = (min(body.ensayos.get(m, OPTUNA["ensayos"].get(m, 99)) for m in body.modelos if m in BASES) < UMBRAL_HUMO["ensayos"]
            if any(m in BASES for m in body.modelos) else False) or body.n_bootstrap < UMBRAL_HUMO["n_bootstrap"]
    run = ProtocolRun(run_id=str(uuid.uuid4()), user_id=p.user.id, username=p.user.username, roles=",".join(p.role_codes),
                      input_version_id=body.version_entrada, target_version_id=body.version_objetivo, data_sha256=data_sha,
                      horizon=body.particion.horizonte, models=body.modelos, seed=body.semilla, config=cfg, config_hash=h,
                      status="queued", is_synthetic=bool(ve.dataset.is_synthetic or (vo and vo.dataset.is_synthetic)
                                                         or (vj and vj.dataset.is_synthetic)),
                      is_smoke=bool(humo))
    db.add(run)
    db.commit()
    audit.record(module="protocolo", operation="protocolo_iniciado", user=p.user, correlation_id=_cid(request),
                 input_summary={"run_id": run.run_id, "version_entrada": body.version_entrada,
                                "version_objetivo": body.version_objetivo, "version_juez": body.version_juez,
                                "horizonte": body.particion.horizonte,
                                "modo": body.particion.modo, "embargo": body.particion.embargo, "modelos": body.modelos,
                                "ensayos": body.ensayos, "semilla": body.semilla, "humo": bool(humo), "data_sha256": data_sha})
    svc.launch_next()
    db.refresh(run)
    return _run_out(run)


@router.get("/ejecuciones")
def listar(p: Principal = Depends(require("protocolo:ver")), db: Session = Depends(get_db)):
    return [_run_out(r) for r in db.execute(select(ProtocolRun).order_by(ProtocolRun.id.desc()).limit(200)).scalars()]


def _get(db: Session, run_id: str) -> ProtocolRun:
    r = db.execute(select(ProtocolRun).where(ProtocolRun.run_id == run_id)).scalar()
    if r is None:
        raise HTTPException(404, "Ejecución no encontrada")
    return r


@router.get("/ejecuciones/{run_id}")
def detalle(run_id: str, p: Principal = Depends(require("protocolo:ver")), db: Session = Depends(get_db)):
    r = _get(db, run_id)
    out = {**_run_out(r), "progreso": svc.progress(run_id)}
    if r.status in svc.ACTIVE:
        out["resumen"] = None      # las métricas se publican solo al terminar
    return out


@router.post("/ejecuciones/{run_id}/cancelar")
def cancelar(run_id: str, request: Request, p: Principal = Depends(require("protocolo:ejecutar")), db: Session = Depends(get_db)):
    _no_guest(p)
    _get(db, run_id)
    st = svc.cancel(run_id)
    audit.record(module="protocolo", operation="protocolo_cancelacion_solicitada", user=p.user, correlation_id=_cid(request),
                 input_summary={"run_id": run_id}, output_summary={"estado": st})
    return {"estado": st}


def _finalizada(db: Session, run_id: str) -> tuple[ProtocolRun, object]:
    r = _get(db, run_id)
    if r.status != "completed":
        raise HTTPException(409, f"La ejecución está «{r.status}»: los resultados se publican al completarse")
    d = svc.results_dir(r)
    if d is None:
        raise HTTPException(409, "La ejecución no tiene carpeta de resultados")
    return r, d


@router.get("/ejecuciones/{run_id}/archivo/{nombre}")
def archivo(run_id: str, nombre: str, p: Principal = Depends(require("protocolo:ver")), db: Session = Depends(get_db)):
    if nombre not in ARCHIVOS:
        raise HTTPException(404, "Archivo no disponible")
    _, d = _finalizada(db, run_id)
    f = d / nombre
    if not f.exists():
        raise HTTPException(404, "El archivo no se generó en esta ejecución")
    if nombre.endswith(".json"):
        return json.loads(f.read_text(encoding="utf-8"))
    df = pd.read_csv(f)
    return json.loads(df.to_json(orient="split", date_format="iso"))


@router.get("/ejecuciones/{run_id}/zip")
def exportar(run_id: str, request: Request, p: Principal = Depends(require("protocolo:exportar")), db: Session = Depends(get_db)):
    r, d = _finalizada(db, run_id)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(d.rglob("*")):
            if f.is_file() and f.suffix in (".csv", ".json"):
                z.write(f, f.relative_to(d))
    audit.record(module="protocolo", operation="protocolo_exportado", user=p.user, correlation_id=_cid(request),
                 input_summary={"run_id": run_id, "data_sha256": r.data_sha256})
    return StreamingResponse(io.BytesIO(buf.getvalue()), media_type="application/zip",
                             headers={"Content-Disposition": f"attachment; filename=protocolo_{run_id[:8]}.zip"})


class RegistroIn(BaseModel):
    modelo: str | None = None


@router.post("/ejecuciones/{run_id}/registrar", status_code=201)
def registrar(run_id: str, body: RegistroIn, request: Request, p: Principal = Depends(require("protocolo:ejecutar", "modelos:ver")),
              db: Session = Depends(get_db)):
    _no_guest(p)
    r = _get(db, run_id)
    if r.is_synthetic and not _synth_ok():
        raise HTTPException(409, "Ejecución con datos sintéticos: no se registra en el catálogo")
    try:
        mv = svc.register(db, r, p.user, body.modelo)
    except ValueError as e:
        raise HTTPException(409, str(e)) from e
    audit.record(module="protocolo", operation="protocolo_modelo_registrado", user=p.user, correlation_id=_cid(request),
                 input_summary={"run_id": run_id, "modelo": body.modelo}, output_summary={"model_version_id": mv.id, "etapa": mv.stage,
                                                                                         "humo": r.is_smoke})
    return {"model_version_id": mv.id, "modelo": mv.model.name, "version": mv.version, "etapa": mv.stage,
            "aviso": "Registrado como candidato. Para usarlo en Predicción, promuévalo en «Monitoreo y MLOps»."
                     + (" Es una corrida de humo: no la promueva." if r.is_smoke else "")}
