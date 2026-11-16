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
from ml.nested import spaces as SP
from ml.nested.engine import PRIMARY, PRUNERS, SAMPLERS
from ml.nested.models import LABELS, MODELS, SPACES_DOC

router = APIRouter(prefix="/nested", tags=["Entrenamiento anidado 5×3"])


def _cid(r: Request):
    return getattr(r.state, "correlation_id", None)


def _show_synth() -> bool:
    from backend.services.datasets import synthetic_allowed
    return synthetic_allowed()


def _no_guest(p: Principal) -> None:
    if p.user.username == get_settings().guest_username:
        raise HTTPException(403, "El acceso de invitado es de sólo lectura: no puede iniciar ni cancelar entrenamientos")


@router.get("/options")
def options(p: Principal = Depends(require("anidado:ver"))):
    return {"modelos": {t: [{"id": m, "etiqueta": LABELS[m], "espacio": SPACES_DOC[t][m]} for m in ms] for t, ms in MODELS.items()},
            "metricas": PRIMARY, "horizontes": [1, 2, 4], "objetivos": D.TARGETS,
            "ensayos": {"prueba_rapida": [1, 2, 3], "evaluacion_predeterminado": 20, "rango_evaluacion": [5, 50]},
            "validacion": {"externos": 5, "internos": 3, "fraccion_validacion_externa": 0.5, "fraccion_validacion_interna": 0.4,
                           "purga": "fecha objetivo de entrenamiento < inicio de la validación (≥ horizonte)", "bloqueado_modo_cientifico": True},
            "samplers": SAMPLERS, "pruners": PRUNERS,
            "direccion": {"clasificacion": "maximizar", "regresion": "minimizar"},
            "espacios": {t: {m: SP.describe(t, m) for m in ms} for t, ms in MODELS.items()},
            "version_espacios": {t: {m: SP.space_version(t, m) for m in ms} for t, ms in MODELS.items()},
            "grilla_compatible": {t: {m: SP.grid_space(SP.spec(t, m))[1] for m in ms} for t, ms in MODELS.items()},
            "costo_ajustes_por_ensayo": "modelos × 5 externos × 3 internos × ensayos (+ 3 ajustes de umbral en clasificación + 1 reentrenamiento por pliegue)"}


SENSIBILIDAD = {"distancia": "sensibilidad", "mismo_punto": "sensibilidad_pluviometros"}


@router.get("/sensibilidad")
def sensibilidad(p: Principal = Depends(require("anidado:ver"))):
    """Resúmenes del análisis de sensibilidad a la fuente (sólo lectura). Rutas fijas del servidor: no se aceptan rutas
    del cliente. Oculto al invitado porque usa datos de ANA descargados con la cuenta del usuario."""
    if p.user.username == get_settings().guest_username:
        raise HTTPException(403, "El análisis de sensibilidad usa datos de ANA y no está disponible para el acceso de invitado")
    out = {}
    for key, folder in SENSIBILIDAD.items():
        f = get_settings().artifacts_dir / folder / "resumen.json"
        try:
            out[key] = json.loads(f.read_text(encoding="utf-8")) if f.is_file() else None
        except (OSError, ValueError):
            out[key] = None
    return out


# ---------------------------------------------------------------- ejecutar el análisis con un dataset nuevo (botón)
def _sens_dir():
    return get_settings().artifacts_dir / "sensibilidad"


def _sens_script():
    from pathlib import Path
    return Path(__file__).resolve().parents[2] / "scripts" / "sensibilidad.py"


def _scenarios() -> dict[str, str]:
    """Escenarios vigentes: los base del script más los agregados desde la app (persistentes)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("_sens_script", _sens_script())
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = {k: v[0] for k, v in mod.SCENARIOS.items()}
    f = _sens_dir() / "escenarios_extra.json"
    try:
        out.update(json.loads(f.read_text(encoding="utf-8")) if f.is_file() else {})
    except (OSError, ValueError):
        pass
    return out


def _sens_status() -> dict:
    f = _sens_dir() / "ejecucion.json"
    try:
        st = json.loads(f.read_text(encoding="utf-8")) if f.is_file() else {}
    except (OSError, ValueError):
        st = {}
    if st.get("estado") in ("iniciando", "en_curso") and st.get("pid"):
        import psutil
        if not psutil.pid_exists(int(st["pid"])):
            st |= {"estado": "error", "mensaje": "El proceso del análisis terminó inesperadamente (¿se reinició el equipo?). Puede volver a ejecutarlo."}
    return st


def _sens_guard(p: Principal) -> None:
    if p.user.username == get_settings().guest_username:
        raise HTTPException(403, "El análisis de sensibilidad usa datos de ANA y no está disponible para el acceso de invitado")


@router.get("/sensibilidad/estado")
def sensibilidad_estado(p: Principal = Depends(require("anidado:ver"))):
    """Estado de la última ejecución lanzada desde la app y avance de cada entrenamiento del escenario nuevo."""
    _sens_guard(p)
    st = _sens_status()
    prog = {}
    esc = st.get("escenario")
    if esc:
        for task in ("regresion", "clasificacion"):
            p_, fin = 0.0, False
            for ev in (_sens_dir() / f"{esc}_{task}").glob("*/events.jsonl"):
                for line in ev.read_text(encoding="utf-8", errors="ignore").splitlines()[-200:]:
                    try:
                        e = json.loads(line)
                    except ValueError:
                        continue
                    p_ = max(p_, float(e.get("progreso") or 0))
                    fin = fin or "run_finished" in line
            prog[task] = 1.0 if fin else round(p_, 3)
    return {"ejecucion": st, "avance": prog, "escenarios": _scenarios()}


@router.get("/sensibilidad/candidatos")
def sensibilidad_candidatos(p: Principal = Depends(require("anidado:ver")), db: Session = Depends(get_db)):
    """Datasets REALES que aún no son escenarios del análisis (última versión de cada uno)."""
    _sens_guard(p)
    from backend.models.entities import Dataset
    names = set(_scenarios().values())
    out = []
    for d in db.execute(select(Dataset).order_by(Dataset.id)).scalars():
        if d.is_synthetic or not d.versions or d.name in names:
            continue
        v = d.versions[-1]
        out.append({"version_id": v.id, "nombre": f"{d.name} v{v.version}", "filas": v.n_rows, "desde": v.date_start, "hasta": v.date_end,
                    "activo": d.is_active})
    return out


class SensRunIn(BaseModel):
    version_id: int
    ensayos: int = Field(10, ge=5, le=20)


@router.post("/sensibilidad/ejecutar", status_code=202)
def sensibilidad_ejecutar(body: SensRunIn, request: Request, p: Principal = Depends(require("anidado:ejecutar", "modelos:ejecutar")),
                          db: Session = Depends(get_db)):
    """Agrega un dataset real como escenario nuevo y lo compara contra los actuales en segundo plano. Reutiliza los
    escenarios ya entrenados; no modifica el dataset activo ni los releases."""
    _sens_guard(p)
    import subprocess
    import sys
    st = _sens_status()
    if st.get("estado") in ("iniciando", "en_curso"):
        raise HTTPException(409, f"Ya hay un análisis en curso con «{st.get('dataset')}»; espere a que termine")
    dv = db.get(DatasetVersion, body.version_id)
    if dv is None:
        raise HTTPException(404, "Versión de dataset no encontrada")
    if dv.dataset.is_synthetic:
        raise HTTPException(409, "Los datasets SINTÉTICOS no se usan en el análisis de sensibilidad")
    if dv.dataset.name in set(_scenarios().values()):
        raise HTTPException(409, "Ese dataset ya forma parte del análisis de sensibilidad")
    d = _sens_dir()
    d.mkdir(parents=True, exist_ok=True)
    log = open(d / "log_ejecucion_app.txt", "w", encoding="utf-8")
    flags = (subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP) if sys.platform == "win32" else 0
    proc = subprocess.Popen([sys.executable, str(_sens_script()), "agregar", "--version-id", str(dv.id), "--ensayos", str(body.ensayos)],
                            stdout=log, stderr=subprocess.STDOUT, cwd=str(_sens_script().parents[1]), creationflags=flags,
                            start_new_session=sys.platform != "win32")
    status = {"estado": "iniciando", "pid": proc.pid, "dataset": dv.dataset.name, "version_id": dv.id, "ensayos": body.ensayos,
              "usuario": p.user.username, "inicio": datetime.now(timezone.utc).isoformat(), "fin": None, "mensaje": "Iniciando"}
    (d / "ejecucion.json").write_text(json.dumps(status, ensure_ascii=False, indent=1), encoding="utf-8")
    audit.record(module="anidado", operation="sensibilidad_ejecutar", user=p.user, correlation_id=_cid(request),
                 input_summary={"version_id": dv.id, "dataset": dv.dataset.name, "ensayos": body.ensayos}, output_summary={"pid": proc.pid})
    return status


@router.get("/datasets")
def datasets(p: Principal = Depends(require("anidado:ver")), db: Session = Depends(get_db)):
    spi = [{"fuente": "spi", "id": v.id, "nombre": f"{v.dataset.name} v{v.version}", "sha256": v.sha256, "sintetico": v.dataset.is_synthetic,
            "frecuencia": "mensual", "filas": v.n_rows, "desde": v.date_start, "hasta": v.date_end, "activo": v.dataset.is_active}
           for v in db.execute(select(DatasetVersion).order_by(DatasetVersion.id)).scalars()]
    hyd = [{"fuente": "caudal", "id": h.id, "nombre": h.name, "sha256": h.sha256, "sintetico": h.is_synthetic,
            "frecuencia": "semanal" if h.frequency == "W" else "mensual", "filas": h.n_rows, "desde": h.date_start, "hasta": h.date_end,
            "estaciones": h.stations, "organizacion": h.organization, "url": h.url, "licencia": h.license}
           for h in db.execute(select(HydroDataset).order_by(HydroDataset.id)).scalars()]
    for d in spi + hyd:
        d["ejecutable"] = _show_synth() or not d["sintetico"]
        if not d["ejecutable"]:
            d["nombre"] += " · SINTÉTICO (no ejecutable)"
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
    from backend.services.datasets import SYNTHETIC_BLOCKED, synthetic_allowed
    if not synthetic_allowed():
        raise HTTPException(403, SYNTHETIC_BLOCKED)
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
        from backend.services.datasets import SYNTHETIC_BLOCKED, synthetic_allowed
        if dv.dataset.is_synthetic and not synthetic_allowed():
            raise HTTPException(409, SYNTHETIC_BLOCKED)
        return load_observations(db, dv.id), dv.sha256, "MS", dv.dataset.is_synthetic
    h = db.get(HydroDataset, dataset_id)
    if h is None:
        raise HTTPException(404, "Serie hidrométrica no encontrada")
    import pandas as pd
    path = get_settings().datasets_dir / h.file_path
    if hashlib.sha256(path.read_bytes()).hexdigest() != h.sha256:
        raise HTTPException(409, "La huella SHA-256 del archivo no coincide con la registrada")
    from backend.services.datasets import SYNTHETIC_BLOCKED, synthetic_allowed
    if h.is_synthetic and not synthetic_allowed():
        raise HTTPException(409, SYNTHETIC_BLOCKED)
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
    sampler: str = Field("tpe", pattern="^(tpe|random|grid)$")
    pruner: str = Field("none", pattern="^(none|median)$")
    pruner_min_trials: int = Field(5, ge=0, le=50)
    pruner_warmup: int = Field(0, ge=0, le=2)
    space_overrides: dict | None = None          # {modelo: {parametro: {low, high} | {choices}}}; sólo estrecha
    persist_studies: bool = True
    resume: bool = False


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
    ov = body.space_overrides or {}
    if ov and not set(ov) <= set(body.models):
        raise HTTPException(422, f"space_overrides debe indicarse por modelo seleccionado: {sorted(set(ov) - set(body.models))}")
    for m in body.models:
        try:
            sp = SP.spec(body.task, m, ov.get(m))
        except (ValueError, TypeError) as e:
            raise HTTPException(422, f"Espacio de {m}: {e}") from e
        if body.sampler == "grid":
            g, why = SP.grid_space(sp)
            if g is None:
                raise HTTPException(422, f"GridSampler incompatible con {LABELS[m]}: {why}. Use TPE o Random, o acote el espacio a valores discretos.")
    _, sha, _, synth = _load(db, body.source, body.dataset_id)
    cfg = {**body.model_dump(exclude={"repetir"}), "dataset_sha256": sha}
    run_id = str(uuid.uuid4())
    dup = db.execute(select(NestedRun).where(NestedRun.config_hash == svc.config_hash(cfg)).order_by(NestedRun.id.desc())).scalars().first()
    if dup and dup.status in svc.ACTIVE:
        raise HTTPException(409, f"Ya hay una ejecución idéntica en curso ({dup.run_id})")
    if dup and dup.status == "completed" and not body.repetir and not body.resume:
        raise HTTPException(409, {"mensaje": f"Esta configuración ya se ejecutó ({dup.run_id}). Marque «repetir» para volver a ejecutarla.",
                                  "run_id": dup.run_id})
    if body.persist_studies:
        from ml.nested.cli import default_storage, existing_studies, study_name
        names = [study_name(sha, body.task, body.target, body.horizon, m, k, SP.space_version(body.task, m, ov.get(m)), body.primary_metric, body.seed)
                 for m in body.models for k in range(1, 6)]
        have = existing_studies(default_storage(), names)
        if body.resume and not have:
            raise HTTPException(422, "No hay estudios Optuna previos con esta configuración: no hay nada que reanudar")
        if have and not body.resume:
            if not body.repetir:
                raise HTTPException(409, {"mensaje": f"Ya existen {len(have)} estudios Optuna con esta configuración. Marque «reanudar» para continuarlos "
                                                     "o «repetir» para crear estudios nuevos etiquetados.", "estudios": have[:5]})
            cfg["study_tag"] = run_id.split("-")[0]
    h = svc.config_hash(cfg)
    run =NestedRun(run_id=run_id, user_id=p.user.id, username=p.user.username, roles=",".join(p.role_codes), source=body.source,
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
    active = r.status in svc.ACTIVE
    out = {**_run_out(r), "progreso": svc.progress(run_id, active=active)}
    if active:
        out["resumen"] = None                     # las métricas externas se publican sólo al terminar
    if resultados and r.results_path and not active:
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


# --------------------------------------------------------------------------- Fase 3: evaluación (sólo lectura de resultados guardados)
class EvalIn(BaseModel):
    threshold_mode: str = Field("registrado", pattern="^(registrado|sensibilidad)$")
    threshold: float | None = None
    positive: int = Field(1, ge=0, le=1)
    average: str = Field("macro", pattern="^(macro|micro|weighted)$")
    summary: str = Field("pliegue", pattern="^(pliegue|estacion|temporada|agregado)$")
    models: list[str] | None = None


def _finished_results(db: Session, run_id: str) -> tuple[NestedRun, dict]:
    from pathlib import Path
    r = _get(db, run_id)
    if r.status not in ("completed", "cancelled"):
        raise HTTPException(409, f"La ejecución está «{r.status}»: sólo se evalúan ejecuciones finalizadas")
    if not r.results_path or not Path(r.results_path).exists():
        raise HTTPException(409, "La ejecución no tiene resultados guardados")
    return r, json.loads(Path(r.results_path).read_text(encoding="utf-8"))


def _evaluate(db: Session, run_id: str, body: EvalIn) -> tuple[NestedRun, dict]:
    from ml.evaluation.nested_eval import evaluate_cached
    r, res = _finished_results(db, run_id)
    if body.threshold_mode == "sensibilidad" and body.threshold is None:
        raise HTTPException(422, "Indique el umbral para el análisis de sensibilidad")
    if r.task == "regresion" and body.threshold_mode != "registrado":
        raise HTTPException(422, "El umbral sólo aplica a clasificación")
    out = evaluate_cached(res, threshold_mode=body.threshold_mode, threshold=body.threshold, positive=body.positive, average=body.average,
                          summary=body.summary, models=body.models)
    return r, out


@router.post("/evaluation/{run_id}")
def evaluation(run_id: str, body: EvalIn, request: Request, p: Principal = Depends(require("anidado:ver")), db: Session = Depends(get_db)):
    try:
        r, out = _evaluate(db, run_id, body)
    except HTTPException:
        raise
    except Exception as e:  # noqa: BLE001 – mensaje seguro al usuario, detalle técnico al log/bitácora
        import logging
        logging.getLogger(__name__).exception("Fallo de evaluación %s", run_id)
        audit.record(module="anidado", operation="evaluacion_error", status="ERROR", user=p.user, correlation_id=_cid(request),
                     input_summary={"run_id": run_id}, result=f"{type(e).__name__}: {str(e)[:300]}")
        raise HTTPException(500, "No se pudo evaluar la ejecución; el detalle técnico quedó registrado") from e
    if out.get("cache") == "calculada":
        audit.record(module="anidado", operation="evaluacion_iniciada", user=p.user, correlation_id=_cid(request),
                     input_summary={"run_id": run_id, "dataset_sha256": r.dataset_sha256, **body.model_dump()},
                     output_summary={"pliegues_evaluables": out["integridad"]["pliegues_evaluables"], "exploratorio": out["sensibilidad_exploratoria"]})
    return out


@router.post("/evaluation/{run_id}/save", status_code=201)
def save_evaluation(run_id: str, body: EvalIn, request: Request, p: Principal = Depends(require("anidado:crear")), db: Session = Depends(get_db)):
    from backend.models.entities import NestedEvaluation
    from ml.nested.artifacts import versions
    _no_guest(p)
    r, out = _evaluate(db, run_id, body)
    ev = NestedEvaluation(run_id=run_id, dataset_sha256=r.dataset_sha256, config=body.model_dump(), config_key=out.get("clave_cache", ""),
                          results={k: out[k] for k in ("integridad", "por_pliegue", "resumen", "estadistica", "ranking", "completitud", "advertencias",
                                                       "configuracion_fase2", "configuracion_evaluacion")},
                          statistical_methods=out["estadistica"]["pliegues"]["metodo"], exploratory=out["sensibilidad_exploratoria"],
                          is_synthetic=out["sintetico"], versions=versions(), user_id=p.user.id)
    db.add(ev)
    db.commit()
    audit.record(module="anidado", operation="evaluacion_guardada", user=p.user, correlation_id=_cid(request),
                 input_summary={"run_id": run_id, "dataset_sha256": r.dataset_sha256}, output_summary={"evaluacion_id": ev.id})
    return {"id": ev.id, "run_id": run_id}


@router.get("/evaluations")
def list_evaluations(run_id: str | None = None, p: Principal = Depends(require("anidado:ver")), db: Session = Depends(get_db)):
    from backend.models.entities import NestedEvaluation
    q = select(NestedEvaluation).order_by(NestedEvaluation.id.desc())
    if run_id:
        q = q.where(NestedEvaluation.run_id == run_id)
    return [{"id": e.id, "run_id": e.run_id, "dataset_sha256": e.dataset_sha256, "config": e.config, "exploratorio": e.exploratory,
             "sintetico": e.is_synthetic, "creado": e.created_at, "metodo": e.statistical_methods} for e in db.execute(q.limit(200)).scalars()]


@router.post("/evaluation/{run_id}/report.{fmt}")
def evaluation_report(run_id: str, fmt: str, body: EvalIn, request: Request, p: Principal = Depends(require("anidado:exportar")),
                      db: Session = Depends(get_db)):
    from ml.evaluation.eval_outputs import document
    from reporting.builder import render_docx, render_pdf, render_xlsx
    if fmt not in ("pdf", "docx", "xlsx"):
        raise HTTPException(422, "Formato: pdf, docx o xlsx")
    r, out = _evaluate(db, run_id, body)
    doc = document(out, p.user.full_name, get_settings().app_version)
    data = {"pdf": render_pdf, "docx": render_docx, "xlsx": render_xlsx}[fmt](doc)
    mime = {"pdf": "application/pdf", "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"}[fmt]
    audit.record(module="anidado", operation="exportar_reporte_evaluacion", user=p.user, correlation_id=_cid(request),
                 input_summary={"run_id": run_id, "formato": fmt, "dataset_sha256": r.dataset_sha256, **body.model_dump()})
    return StreamingResponse(io.BytesIO(data), media_type=mime, headers={"Content-Disposition": f"attachment; filename=evaluacion_{run_id[:8]}.{fmt}"})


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
