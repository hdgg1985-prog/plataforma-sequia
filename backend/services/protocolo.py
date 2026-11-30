"""Orquestación del protocolo 70/15/15 en un proceso externo (CLI ``ml.protocolo.cli``).

Mismo patrón que el entrenamiento anidado: ``subprocess.Popen`` con lista de argumentos (sin ``shell``), una ejecución a
la vez con cola, cancelación mediante el archivo ``CANCELAR``, recuperación de huérfanos al iniciar la API y bitácora de
cada transición. El registro del modelo elegido en el catálogo (Experimento → Modelo → Versión «candidato») es una
acción explícita del usuario: nunca se despliega en producción de forma automática.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import subprocess
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import func, select

from backend.audit import service as audit
from backend.core.config import ROOT_DIR, get_settings
from backend.core.database import session_scope
from backend.models.entities import (Experiment, Hyperparameter, Metric, MLModel, ModelVersion, ProtocolRun, User)

log = logging.getLogger(__name__)
_lock = threading.Lock()
_procs: dict[str, subprocess.Popen] = {}
ACTIVE = ("queued", "running")
CLAVES_HASH = ("version_entrada", "version_objetivo", "version_juez", "data_sha256", "fin_periodo", "particion", "cv", "modelos", "ensayos",
               "semilla", "seleccion", "tabla_espacios", "n_bootstrap", "bloque_bootstrap", "reentrenar_con_validacion")


def runs_dir() -> Path:
    d = get_settings().artifacts_dir / "protocolo"
    d.mkdir(parents=True, exist_ok=True)
    return d


def config_hash(cfg: dict) -> str:
    d = {k: cfg.get(k) for k in CLAVES_HASH}
    return hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()


def _args(run: ProtocolRun) -> list[str]:
    return [sys.executable, "-m", "ml.protocolo.cli", "ejecutar", "--run-id", run.run_id, "--dir", str(runs_dir() / run.run_id)]


def launch_next() -> None:
    with _lock:
        with session_scope() as db:
            if db.execute(select(ProtocolRun).where(ProtocolRun.status == "running")).first():
                return
            run = db.execute(select(ProtocolRun).where(ProtocolRun.status == "queued").order_by(ProtocolRun.id)).scalars().first()
            if run is None:
                return
            d = runs_dir() / run.run_id
            d.mkdir(parents=True, exist_ok=True)
            (d / "config.json").write_text(json.dumps(run.config, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
            env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
            out = open(d / "stdout.log", "w", encoding="utf-8")
            err = open(d / "stderr.log", "w", encoding="utf-8")
            p = subprocess.Popen(_args(run), cwd=str(ROOT_DIR), stdout=out, stderr=err, stdin=subprocess.DEVNULL, env=env,
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            out.close()
            err.close()
            run.status, run.pid, run.started_at, run.run_dir = "running", p.pid, datetime.now(timezone.utc), str(d)
            rid = run.run_id
        _procs[rid] = p
    threading.Thread(target=_watch, args=(rid, p), daemon=True, name=f"protocolo-{rid[:8]}").start()


def _watch(run_id: str, p: subprocess.Popen) -> None:
    code = p.wait()
    _procs.pop(run_id, None)
    try:
        finalize(run_id, code)
    except Exception:  # noqa: BLE001
        log.exception("No se pudo finalizar la ejecución del protocolo %s", run_id)
    launch_next()


def read_result(run_id: str) -> dict:
    f = runs_dir() / run_id / "resultado.json"
    if not f.exists():
        return {}
    try:
        return json.loads(f.read_text(encoding="utf-8"))
    except ValueError:
        return {}


def json_limpio(o):
    """JSONB de PostgreSQL no admite NaN ni infinitos (p. ej., Friedman con menos de 3 modelos): se guardan como null."""
    if isinstance(o, dict):
        return {k: json_limpio(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [json_limpio(v) for v in o]
    if isinstance(o, float) and (o != o or o in (float("inf"), float("-inf"))):
        return None
    return o


def finalize(run_id: str, code: int) -> None:
    res = json_limpio(read_result(run_id))
    with session_scope() as db:
        run = db.execute(select(ProtocolRun).where(ProtocolRun.run_id == run_id)).scalar()
        if run is None:
            return
        estado = res.get("estado")
        run.status = ("completed" if code == 0 and estado == "completado" else
                      "cancelled" if code == 3 or estado == "cancelado" else "failed")
        run.finished_at = datetime.now(timezone.utc)
        run.summary = res.get("resumen") or {}
        run.versions = res.get("versiones") or {}
        if run.status == "failed":
            run.error = (res.get("error") or f"El proceso terminó con código {code}; revise stderr.log")[:2000]
        elif run.status == "cancelled":
            run.error = res.get("motivo") or "cancelado"
        user = db.get(User, run.user_id) if run.user_id else None
        info = {"run_id": run_id, "estado": run.status, "ganador": (run.summary or {}).get("ganador"),
                "humo": run.is_smoke, "data_sha256": run.data_sha256}
        status = run.status
    op = {"completed": "protocolo_finalizado", "cancelled": "protocolo_cancelado"}.get(status, "protocolo_fallido")
    audit.record(module="protocolo", operation=op, status="EXITO" if status != "failed" else "ERROR", user=user,
                 output_summary=info, result=None if status != "failed" else (res.get("error") or "")[:500])


def cancel(run_id: str) -> str:
    with session_scope() as db:
        run = db.execute(select(ProtocolRun).where(ProtocolRun.run_id == run_id)).scalar()
        if run is None:
            raise LookupError("Ejecución no encontrada")
        if run.status == "queued":
            run.status, run.finished_at, run.error = "cancelled", datetime.now(timezone.utc), "cancelado antes de iniciar"
            return "cancelled"
        if run.status != "running":
            return run.status
    (runs_dir() / run_id / "CANCELAR").write_text("1", encoding="utf-8")
    return "cancelando"


def shutdown() -> None:
    for rid, p in list(_procs.items()):
        try:
            (runs_dir() / rid / "CANCELAR").write_text("1", encoding="utf-8")
            p.terminate()
            p.wait(timeout=10)
        except Exception:  # noqa: BLE001
            try:
                p.kill()
            except Exception:  # noqa: BLE001
                pass


def recover() -> int:
    n = 0
    with session_scope() as db:
        for run in db.execute(select(ProtocolRun).where(ProtocolRun.status.in_(ACTIVE))).scalars():
            if run.run_id in _procs:
                continue
            run.status, run.finished_at = "failed", datetime.now(timezone.utc)
            run.error = "Interrumpida: la API se reinició durante la ejecución"
            n += 1
    if n:
        audit.record(module="protocolo", operation="recuperar_ejecuciones_huerfanas", output_summary={"ejecuciones": n})
    return n


def read_events(run_id: str) -> list[dict]:
    f = runs_dir() / run_id / "events.jsonl"
    if not f.exists():
        return []
    out = []
    for line in f.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


def progress(run_id: str) -> dict:
    ev = read_events(run_id)
    last = next((e for e in reversed(ev) if e.get("tipo") == "progreso"), None)
    tabla = next((e for e in ev if e.get("tipo") == "tabla"), None)
    return {"ultimo": last, "tabla": tabla, "n_eventos": len(ev)}


def results_dir(run: ProtocolRun) -> Path | None:
    if not run.run_dir:
        return None
    d = Path(run.run_dir).resolve() / "resultados"
    base = runs_dir().resolve()
    return d if d.is_dir() and base in d.parents else None


# --------------------------------------------------------------------------- catálogo de modelos
def register(db, run: ProtocolRun, user: User, modelo: str | None = None) -> ModelVersion:
    """Registra un modelo de la ejecución como versión «candidato» (lo promueve después Monitoreo y MLOps)."""
    from ml.inference.predictor import file_sha256
    from ml.protocolo.espacios import ETIQUETAS, HIBRIDOS
    res = read_result(run.run_id)
    if run.status != "completed" or not res.get("bundles"):
        raise ValueError("La ejecución no terminó correctamente: no hay modelos que registrar")
    nombre = modelo or res["resumen"]["ganador"]
    art = res["bundles"].get(nombre)
    if art is None:
        raise ValueError(f"Modelo desconocido en la ejecución: {nombre}")
    if file_sha256(art["ruta"]) != art["sha256"]:
        raise ValueError("La huella SHA-256 del artefacto no coincide: posible alteración")
    resumen = json.loads((Path(res["carpeta_resultados"]) / "resumen.json").read_text(encoding="utf-8"))
    exp = Experiment(name=f"Protocolo 70/15/15 · h={run.horizon} · {run.run_id[:8]}", task="regresion", horizon=run.horizon,
                     dataset_version_id=run.input_version_id, status="FINALIZADO", progress=1.0,
                     config={**run.config, "objetivo_version_id": run.target_version_id, "protocolo_run_id": run.run_id,
                             "origen": "protocolo_701515"},
                     results_path=str(Path(res["carpeta_resultados"]) / "resumen.json"), summary=json_limpio(res.get("resumen") or {}),
                     created_by=user.id, started_at=run.started_at, finished_at=run.finished_at)
    db.add(exp)
    db.flush()
    alg = f"protocolo_{nombre}"
    m = db.execute(select(MLModel).where(MLModel.algorithm == alg, MLModel.task == "regresion", MLModel.horizon == run.horizon)).scalar()
    if m is None:
        m = MLModel(name=f"Protocolo 70/15/15 – {ETIQUETAS[nombre]}", algorithm=alg,
                    family="hibrido" if nombre in HIBRIDOS else "individual", task="regresion", horizon=run.horizon)
        db.add(m)
        db.flush()
    ver = (db.execute(select(func.max(ModelVersion.version)).where(ModelVersion.model_id == m.id)).scalar() or 0) + 1
    from ml.preprocessing.features import FEATURES
    mv = ModelVersion(model_id=m.id, experiment_id=exp.id, version=ver, artifact_path=art["ruta"], sha256=art["sha256"],
                      stage="candidato", is_winner=nombre == res["resumen"]["ganador"], feature_names=FEATURES,
                      extra=json_limpio({"protocolo_run_id": run.run_id, "fin_ajuste_spi": res.get("fin_ajuste_spi"),
                                         "calibracion": resumen["calibracion"][nombre], "humo": run.is_smoke}))
    db.add(mv)
    db.flush()
    for k, v in (resumen["modelos"][nombre].get("mejores_params") or {}).items():
        db.add(Hyperparameter(model_version_id=mv.id, name=k, value=json.dumps(v)))
    for split, clave in (("validacion", "metricas_validacion"), ("prueba", "metricas_prueba")):
        met = resumen[clave][nombre]
        for k, v in met.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool) and v == v and abs(v) != float("inf"):
                ci = (met.get("ss_ic95") if k == "ss_climatologia" else met.get(f"{k}_ic95")) if split == "prueba" else None
                db.add(Metric(model_version_id=mv.id, split=split, name=k[:60], value=float(v),
                              ci_low=ci[0] if isinstance(ci, list) else None, ci_high=ci[1] if isinstance(ci, list) else None))
    if mv.is_winner:
        run.model_version_id = mv.id
    db.commit()
    return mv
