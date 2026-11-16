"""Orquestación de ejecuciones anidadas en un proceso externo (CLI ``ml.nested.cli``).

* ``subprocess.Popen`` con lista de argumentos (nunca ``shell=True``); sin credenciales ni datos en la
  línea de comandos: el proceso carga el dataset por su ID.
* stdout (JSON Lines) y stderr se guardan por separado en la carpeta del ``run_id``.
* Una sola ejecución a la vez (CPU intensiva); las demás quedan en cola (``queued``).
* Cancelación controlada mediante el archivo ``CANCELAR`` (el proceso se detiene entre ensayos/pliegues).
* Al apagar la API se terminan los procesos hijos; al iniciar se marcan como fallidos los que quedaron huérfanos.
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

from sqlalchemy import select

from backend.audit import service as audit
from backend.core.config import ROOT_DIR, get_settings
from backend.core.database import session_scope
from backend.models.entities import NestedRun, User

log = logging.getLogger(__name__)
_lock = threading.Lock()
_procs: dict[str, subprocess.Popen] = {}
ACTIVE = ("queued", "running")


def runs_dir() -> Path:
    d = get_settings().artifacts_dir / "anidado"
    d.mkdir(parents=True, exist_ok=True)
    return d


def config_hash(cfg: dict) -> str:
    keys = ("source", "dataset_id", "dataset_sha256", "task", "target", "horizon", "models", "trials", "seed", "primary_metric",
            "threshold_rule", "recall_min")
    opt = ("sampler", "pruner", "pruner_min_trials", "pruner_warmup", "space_overrides")   # Fase 7: sólo si difieren del valor por defecto
    d = {k: cfg.get(k) for k in keys}
    defaults = {"sampler": "tpe", "pruner": "none", "pruner_min_trials": 5, "pruner_warmup": 0, "space_overrides": None}
    d.update({k: cfg.get(k) for k in opt if cfg.get(k, defaults[k]) != defaults[k]})
    return hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()


def _args(run: NestedRun) -> list[str]:
    c = run.config
    a = [sys.executable, "-m", "ml.nested.cli", "train-nested", "--source", run.source, "--dataset-id", str(run.dataset_id),
         "--task", run.task, "--target", run.target, "--horizon", str(run.horizon), "--model", ",".join(run.models),
         "--outer-splits", "5", "--inner-splits", "3", "--trials", str(run.trials), "--seed", str(run.seed),
         "--primary-metric", run.primary_metric, "--threshold-rule", c.get("threshold_rule", "balanced_accuracy"),
         "--recall-min", str(c.get("recall_min", 0.7)), "--n-jobs", str(c.get("n_jobs", 1)), "--run-id", run.run_id,
         "--out-dir", str(runs_dir())]
    if c.get("time_budget_min"):
        a += ["--time-budget-min", str(c["time_budget_min"])]
    a += ["--sampler", c.get("sampler", "tpe"), "--pruner", c.get("pruner", "none"), "--pruner-min-trials", str(int(c.get("pruner_min_trials", 5))),
          "--pruner-warmup", str(int(c.get("pruner_warmup", 0)))]
    if c.get("space_overrides"):
        a += ["--space-overrides", json.dumps(c["space_overrides"], separators=(",", ":"))]
    if c.get("persist_studies"):
        a.append("--persist-studies")
    if c.get("resume"):
        a.append("--resume")
    if c.get("study_tag"):
        a += ["--study-tag", str(c["study_tag"])]
    return a


def launch_next() -> None:
    """Inicia la siguiente ejecución en cola si no hay otra corriendo."""
    with _lock:
        with session_scope() as db:
            if db.execute(select(NestedRun).where(NestedRun.status == "running")).first():
                return
            run = db.execute(select(NestedRun).where(NestedRun.status == "queued").order_by(NestedRun.id)).scalars().first()
            if run is None:
                return
            d = runs_dir() / run.run_id
            d.mkdir(parents=True, exist_ok=True)
            env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
            out = open(d / "stdout.jsonl", "w", encoding="utf-8")
            err = open(d / "stderr.log", "w", encoding="utf-8")
            p = subprocess.Popen(_args(run), cwd=str(ROOT_DIR), stdout=out, stderr=err, stdin=subprocess.DEVNULL, env=env,
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            out.close()
            err.close()
            run.status, run.pid, run.started_at = "running", p.pid, datetime.now(timezone.utc)
            run.log_path = str(d / "stderr.log")
            run.results_path = str(d / "results.json")
            rid = run.run_id
        _procs[rid] = p
    threading.Thread(target=_watch, args=(rid, p), daemon=True, name=f"anidado-{rid[:8]}").start()


def _watch(run_id: str, p: subprocess.Popen) -> None:
    code = p.wait()
    _procs.pop(run_id, None)
    try:
        finalize(run_id, code)
    except Exception:  # noqa: BLE001
        log.exception("No se pudo finalizar la ejecución anidada %s", run_id)
    launch_next()


def compact_summary(res: dict) -> dict:
    out = {"modelos": {}, "comparacion": res.get("comparacion", []), "advertencias": res.get("advertencias", []), "datos": res.get("datos", {})}
    for m, rec in (res.get("modelos") or {}).items():
        out["modelos"][m] = {"etiqueta": rec.get("etiqueta"), "estado": rec.get("estado"), "motivo": rec.get("motivo"),
                             "pliegues": len(rec.get("pliegues", [])), "resumen": rec.get("resumen", {})}
    return out


def finalize(run_id: str, code: int) -> None:
    d = runs_dir() / run_id
    res = {}
    if (d / "results.json").exists():
        try:
            res = json.loads((d / "results.json").read_text(encoding="utf-8"))
        except ValueError:
            res = {}
    with session_scope() as db:
        run = db.execute(select(NestedRun).where(NestedRun.run_id == run_id)).scalar()
        if run is None:
            return
        state = res.get("estado")
        run.status = "completed" if code == 0 and state == "completado" else "cancelled" if code == 3 or state == "cancelado" else "failed"
        run.finished_at = datetime.now(timezone.utc)
        run.folds_done = sum(len(r.get("pliegues", [])) for r in (res.get("modelos") or {}).values())
        run.summary = compact_summary(res)
        run.versions = res.get("versiones", {})
        if run.status == "failed":
            run.error = (res.get("error") or f"El proceso terminó con código {code}; revise stderr.log")[:2000]
        elif run.status == "cancelled":
            run.error = res.get("motivo") or "cancelado"
        user = db.get(User, run.user_id) if run.user_id else None
        info = {"run_id": run_id, "estado": run.status, "pliegues_completados": run.folds_done, "dataset_sha256": run.dataset_sha256}
        status = run.status
    op = {"completed": "entrenamiento_anidado_finalizado", "cancelled": "entrenamiento_anidado_cancelado"}.get(status, "entrenamiento_anidado_fallido")
    audit.record(module="anidado", operation=op, status="EXITO" if status != "failed" else "ERROR", user=user, output_summary=info,
                 result=None if status != "failed" else (res.get("error") or "")[:500])


def cancel(run_id: str) -> str:
    with session_scope() as db:
        run = db.execute(select(NestedRun).where(NestedRun.run_id == run_id)).scalar()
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
    """Termina los procesos hijos al apagar la API (sin huérfanos)."""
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
    """Al iniciar: ejecuciones activas sin proceso vivo → fallidas (se conservan sus eventos y resultados parciales)."""
    n = 0
    with session_scope() as db:
        for run in db.execute(select(NestedRun).where(NestedRun.status.in_(ACTIVE))).scalars():
            if run.run_id in _procs:
                continue
            run.status, run.finished_at = "failed", datetime.now(timezone.utc)
            run.error = "Interrumpida: la API se reinició durante la ejecución (los pliegues completados se conservan en events.jsonl)"
            n += 1
    if n:
        audit.record(module="anidado", operation="recuperar_ejecuciones_huerfanas", output_summary={"ejecuciones": n})
    return n


def read_events(run_id: str, limit: int | None = None) -> list[dict]:
    f = runs_dir() / run_id / "events.jsonl"
    if not f.exists():
        return []
    out = []
    for line in f.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            continue            # línea en escritura
    return out[-limit:] if limit else out


def progress(run_id: str, active: bool = False) -> dict:
    """Progreso desde events.jsonl. Mientras la ejecución está en cola o corriendo NO se exponen métricas de outer_val
    (ni siquiera si un evento antiguo las trae), para no inducir selección manual con datos de evaluación."""
    ev = read_events(run_id)
    last = next((e for e in reversed(ev) if e.get("tipo") == "progreso"), None)
    done = [e for e in ev if e.get("tipo") == "externo_fin"]
    if active:
        done = [{k: v for k, v in e.items() if k != "metricas"} for e in done]
    best = [e for e in ev if e.get("tipo") == "mejores_parametros"]
    warns = [e["mensaje"] for e in ev if e.get("tipo") == "aviso"]
    plan = next((e for e in ev if e.get("tipo") == "plan"), None)
    trials = {}
    for e in ev:
        if e.get("event") == "trial_finished":
            trials[(e.get("modelo"), e.get("externo"), e.get("trial"))] = e.get("estado")
    counts = {s: sum(1 for v in trials.values() if v == s) for s in ("COMPLETE", "PRUNED", "FAIL")}
    running = sum(1 for e in ev if e.get("event") == "trial_started") - len(trials)
    counts["RUNNING"] = max(0, running)
    return {"ultimo": last, "pliegues_concluidos": done, "mejores_parametros": best[-1] if best else None, "avisos": warns,
            "plan": plan, "n_eventos": len(ev), "estados_trials": counts,
            "nota_metricas_externas": "Métricas de outer_val ocultas hasta que finalice toda la ejecución." if active else None}
