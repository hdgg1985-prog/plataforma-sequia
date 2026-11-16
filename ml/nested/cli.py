"""CLI versionada del entrenamiento anidado (ejecutable sin Streamlit).

    python -m ml.nested.cli train-nested --source caudal --dataset-id 1 --task regresion --target caudal_m3s \
        --horizon 2 --model ridge --outer-splits 5 --inner-splits 3 --trials 20 --seed 42 --run-id <uuid>

Salida: eventos JSON Lines (UTF-8) en stdout y en ``<run_dir>/events.jsonl``; resultados en
``<run_dir>/results.json``. Errores en stderr. Cancelación: archivo ``<run_dir>/CANCELAR``.
Códigos de salida: 0 completado · 2 no evaluable / datos insuficientes · 3 cancelado · 1 fallo.
El dataset se carga por su ID persistido; no recibe datos ni credenciales por línea de comandos.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path

CLI_VERSION = "1.0"
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _json(o):
    import numpy as np
    import pandas as pd
    if isinstance(o, dict):
        return {str(k): _json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_json(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (pd.Timestamp, datetime)):
        return o.isoformat()
    return o


class Emitter:
    def __init__(self, run_id: str, path: Path | None):
        self.run_id, self.f = run_id, (open(path, "a", encoding="utf-8") if path else None)

    def __call__(self, ev: dict):
        line = json.dumps(_json({"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "run_id": self.run_id, **ev}), ensure_ascii=False)
        sys.stdout.write(line + "\n")
        sys.stdout.flush()
        if self.f:
            self.f.write(line + "\n")
            self.f.flush()

    def close(self):
        if self.f:
            self.f.close()


def load_source(source: str, dataset_id: int):
    """Carga el dataset persistido por su ID. Devuelve (obs, sha256, frecuencia, sintético, nombre)."""
    import pandas as pd

    from backend.core.database import session_scope
    from backend.models.entities import DatasetVersion, HydroDataset
    from backend.services.datasets import load_observations
    with session_scope() as db:
        if source == "spi":
            dv = db.get(DatasetVersion, dataset_id)
            if dv is None:
                raise LookupError(f"Versión de dataset {dataset_id} no encontrada")
            return load_observations(db, dv.id), dv.sha256, "MS", bool(dv.dataset.is_synthetic), f"{dv.dataset.name} v{dv.version}"
        hd = db.get(HydroDataset, dataset_id)
        if hd is None:
            raise LookupError(f"Serie hidrométrica {dataset_id} no encontrada")
        from backend.core.config import get_settings
        import hashlib
        path = (get_settings().datasets_dir / hd.file_path).resolve()
        if hashlib.sha256(path.read_bytes()).hexdigest() != hd.sha256:
            raise ValueError("La huella SHA-256 del archivo no coincide con la registrada (posible alteración)")
        obs = pd.read_csv(path, parse_dates=["date"])
        return obs, hd.sha256, hd.frequency, bool(hd.is_synthetic), hd.name


def train_nested(args, obs=None, sha=None, freq=None, synthetic=None, name=None, factory=None) -> int:
    import pandas as pd

    from ml.nested import data as D
    from ml.nested.artifacts import dump_signed, versions
    from ml.nested.engine import NotEvaluableRun, run_nested
    from ml.nested.models import LABELS, MODELS, make
    from ml.nested.splits import InsufficientDataError
    run_dir = Path(args.out_dir) / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    emit = Emitter(args.run_id, run_dir / "events.jsonl")
    cancel_file = run_dir / "CANCELAR"
    models = MODELS[args.task] if args.model == "comparativo" else [m.strip() for m in args.model.split(",")]
    config = {k: v for k, v in vars(args).items() if k not in ("func", "out_dir")}
    config["cli_version"] = CLI_VERSION
    started = datetime.now(timezone.utc)
    results = {"run_id": args.run_id, "configuracion": config, "versiones": versions(), "inicio": started.isoformat(), "estado": "fallido"}

    def finish(code: int):
        results["fin"] = datetime.now(timezone.utc).isoformat()
        (run_dir / "results.json").write_text(json.dumps(_json(results), ensure_ascii=False, indent=1), encoding="utf-8")
        emit.close()
        return code

    try:
        if args.outer_splits != 5 or args.inner_splits != 3:
            raise InsufficientDataError("La evaluación científica exige --outer-splits 5 y --inner-splits 3")
        bad = [m for m in models if m not in MODELS[args.task]]
        if bad:
            raise ValueError(f"Modelos no válidos para {args.task}: {bad}")
        emit({"tipo": "estado", "estado": "running", "etapa": "preparando datos", "modelos": models})
        if obs is None:
            obs, sha, freq, synthetic, name = load_source(args.source, args.dataset_id)
        expected = D.TARGETS[args.source][args.task][0]
        if args.target != expected:
            raise ValueError(f"Para la fuente «{args.source}» y la tarea «{args.task}» el objetivo es «{expected}»")
        tab, plan = D.build(args.source, obs, args.task, args.horizon, freq, bool(synthetic))
        results["datos"] = {"fuente": args.source, "dataset_id": args.dataset_id, "nombre": name, "sha256": sha, "sintetico": bool(synthetic),
                            "frecuencia": "semanal" if tab.freq == "W" else "mensual", "periodo": tab.period_name, "objetivo": tab.target,
                            "objetivo_etiqueta": tab.target_label, "unidad": tab.unit, "filas": int(len(tab.X)), "variables": list(tab.X.columns),
                            "etiquetas_variables": {c: tab.feature_labels.get(c, c) for c in tab.X.columns},
                            "estaciones": sorted(tab.meta["station_code"].unique().tolist()),
                            "desde": str(tab.meta["date"].min().date()), "hasta": str(tab.meta["date"].max().date()),
                            "referencia_sin_fuga_hasta": str(tab.reference_end.date()), "notas": tab.notes,
                            "prevalencia": float(tab.y.mean()) if args.task == "clasificacion" else None}
        if args.trials < 5:
            results["advertencias"] = ["Prueba rápida (smoke test) con menos de 5 ensayos: resultado NO científico."]
        else:
            results["advertencias"] = []
        if synthetic:
            results["advertencias"].append("Datos SINTÉTICOS: el resultado sólo comprueba el flujo; no es evidencia sobre La Libertad.")
        emit({"tipo": "plan", "pliegues_externos": [s.describe() for s in plan["outer"]],
              "pliegues_internos": {str(k): [i.describe() for i in v] for k, v in plan["inner"].items()}, "datos": results["datos"]})
        options = optuna_options(args, sha, models)
        results["optimizacion"] = {k: v for k, v in options.items() if k not in ("study_name", "storage")}
        results["optimizacion"]["almacen"] = "SQLite local de estudios Optuna" if options.get("storage") else "en memoria"
        r = run_nested(tab, plan, models, trials=args.trials, seed=args.seed, primary_metric=args.primary_metric,
                       threshold_rule=args.threshold_rule, recall_min=args.recall_min, n_jobs=args.n_jobs,
                       time_budget_s=args.time_budget_min * 60 if args.time_budget_min else None,
                       cancel_check=cancel_file.exists, emit=emit, model_factory=factory or make, options=options)
        # Modelos de cada pliegue externo (los que produjeron la estimación), firmados con HMAC.
        # NO son un modelo de despliegue: éste requeriría una etapa separada con todos los datos.
        arts = {}
        for m, rec in r["modelos"].items():
            for f in rec["pliegues"]:
                cand = f.pop("_modelo", None)
                if cand is not None:
                    arts[f"{m}_externo{f['pliegue']}"] = dump_signed(cand, run_dir / f"{m}_externo{f['pliegue']}.joblib")
        results.update(r)
        results["artefactos"] = arts
        if r["estado"] == "completado":
            results["estado"] = "completado"
        code = 0 if r["estado"] == "completado" else 3
        if r["estado"] == "cancelado":
            results["estado"] = "cancelado"
        emit({"tipo": "estado", "event": "run_finished", "estado": "completed" if code == 0 else "cancelled", "motivo": r.get("motivo"),
              "resumen": {m: {"estado": rec["estado"], args.primary_metric: rec.get("resumen", {}).get(args.primary_metric, {}).get("media")}
                          for m, rec in r["modelos"].items()}})
        _ = (pd, LABELS, dump_signed)
        return finish(code)
    except (InsufficientDataError, NotEvaluableRun) as e:
        msg = "; ".join(e.problems) if isinstance(e, NotEvaluableRun) else str(e)
        results.update(estado="no_evaluable", error=msg[:4000])
        emit({"tipo": "estado", "event": "run_finished", "estado": "failed", "no_evaluable": True, "error": msg[:2000]})
        return finish(2)
    except Exception as e:  # noqa: BLE001
        sys.stderr.write(traceback.format_exc())
        results.update(estado="fallido", error=f"{type(e).__name__}: {str(e)[:500]}")
        emit({"tipo": "estado", "event": "run_finished", "estado": "failed", "error": results["error"]})
        return finish(1)


def study_name(sha: str, task: str, target: str, horizon: int, model: str, k: int, sv: str, metric: str, seed: int, tag: str | None = None) -> str:
    """Nombre reproducible y sin datos sensibles (sólo hash corto del dataset, configuración y versión del espacio).
    ``tag`` sólo se usa al REPETIR deliberadamente una configuración ya ejecutada sin reanudarla."""
    return f"aq|{(sha or 'sinhash')[:8]}|{task}|{target}|h{horizon}|{model}|outer{k}|sp{sv}|{metric}|seed{seed}|inner3" + (f"|rep{tag}" if tag else "")


def default_storage() -> Path:
    from backend.core.config import get_settings
    return get_settings().artifacts_dir / "optuna" / "estudios.db"


def existing_studies(store: Path, names: list[str]) -> list[str]:
    if not store.exists():
        return []
    import optuna
    have = set(optuna.study.get_all_study_names(f"sqlite:///{store.resolve().as_posix()}"))
    return [n for n in names if n in have]


def optuna_options(args, sha: str, models: list[str]) -> dict:
    ov = getattr(args, "space_overrides", None)
    ov = json.loads(ov) if isinstance(ov, str) and ov.strip() else (ov or None)
    store = getattr(args, "optuna_storage", None)
    if store == "":
        store = None
    elif store is None and getattr(args, "persist_studies", False):
        store = str(default_storage())
    tag = getattr(args, "study_tag", None)
    url = None
    if store:
        Path(store).parent.mkdir(parents=True, exist_ok=True)
        url = f"sqlite:///{Path(store).resolve().as_posix()}"
    sampler, pruner = getattr(args, "sampler", "tpe") or "tpe", getattr(args, "pruner", "none") or "none"
    if sampler == "grid":
        from ml.nested.engine import _overrides_for
        from ml.nested.spaces import grid_space, spec
        for m in models:
            g, why = grid_space(spec(args.task, m, _overrides_for({"space_overrides": ov}, m, args.task)))
            if g is None:
                raise ValueError(f"GridSampler incompatible con {m}: {why}")
    return {"sampler": sampler, "pruner": pruner, "pruner_min_trials": int(getattr(args, "pruner_min_trials", 5) or 0),
            "pruner_warmup": int(getattr(args, "pruner_warmup", 0) or 0), "space_overrides": ov, "storage": url,
            "resume": bool(getattr(args, "resume", False)),
            "study_name": lambda m, k, sv: study_name(sha, args.task, args.target, args.horizon, m, k, sv, args.primary_metric, args.seed, tag),
            "study_config": {"dataset_sha256": sha, "fuente": args.source, "tarea": args.task, "objetivo": args.target, "horizonte": args.horizon,
                             "cli_version": CLI_VERSION}}      # el nº de ensayos puede ampliarse al reanudar


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m ml.nested.cli", description="Entrenamiento con validación cruzada anidada temporal 5×3")
    p.add_argument("--version", action="version", version=f"nested-cli {CLI_VERSION}")
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train-nested", help="Ejecuta una evaluación anidada 5×3")
    t.add_argument("--source", choices=["spi", "caudal"], required=True)
    t.add_argument("--dataset-id", type=int, required=True)
    t.add_argument("--task", choices=["clasificacion", "regresion"], required=True)
    t.add_argument("--target", required=True)
    t.add_argument("--horizon", type=int, choices=[1, 2, 4], required=True)
    t.add_argument("--model", required=True, help="nombre del modelo, lista separada por comas o «comparativo»")
    t.add_argument("--outer-splits", type=int, default=5)
    t.add_argument("--inner-splits", type=int, default=3)
    t.add_argument("--trials", type=int, default=20)
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--primary-metric", default=None)
    t.add_argument("--threshold-rule", choices=["balanced_accuracy", "recall_min"], default="balanced_accuracy")
    t.add_argument("--recall-min", type=float, default=0.7)
    t.add_argument("--n-jobs", type=int, default=1)
    t.add_argument("--time-budget-min", type=float, default=None)
    t.add_argument("--sampler", choices=["tpe", "random", "grid"], default="tpe")
    t.add_argument("--pruner", choices=["none", "median"], default="none")
    t.add_argument("--pruner-min-trials", type=int, default=5, help="trials completos antes de podar (MedianPruner)")
    t.add_argument("--pruner-warmup", type=int, default=0, help="pliegues internos antes de permitir poda")
    t.add_argument("--space-overrides", default=None, help="JSON que sólo ESTRECHA los rangos aprobados")
    t.add_argument("--persist-studies", action="store_true", help="guarda los estudios en artifacts/optuna/estudios.db")
    t.add_argument("--resume", action="store_true", help="reanuda estudios existentes con configuración idéntica")
    t.add_argument("--study-tag", default=None, help="sufijo alfanumérico para repeticiones deliberadas (no reanudadas)")
    t.add_argument("--run-id", default=None)
    t.add_argument("--out-dir", default=None)
    return p


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    if args.cmd == "train-nested":
        args.run_id = args.run_id or str(uuid.uuid4())
        uuid.UUID(args.run_id)                     # valida el formato (se usa como nombre de carpeta)
        if args.study_tag and not args.study_tag.isalnum():
            raise SystemExit("--study-tag debe ser alfanumérico")
        if args.primary_metric is None:
            args.primary_metric = "roc_auc" if args.task == "clasificacion" else "rmse"
        if args.out_dir is None:
            from backend.core.config import get_settings
            args.out_dir = str(get_settings().artifacts_dir / "anidado")
        return train_nested(args)
    return 1


if __name__ == "__main__":
    t0 = time.time()
    sys.exit(main())
