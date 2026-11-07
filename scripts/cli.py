"""Línea de comandos para operaciones reproducibles sin interfaz.

  python scripts/cli.py importar-publico [--desde 1981 --hasta 2024]   # NASA POWER + ONI → nueva versión activa
  python scripts/cli.py entrenar --tarea regresion --horizonte 1 [--ensayos 15] [--sin-loso]
  python scripts/cli.py purgar-auditoria
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

from sqlalchemy import select  # noqa: E402

from backend.audit import service as audit  # noqa: E402
from backend.core.config import get_settings  # noqa: E402
from backend.core.database import session_scope  # noqa: E402
from backend.models.entities import Experiment, Job, User  # noqa: E402


def _admin(db):
    return db.execute(select(User).where(User.username == os.environ.get("INITIAL_ADMIN_USER", "superadmin"))).scalar_one()


def importar(a):
    from backend.services.datasets import register_version
    from ml.data.public_sources import build_public_dataset
    from ml.data.stations import STATIONS
    s = get_settings()
    df, prov = build_public_dataset(STATIONS, a.desde, a.hasta, s.datasets_dir / "raw" / "nasa_power",
                                    lambda f, m: print(f"{f:5.0%} {m}"))
    with session_scope() as db:
        u = _admin(db)
        dv = register_version(db, dataset_name="NASA POWER + ONI – La Libertad", df_raw=df, source_code="NASA_POWER", user_id=u.id,
                              provenance=prov, notes=f"Descarga CLI {a.desde}–{a.hasta}", activate=True)
        print(f"Versión {dv.id} registrada y activada: {dv.n_rows} filas, SHA-256 {dv.sha256[:16]}…")
        print("Calidad:", dv.quality["validacion"]["warnings"] or "sin advertencias")
        audit.record(module="datos", operation="importar_publico_cli", user=u, output_summary={"version_id": dv.id, "filas": dv.n_rows})


def entrenar(a):
    from backend.services import mlops
    from backend.services.datasets import active_version
    with session_scope() as db:
        u = _admin(db)
        dv = active_version(db)
        cfg = {"n_trials": a.ensayos, "cv_splits": a.pliegues, "loso": not a.sin_loso, "seed": get_settings().random_seed,
               "test_start": get_settings().test_start}
        exp = Experiment(name=a.nombre or f"cli-{a.tarea}-h{a.horizonte}", task=a.tarea, horizon=a.horizonte, dataset_version_id=dv.id,
                         config=cfg, status="PENDIENTE", created_by=u.id)
        db.add(exp)
        db.flush()
        job = Job(kind="entrenamiento", status="PENDIENTE", ref_id=exp.id, user_id=u.id)
        db.add(job)
        db.flush()
        eid, jid, uid = exp.id, job.id, u.id
    mlops._run_experiment(eid, jid, uid, None)  # ejecución síncrona
    with session_scope() as db:
        e = db.get(Experiment, eid)
        print(f"Experimento {eid}: {e.status} – {e.summary or e.message}")


def purgar(a):
    from sqlalchemy import text
    with session_scope() as db:
        n = db.execute(text("SELECT audit_purge(:d)"), {"d": get_settings().audit_retention_days}).scalar()
        print(f"{n} eventos eliminados por política de retención")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("importar-publico")
    p.add_argument("--desde", type=int, default=1981)
    p.add_argument("--hasta", type=int, default=2024)
    p = sp.add_parser("entrenar")
    p.add_argument("--tarea", choices=["regresion", "clasificacion"], default="regresion")
    p.add_argument("--horizonte", type=int, default=1)
    p.add_argument("--ensayos", type=int, default=get_settings().optuna_trials)
    p.add_argument("--pliegues", type=int, default=get_settings().cv_splits)
    p.add_argument("--sin-loso", action="store_true")
    p.add_argument("--nombre")
    sp.add_parser("purgar-auditoria")
    a = ap.parse_args()
    {"importar-publico": importar, "entrenar": entrenar, "purgar-auditoria": purgar}[a.cmd](a)
