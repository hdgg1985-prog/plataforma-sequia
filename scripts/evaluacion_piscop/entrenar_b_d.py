"""Entrena las opciones B y D con la MISMA configuración que los modelos en producción (exp. 5, 7, 8 y 13).
  B: predictores y objetivo con CHIRPS (versión 6)
  D: predictores con CHIRPS (versión 6), objetivo SPI-3 con PISCOp v3.0 (versión 7)
Los modelos quedan como CANDIDATOS (hay modelo en producción para cada tarea/horizonte: no se despliega nada).

  .venv/Scripts/python.exe scripts/evaluacion_piscop/entrenar_b_d.py
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
from sqlalchemy import func, select

from backend.core.database import session_scope
from backend.models.entities import Experiment, Job, User
from backend.services import mlops

V_CHIRPS, V_PISCOP = 6, 7
CFG = {"loso": True, "seed": 42, "n_trials": 15, "cv_splits": 5, "test_start": "2015-01-01"}   # = exp. 5, 7, 8, 13
PLAN = [(t, h, o) for t, h in (("regresion", 1), ("regresion", 3), ("clasificacion", 1), ("clasificacion", 6)) for o in ("B", "D")]
OUT = ROOT / "artifacts/evaluacion_piscop/entrenamiento.json"


def main():
    done = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else []
    for task, h, opt in PLAN:
        if any(d["tarea"] == task and d["horizonte"] == h and d["opcion"] == opt and d["estado"] == "FINALIZADO" for d in done):
            continue
        with session_scope() as db:
            if db.execute(select(func.count()).select_from(Experiment).where(Experiment.status.in_(["PENDIENTE", "EJECUTANDO"]))).scalar():
                raise SystemExit("Hay un entrenamiento en curso en la plataforma; se detiene sin lanzar nada")
            u = db.execute(select(User).where(User.username == "superadmin")).scalar_one()
            cfg = {**CFG, "opcion_evaluacion_piscop": opt}
            if opt == "D":
                cfg["objetivo_version_id"] = V_PISCOP
            name = f"{opt}-{'CHIRPS' if opt == 'B' else 'CHIRPS→PISCOp'}-{task}-h{h}"
            exp = Experiment(name=name, task=task, horizon=h, dataset_version_id=V_CHIRPS, config=cfg, status="PENDIENTE", created_by=u.id)
            db.add(exp); db.flush()
            job = Job(kind="entrenamiento", status="PENDIENTE", ref_id=exp.id, user_id=u.id, message="En cola (evaluación PISCOp)")
            db.add(job); db.flush()
            eid, jid, uid = exp.id, job.id, u.id
        t0 = time.time()
        print(f"[{time.strftime('%H:%M')}] exp {eid}: {name} …")
        mlops._run_experiment(eid, jid, uid, None)
        with session_scope() as db:
            e = db.get(Experiment, eid)
            rec = {"opcion": opt, "tarea": task, "horizonte": h, "experimento": eid, "estado": e.status,
                   "minutos": round((time.time() - t0) / 60, 1), "resumen": e.summary or e.message}
        done.append(rec)
        OUT.write_text(json.dumps(done, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"   → {rec['estado']} en {rec['minutos']} min: {rec['resumen']}")
    print("listo")


if __name__ == "__main__":
    main()
