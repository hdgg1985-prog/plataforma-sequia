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


def multifuente(a):
    """CHIRPS + ERA5 + GloFAS + índices NOAA → 2 datasets canónicos, 1 serie de caudal y 2 tablas auxiliares."""
    import io

    from fastapi import HTTPException

    from backend.api.nested import _store_hydro
    from backend.services.datasets import register_version
    from ml.data.public_multi import build_multisource
    from ml.data.stations import STATIONS
    from ml.nested import data as D
    s = get_settings()
    raw = s.datasets_dir / "raw"
    out = build_multisource(STATIONS, a.desde, a.hasta, raw, lambda f, m: print(f"{f:5.0%} {m}", flush=True))
    proc = s.datasets_dir / "processed"
    proc.mkdir(parents=True, exist_ok=True)
    idx, p_idx = out["indices"]
    idx.to_csv(proc / "Indices_climaticos_NOAA.csv", index=False, date_format="%Y-%m-%d")
    et0, _ = out["et0"]
    et0.to_csv(proc / "ET0_ERA5_La_Libertad.csv", index=False, date_format="%Y-%m-%d")
    with session_scope() as db:
        u = _admin(db)
        for key, name, code in [("chirps_era5", "CHIRPS + ERA5 + ONI – La Libertad", "CHIRPS_ERA5"),
                                ("era5", "ERA5 + ONI – La Libertad", "ERA5")]:
            df, prov = out[key]
            try:
                dv = register_version(db, dataset_name=name, df_raw=df, source_code=code, user_id=u.id, provenance=prov,
                                      notes=f"Descarga CLI multifuente {a.desde}–{a.hasta}", activate=a.activar and key == "chirps_era5")
            except HTTPException as e:
                print(f"{name}: rechazado por validación → {e.detail}")
                raise
            print(f"{name}: versión {dv.version} (id {dv.id}), {dv.n_rows} filas, SHA-256 {dv.sha256[:16]}…; "
                  f"advertencias: {dv.quality['validacion']['warnings'] or 'ninguna'}")
            audit.record(module="datos", operation="importar_multifuente_cli", user=u, output_summary={"dataset": name, "version_id": dv.id})
        q_df, p_q = out["glofas"]
        hq, q = D.read_hydro("glofas.csv", q_df.to_csv(index=False, date_format="%Y-%m-%d").encode("utf-8"))
        q["procedencia"] = p_q
        name = f"GloFAS v4 – caudal simulado mensual, ríos de La Libertad ({hq['date'].min().year}–{hq['date'].max().year})"
        try:
            h = _store_hydro(db, hq, q, name, u.id, False, org=p_q["institution"], url=p_q["url"], lic=p_q["license"])
            print(f"{name}: id {h.id}, {h.n_rows} filas, faltantes {q['faltantes_caudal_pct']} %")
            audit.record(module="anidado", operation="importar_glofas_cli", user=u, output_summary={"hydro_id": h.id})
        except HTTPException as e:
            print(f"{name}: {e.detail} (no se duplica)")
    print("Tablas auxiliares:", proc / "Indices_climaticos_NOAA.csv", "·", proc / "ET0_ERA5_La_Libertad.csv")


def importar_ana(a):
    """Caudales observados de ANA (DatosSerie*.xlsx en datasets/raw/ana) → serie de caudal mensual."""
    from fastapi import HTTPException

    from backend.api.nested import _store_hydro
    from ml.data.ana import catalog, hydro_table
    from ml.nested import data as D
    s = get_settings()
    cat, series = catalog(s.datasets_dir / "raw" / "ana")
    print(f"{len(cat)} archivos leídos: {cat['tipo_variable'].value_counts().to_dict()}; duplicados: {int(cat['duplicado_de'].notna().sum())}")
    df, used = hydro_table(cat, series)
    if df.empty:
        print("No hay series de caudal convencionales con ≥ 60 meses desde 1981")
        return
    hq, q = D.read_hydro("ana.csv", df.to_csv(index=False, date_format="%Y-%m-%d").encode("utf-8"))
    q["procedencia"] = {"fuente": "Autoridad Nacional del Agua (ANA) – exportación «DatosSerie» del SNIRH/ANDREA",
                        "estaciones": used, "agregacion": "media mensual del caudal promedio diario (≥ 25 días válidos)",
                        "advertencia": "Datos descargados por el usuario con su acceso a ANA: no publicar fuera de los términos de uso de ANA."}
    name = f"ANA – caudal observado mensual, La Libertad ({hq['date'].min().year}–{hq['date'].max().year})"
    with session_scope() as db:
        u = _admin(db)
        try:
            h = _store_hydro(db, hq, q, name, u.id, False, org="Autoridad Nacional del Agua (ANA)", url="https://snirh.ana.gob.pe/",
                             lic="Según términos de uso de ANA (descarga del usuario)")
            print(f"{name}: id {h.id}, {h.n_rows} filas, estaciones {h.stations}, faltantes {q['faltantes_caudal_pct']} %")
            audit.record(module="anidado", operation="importar_ana_cli", user=u, output_summary={"hydro_id": h.id, "estaciones": h.stations})
        except HTTPException as e:
            print(f"{name}: {e.detail} (no se duplica)")


def entrenar(a):
    from backend.services import mlops
    from backend.services.datasets import active_version
    with session_scope() as db:
        u = _admin(db)
        dv = active_version(db)
        from backend.services.datasets import SYNTHETIC_BLOCKED, synthetic_allowed
        if dv.dataset.is_synthetic and not synthetic_allowed():
            raise SystemExit(SYNTHETIC_BLOCKED)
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
    p = sp.add_parser("importar-multifuente")
    p.add_argument("--desde", type=int, default=1981)
    p.add_argument("--hasta", type=int, default=2024)
    p.add_argument("--activar", action="store_true", help="activa CHIRPS + ERA5 como dataset principal")
    sp.add_parser("importar-ana")
    p = sp.add_parser("entrenar")
    p.add_argument("--tarea", choices=["regresion", "clasificacion"], default="regresion")
    p.add_argument("--horizonte", type=int, default=1)
    p.add_argument("--ensayos", type=int, default=get_settings().optuna_trials)
    p.add_argument("--pliegues", type=int, default=get_settings().cv_splits)
    p.add_argument("--sin-loso", action="store_true")
    p.add_argument("--nombre")
    sp.add_parser("purgar-auditoria")
    a = ap.parse_args()
    {"importar-publico": importar, "importar-multifuente": multifuente, "importar-ana": importar_ana, "entrenar": entrenar, "purgar-auditoria": purgar}[a.cmd](a)
