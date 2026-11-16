"""Línea de comandos para operaciones reproducibles sin interfaz.

  python scripts/cli.py importar-publico [--desde 1981 --hasta 2024]   # NASA POWER + ONI → nueva versión activa
  python scripts/cli.py entrenar --tarea regresion --horizonte 1 [--ensayos 15] [--sin-loso] [--version-id N --objetivo-version-id M]
  python scripts/cli.py actualizar-chirps-nasa [--descargar] [--hasta 2025-10] [--simular]   # opción D, cada mes
  python scripts/cli.py importar-piscop --archivo datasets/PISCOp.csv [--simular]           # opción D, cada año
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
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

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
    from backend.models.entities import DatasetVersion
    with session_scope() as db:
        u = _admin(db)
        dv = db.get(DatasetVersion, a.version_id) if a.version_id else active_version(db)
        if dv is None:
            raise SystemExit("Versión de dataset no encontrada")
        from backend.services.datasets import SYNTHETIC_BLOCKED, synthetic_allowed
        if dv.dataset.is_synthetic and not synthetic_allowed():
            raise SystemExit(SYNTHETIC_BLOCKED)
        cfg = {"n_trials": a.ensayos, "cv_splits": a.pliegues, "loso": not a.sin_loso, "seed": get_settings().random_seed,
               "test_start": get_settings().test_start}
        if a.objetivo_version_id:
            if db.get(DatasetVersion, a.objetivo_version_id) is None:
                raise SystemExit("Versión de dataset objetivo no encontrada")
            cfg["objetivo_version_id"] = a.objetivo_version_id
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


def _latest(db, name):
    from backend.models.entities import Dataset, DatasetVersion
    ds = db.execute(select(Dataset).where(Dataset.name == name)).scalar()
    if ds is None:
        return None
    return db.execute(select(DatasetVersion).where(DatasetVersion.dataset_id == ds.id).order_by(DatasetVersion.version.desc())).scalars().first()


def _compare(new, old):
    """Meses nuevos y máxima diferencia en los meses ya existentes (por columna)."""
    import numpy as np
    key = ["station_code", "date"]
    m = new.merge(old, on=key, how="left", suffixes=("", "_ant"), indicator=True)
    nuevos = sorted(m.loc[m["_merge"] == "left_only", "date"].dt.strftime("%Y-%m").unique())
    both = m[m["_merge"] == "both"]
    dif = {c: float(np.nanmax(np.abs(both[c] - both[c + "_ant"]))) if both[c].notna().any() else 0.0
           for c in new.columns if c not in key and c + "_ant" in both}
    return nuevos, {c: round(v, 4) for c, v in dif.items() if v >= 0.005}   # los datos se guardan con 2 decimales


def actualizar_chirps_nasa(a):
    """Opción D – entrada mensual: nueva versión (NO activada) de «CHIRPS + NASA POWER + ONI» con los meses disponibles."""
    from backend.services.datasets import load_observations, register_version
    from ml.data.chirps_nasa import DATASET_ENTRADA, build_chirps_nasa
    from ml.data.stations import STATION_BY_CODE
    s = get_settings()
    with session_scope() as db:
        u = _admin(db)
        prev = _latest(db, DATASET_ENTRADA)
        if prev is None:
            raise SystemExit(f"No existe el dataset «{DATASET_ENTRADA}»")
        old = load_observations(db, prev.id)
        pts = [STATION_BY_CODE[c] for c in sorted(old["station_code"].unique())]
        hasta = a.hasta or __import__("pandas").Timestamp.today().strftime("%Y-%m")
        df, prov = build_chirps_nasa(pts, "1981-01", hasta, s.datasets_dir / "raw", download=a.descargar)
        nuevos, dif = _compare(df, old)
        print(f"Base: versión {prev.id} (hasta {prev.date_end}). Calculado hasta {df['date'].max().date()}: "
              f"{len(nuevos)} meses nuevos {nuevos[:3]}{'…' if len(nuevos) > 3 else ''}; cambios en meses existentes: {dif or 'ninguno'}")
        if not nuevos and not dif:
            print("Sin cambios: no se registra una versión nueva"); return
        if a.simular:
            print("Simulación: no se registró nada"); return
        dv = register_version(db, dataset_name=DATASET_ENTRADA, df_raw=df, source_code="CHIRPS_NASA", user_id=u.id,
                              provenance={**prov, "version_anterior": prev.id, "meses_nuevos": nuevos, "cambios": dif},
                              notes=f"Actualización mensual CLI hasta {df['date'].max().date()}", activate=False)
        audit.record(module="datos", operation="actualizar_chirps_nasa", user=u,
                     output_summary={"version_id": dv.id, "filas": dv.n_rows, "meses_nuevos": len(nuevos), "activo": False})
        print(f"Versión {dv.id} registrada (no activada): {dv.n_rows} filas, hasta {dv.date_end}")


def importar_piscop(a):
    """Opción D – objetivo anual: nueva versión de «PISCOp v3.0 + NASA POWER + ONI» desde el CSV de grilla de SENAMHI."""
    from backend.services.datasets import load_observations, register_version
    from ml.data.chirps_nasa import DATASET_ENTRADA, DATASET_OBJETIVO, piscop_points
    from ml.data.stations import STATION_BY_CODE
    path = Path(a.archivo).resolve()
    if not path.is_file() or path.suffix.lower() != ".csv":
        raise SystemExit("Indique un archivo CSV de PISCOp existente")
    with session_scope() as db:
        u = _admin(db)
        prev, ent = _latest(db, DATASET_OBJETIVO), _latest(db, DATASET_ENTRADA)
        if prev is None or ent is None:
            raise SystemExit("Faltan los datasets de la opción D")
        old = load_observations(db, prev.id)
        pts = [STATION_BY_CODE[c] for c in sorted(old["station_code"].unique())]
        p, prov = piscop_points(pts, path)
        cov = load_observations(db, ent.id).drop(columns=["precip_mm"])     # mismas variables que la entrada (no intervienen en el objetivo)
        df = p.merge(cov, on=["station_code", "date"], how="left")
        nuevos, dif = _compare(df[["station_code", "date", "precip_mm"]], old[["station_code", "date", "precip_mm"]])
        print(f"Base: versión {prev.id} (hasta {prev.date_end}). PISCOp hasta {p['date'].max().date()}: {len(nuevos)} meses nuevos; "
              f"cambios de lluvia en meses existentes: {dif or 'ninguno'}")
        if not nuevos and not dif:
            print("Sin cambios: no se registra una versión nueva"); return
        if a.simular:
            print("Simulación: no se registró nada"); return
        dv = register_version(db, dataset_name=DATASET_OBJETIVO, df_raw=df, source_code="PISCOP_NASA", user_id=u.id,
                              provenance={**prov, "version_anterior": prev.id, "meses_nuevos": nuevos, "cambios_lluvia": dif},
                              notes="Actualización anual de PISCOp (objetivo de la opción D)", activate=False)
        audit.record(module="datos", operation="importar_piscop", user=u,
                     output_summary={"version_id": dv.id, "filas": dv.n_rows, "meses_nuevos": len(nuevos), "activo": False})
        print(f"Versión {dv.id} registrada (no activada). Reentrene la opción D: cli.py entrenar --version-id {ent.id} "
              f"--objetivo-version-id {dv.id} …")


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
    p.add_argument("--version-id", type=int, help="versión de dataset de entrada (por defecto, la activa)")
    p.add_argument("--objetivo-version-id", type=int, help="versión cuya lluvia define el SPI-3 objetivo (opción D)")
    p = sp.add_parser("actualizar-chirps-nasa", help="opción D: agrega los meses nuevos de CHIRPS + NASA POWER (no activa)")
    p.add_argument("--hasta", help="último mes AAAA-MM (por defecto, el actual)")
    p.add_argument("--descargar", action="store_true", help="descarga CHIRPS, NASA POWER y ONI; sin esto sólo usa la caché")
    p.add_argument("--simular", action="store_true", help="calcula y compara sin registrar")
    p = sp.add_parser("importar-piscop", help="opción D: nueva versión anual del objetivo PISCOp (no activa)")
    p.add_argument("--archivo", required=True, help="CSV de grilla: month, grid_latitude, grid_longitude, precipitation_mm_month")
    p.add_argument("--simular", action="store_true")
    sp.add_parser("purgar-auditoria")
    a = ap.parse_args()
    {"importar-publico": importar, "importar-multifuente": multifuente, "importar-ana": importar_ana, "entrenar": entrenar,
     "actualizar-chirps-nasa": actualizar_chirps_nasa, "importar-piscop": importar_piscop, "purgar-auditoria": purgar}[a.cmd](a)
