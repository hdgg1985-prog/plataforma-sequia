"""Dashboard, reportes, administración, notificaciones y procesos."""
from __future__ import annotations

import hashlib
import io
import shutil
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse
from sqlalchemy import func, or_, select, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session

from backend.audit import service as audit
from backend.core.config import ROOT_DIR, get_settings
from backend.core.database import get_db
from backend.models.entities import (AppSetting, AuditLog, CatalogItem, DriftReport, Experiment, Job, MLModel, ModelVersion,
                                     Notification, Prediction, Report, Station, User)
from backend.schemas.schemas import CatalogIn, ReportIn, SettingIn
from backend.security.deps import Principal, get_principal, require
from backend.security.rbac import REPORT_TYPE_PERMISSION
from backend.services.datasets import active_version, load_observations
from ml.eda.eda import reference_spi
from ml.preprocessing.spi import spi_category

router = APIRouter(tags=["Dashboard, reportes y administración"])


def _cid(r: Request):
    return getattr(r.state, "correlation_id", None)


def _short(name: str) -> str:
    return name.split(" + ")[0]


def truth_version(db: Session, dv):
    """Dataset «verdad» (objetivo) de los modelos en producción cuando difiere del activo: p. ej. PISCOp en la opción D."""
    from backend.services import mlops
    for mv in db.execute(select(ModelVersion).where(ModelVersion.stage == "produccion")).scalars():
        tv = mlops.model_target_version(db, mv)
        if tv is not None and tv.dataset_id != dv.dataset_id:
            return tv
    return None


_spi_cache: dict[tuple, tuple] = {}


def monitoring_spi(db: Session, dv) -> tuple[pd.DataFrame, object, pd.Timestamp | None]:
    """SPI de monitoreo del dashboard: la «verdad» (p. ej. PISCOp) en los meses que cubre y el dataset activo sólo en
    los meses posteriores, marcados como PROVISIONALES. Cada fuente se estandariza con su propia climatología
    (1991–2020), de modo que se empalman índices comparables y no lluvias de escalas distintas.
    Las versiones de dataset son inmutables: el resultado se guarda en memoria por (versión activa, versión verdad)."""
    tv = truth_version(db, dv)
    key = (dv.id, tv.id if tv is not None else None)
    if key not in _spi_cache:
        spi, t_end = _monitoring_spi(db, dv, tv)
        _spi_cache.clear()
        _spi_cache[key] = (spi, t_end)
    spi, t_end = _spi_cache[key]
    return spi.copy(), tv, t_end


def warm_dashboard_cache() -> None:
    """Precalcula el SPI del dashboard al iniciar la API (en segundo plano) para que la primera visita sea rápida."""
    from backend.core.database import session_scope
    try:
        with session_scope() as db:
            dv = active_version(db)
            if dv is not None:
                monitoring_spi(db, dv)
    except Exception:  # noqa: BLE001 – sólo es una optimización
        pass


def _monitoring_spi(db: Session, dv, tv) -> tuple[pd.DataFrame, pd.Timestamp | None]:
    obs = load_observations(db, dv.id)
    spi = reference_spi(obs).assign(fuente=_short(dv.dataset.name), provisional=False)
    if tv is None:
        return spi, None
    t = reference_spi(load_observations(db, tv.id))
    t = t[t["station_code"].isin(obs["station_code"].unique())]
    t_end = t.dropna(subset=["spi3"])["date"].max()
    t = t[t["date"] <= t_end].assign(fuente=_short(tv.dataset.name), provisional=False)
    recent = spi[spi["date"] > t_end].assign(provisional=True)
    return pd.concat([t, recent], ignore_index=True).sort_values(["station_code", "date"]), t_end


@router.get("/dashboard")
def dashboard(p: Principal = Depends(require("dashboard:ver")), db: Session = Depends(get_db)):
    """Información real del sistema; las secciones se filtran según los permisos del usuario."""
    out: dict = {"usuario": p.user.full_name, "roles": p.role_codes, "generado": datetime.now(timezone.utc)}
    dv = active_version(db)
    if dv is not None:
        spi, tv, t_end = monitoring_spi(db, dv)
        last = spi["date"].max()
        cur = spi[spi["date"] == last]
        sts = {s.code: s for s in db.execute(select(Station)).scalars()}
        prov = spi.loc[spi["provisional"], "date"]
        out["dataset"] = {"nombre": dv.dataset.name, "version": dv.version, "sintetico": dv.dataset.is_synthetic,
                          "fuente": dv.dataset.source.institution, "ultimo_mes": str(last.date()), "registros": dv.n_rows,
                          "historia": ({"fuente": f"{_short(tv.dataset.name)} (v{tv.version})", "hasta": str(t_end.date()),
                                        "provisional_desde": str(prov.min().date()) if len(prov) else None,
                                        "provisional_fuente": _short(dv.dataset.name)} if tv is not None else None)}
        out["estado_actual"] = [{"estacion": r.station_code, "nombre": sts[r.station_code].name, "cuenca": sts[r.station_code].basin,
                                 "region": sts[r.station_code].region_type, "lat": sts[r.station_code].latitude, "lon": sts[r.station_code].longitude,
                                 "precip_mm": None if pd.isna(r.precip_mm) else float(r.precip_mm),
                                 "spi3": None if pd.isna(r.spi3) else float(r.spi3), "spi12": None if pd.isna(r.spi12) else float(r.spi12),
                                 "categoria": spi_category(r.spi3), "fuente": r.fuente + (" (provisional)" if r.provisional else ""),
                                 "provisional": bool(r.provisional)} for r in cur.itertuples()]
        hist = spi.assign(anio=spi["date"].dt.year, seq=(spi["spi3"] <= -1).astype(float).where(spi["spi3"].notna()))
        out["tendencia_sequia"] = (hist.groupby("anio").agg(pct=("seq", "mean"), provisional=("provisional", "any")).reset_index()
                                   .assign(pct=lambda d: d["pct"].mul(100).round(2)).to_dict("records"))
        out["serie_spi3"] = (spi[["station_code", "date", "spi3", "provisional"]].dropna(subset=["spi3"])
                             .assign(date=lambda d: d["date"].dt.strftime("%Y-%m-%d"), spi3=lambda d: d["spi3"].round(3)).to_dict("records"))
        out["kpi_sostenibilidad"] = {
            "puntos_en_sequia": int((cur["spi3"] <= -1).sum()), "puntos_total": int(len(cur)),
            "pct_meses_sequia_historico": float(round((spi["spi3"] <= -1).mean() * 100, 2)),
            "spi12_medio_actual": float(round(cur["spi12"].mean(), 2)) if cur["spi12"].notna().any() else None,
            "ods": ["ODS 6.4 – uso eficiente y escasez de agua", "ODS 13.1 – resiliencia ante riesgos climáticos",
                    "ODS 2.4 – agricultura sostenible", "ODS 11.5 – reducción de afectados por desastres"],
        }
    since = datetime.now(timezone.utc) - timedelta(days=30)
    out["predicciones"] = {
        "total": db.execute(select(func.count()).select_from(Prediction)).scalar(),
        "ultimos_30_dias": db.execute(select(func.count()).select_from(Prediction).where(Prediction.created_at >= since)).scalar(),
        "alertas_30_dias": db.execute(select(func.count()).select_from(Prediction).where(Prediction.created_at >= since,
                                                                                          Prediction.alert_level.like("ALERTA%"))).scalar(),
        "recientes": [{"estacion": c, "objetivo": str(pr.target_date), "tarea": pr.task, "valor": pr.value, "alerta": pr.alert_level}
                      for pr, c in db.execute(select(Prediction, Station.code).join(Station, Station.id == Prediction.station_id)
                                              .order_by(Prediction.id.desc()).limit(10)).all()],
    }
    if "modelos:ver" in p.permissions or "monitoreo:ver" in p.permissions:
        prod = db.execute(select(ModelVersion).where(ModelVersion.stage == "produccion")).scalars().all()
        from backend.models.entities import Metric
        out["modelos_produccion"] = []
        for mv in prod:
            mets = {m.name: m.value for m in db.execute(select(Metric).where(Metric.model_version_id == mv.id, Metric.split == "prueba")).scalars()}
            out["modelos_produccion"].append({"id": mv.id, "modelo": mv.model.name, "tarea": mv.model.task, "horizonte": mv.model.horizon,
                                              "version": mv.version, "metricas_prueba": mets})
        out["experimentos"] = [{"id": e.id, "nombre": e.name, "estado": e.status, "avance": e.progress, "mensaje": e.message,
                                "resumen": e.summary} for e in db.execute(select(Experiment).order_by(Experiment.id.desc()).limit(5)).scalars()]
        last_drift = db.execute(select(DriftReport).order_by(DriftReport.id.desc())).scalars().first()
        out["ultima_deriva"] = None if last_drift is None else {"fecha": last_drift.created_at, "alerta": last_drift.alert,
                                                                "n_importante": last_drift.results.get("n_importante"),
                                                                "revision": last_drift.results.get("revision")}
    out["procesos"] = [{"id": j.id, "tipo": j.kind, "estado": j.status, "avance": j.progress, "mensaje": j.message}
                       for j in db.execute(select(Job).order_by(Job.id.desc()).limit(8)).scalars()]
    if "auditoria:ver" in p.permissions or "admin:ver" in p.permissions:
        out["auditoria"] = {
            "eventos_24h": db.execute(select(func.count()).select_from(AuditLog).where(AuditLog.ts >= datetime.now(timezone.utc) - timedelta(days=1))).scalar(),
            "errores_24h": db.execute(select(func.count()).select_from(AuditLog).where(AuditLog.ts >= datetime.now(timezone.utc) - timedelta(days=1),
                                                                                    AuditLog.status == "ERROR")).scalar(),
            "logins_fallidos_24h": db.execute(select(func.count()).select_from(AuditLog).where(
                AuditLog.ts >= datetime.now(timezone.utc) - timedelta(days=1), AuditLog.operation == "login", AuditLog.status == "ERROR")).scalar(),
            "usuarios_activos": db.execute(select(func.count()).select_from(User).where(User.is_active.is_(True))).scalar(),
        }
    alerts = []
    if dv is not None and dv.dataset.is_synthetic:
        alerts.append({"nivel": "aviso", "mensaje": "El dataset activo es SINTÉTICO (semilla): no usar para decisiones."})
    if dv is not None and out.get("kpi_sostenibilidad", {}).get("puntos_en_sequia"):
        prov_now = any(r.get("provisional") for r in out.get("estado_actual", []))
        alerts.append({"nivel": "critico", "mensaje": f"{out['kpi_sostenibilidad']['puntos_en_sequia']} punto(s) con SPI-3 ≤ −1 en el último mes"
                       + (f" (dato PROVISIONAL de {out['dataset']['historia']['provisional_fuente']})." if prov_now else ".")})
    # Una alerta de deriva ya revisada (results["revision"]) no se repite en el dashboard; una evaluación nueva sí alerta.
    if out.get("ultima_deriva") and out["ultima_deriva"]["alerta"] and not out["ultima_deriva"].get("revision"):
        alerts.append({"nivel": "critico", "mensaje": "La última evaluación de deriva generó alerta: revisar el modelo."})
    failed = [j for j in out["procesos"] if j["estado"] == "ERROR"]
    if failed:
        alerts.append({"nivel": "aviso", "mensaje": f"{len(failed)} proceso(s) recientes con error."})
    if not out.get("modelos_produccion") and ("modelos:ver" in p.permissions):
        alerts.append({"nivel": "info", "mensaje": "No hay modelos en producción: ejecute un experimento."})
    out["alertas"] = alerts
    return out


# ------------------------------------------------------------------ reportes
@router.post("/reports", status_code=201)
def create_report(body: ReportIn, request: Request, p: Principal = Depends(require("reportes:crear")), db: Session = Depends(get_db)):
    need = REPORT_TYPE_PERMISSION[body.report_type]
    if need not in p.permissions:
        raise HTTPException(403, f"El reporte {body.report_type} requiere el permiso {need}")
    from reporting.builder import RENDERERS
    from reporting.content import BUILDERS
    kwargs = {"days": body.days} if body.report_type in ("operacional", "auditoria") else (
        {"experiment_id": body.experiment_id} if body.report_type == "cientifico" else {})
    doc = BUILDERS[body.report_type](db, p.user, **kwargs)
    payload = RENDERERS[body.fmt](doc)
    s = get_settings()
    name = f"{body.report_type}_{datetime.now():%Y%m%d_%H%M%S}.{body.fmt}"
    path = s.reports_dir / name
    path.write_bytes(payload)
    rep = Report(report_type=body.report_type, fmt=body.fmt, title=doc.titulo, file_path=str(path),
                 sha256=hashlib.sha256(payload).hexdigest(), params=body.model_dump(), created_by=p.user.id)
    db.add(rep)
    db.commit()
    audit.record(module="reportes", operation="generar_reporte", user=p.user, correlation_id=_cid(request), input_summary=body.model_dump(),
                 output_summary={"reporte_id": rep.id, "bytes": len(payload)})
    return {"id": rep.id, "title": rep.title, "fmt": rep.fmt, "bytes": len(payload), "file": name}


@router.get("/reports")
def list_reports(p: Principal = Depends(require("reportes:ver")), db: Session = Depends(get_db)):
    return [{"id": r.id, "tipo": r.report_type, "formato": r.fmt, "titulo": r.title, "creado": r.created_at,
             "autor": (db.get(User, r.created_by).full_name if r.created_by else None), "sha256": r.sha256}
            for r in db.execute(select(Report).order_by(Report.id.desc()).limit(200)).scalars()]


@router.get("/reports/{rid}/download")
def download_report(rid: int, request: Request, p: Principal = Depends(require("reportes:ver")), db: Session = Depends(get_db)):
    r = db.get(Report, rid)
    if r is None or not Path(r.file_path).exists():
        raise HTTPException(404, "Reporte no encontrado")
    path = Path(r.file_path).resolve()
    if get_settings().reports_dir.resolve() not in path.parents:
        raise HTTPException(400, "Ruta de reporte inválida")
    audit.record(module="reportes", operation="descargar_reporte", user=p.user, correlation_id=_cid(request), input_summary={"reporte_id": rid})
    media = {"pdf": "application/pdf", "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
             "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"}[r.fmt]
    return FileResponse(path, media_type=media, filename=path.name)


# ------------------------------------------------------------------ administración
@router.get("/admin/settings")
def get_settings_(p: Principal = Depends(require("admin:ver")), db: Session = Depends(get_db)):
    s = get_settings()
    stored = {x.key: {"value": x.value, "description": x.description, "updated_at": x.updated_at} for x in db.execute(select(AppSetting)).scalars()}
    env = {"app_env": s.app_env, "session_ttl_minutes": s.session_ttl_minutes, "session_idle_minutes": s.session_idle_minutes,
           "max_failed_logins": s.max_failed_logins, "lockout_minutes": s.lockout_minutes, "password_min_length": s.password_min_length,
           "audit_retention_days": s.audit_retention_days, "optuna_trials": s.optuna_trials, "cv_splits": s.cv_splits,
           "test_start": s.test_start, "random_seed": s.random_seed, "max_upload_mb": s.max_upload_mb}
    return {"parametros": stored, "entorno_solo_lectura": env}


@router.put("/admin/settings/{key}")
def put_setting(key: str, body: SettingIn, request: Request, p: Principal = Depends(require("admin:editar")), db: Session = Depends(get_db)):
    row = db.get(AppSetting, key)
    before = None if row is None else row.value
    if row is None:
        row = AppSetting(key=key, value=body.value)
        db.add(row)
    row.value, row.description, row.updated_by = body.value, body.description or (row.description if row else None), p.user.id
    db.commit()
    audit.record(module="admin", operation="cambiar_parametro", user=p.user, correlation_id=_cid(request),
                 input_summary={"clave": key, "nuevo": body.value}, output_summary={"anterior": before})
    return {"key": key, "value": row.value}


@router.get("/admin/catalogs")
def catalogs(p: Principal = Depends(require("dashboard:ver")), db: Session = Depends(get_db)):
    return [{"id": c.id, "catalog": c.catalog, "code": c.code, "label": c.label, "extra": c.extra, "is_active": c.is_active}
            for c in db.execute(select(CatalogItem).order_by(CatalogItem.catalog, CatalogItem.code)).scalars()]


@router.post("/admin/catalogs", status_code=201)
def upsert_catalog(body: CatalogIn, request: Request, p: Principal = Depends(require("admin:editar")), db: Session = Depends(get_db)):
    c = db.execute(select(CatalogItem).where(CatalogItem.catalog == body.catalog, CatalogItem.code == body.code)).scalar()
    if c is None:
        c = CatalogItem(**body.model_dump())
        db.add(c)
    else:
        for k, v in body.model_dump().items():
            setattr(c, k, v)
    db.commit()
    audit.record(module="admin", operation="editar_catalogo", user=p.user, correlation_id=_cid(request), input_summary=body.model_dump())
    return {"id": c.id}


@router.get("/admin/status")
def status(p: Principal = Depends(require("admin:ver")), db: Session = Depends(get_db)):
    s = get_settings()
    t0 = datetime.now()
    version = db.execute(text("select version()")).scalar()
    size = db.execute(text("select pg_size_pretty(pg_database_size(current_database()))")).scalar()
    ms = (datetime.now() - t0).total_seconds() * 1000
    du = shutil.disk_usage(s.artifacts_dir)
    tables = db.execute(text("select relname, n_live_tup from pg_stat_user_tables order by n_live_tup desc")).all()
    return {"api": "operativa", "version_app": s.app_version, "entorno": s.app_env,
            "base_datos": {"estado": "operativa", "version": version, "tamano": size, "latencia_ms": round(ms, 1),
                           "tablas": [{"tabla": t[0], "filas": t[1]} for t in tables]},
            "mlflow": {"uri": s.mlflow_tracking_uri, "existe": Path(s.mlflow_tracking_uri.replace("sqlite:///", "")).exists()
                       if s.mlflow_tracking_uri.startswith("sqlite") else None},
            "disco": {"libre_gb": round(du.free / 1e9, 1), "total_gb": round(du.total / 1e9, 1)},
            "procesos_en_curso": db.execute(select(func.count()).select_from(Job).where(Job.status.in_(["PENDIENTE", "EJECUTANDO"]))).scalar()}


def _pg_tool(name: str) -> str:
    s = get_settings()
    exe = Path(s.pg_bin_dir) / (name + (".exe" if Path(s.pg_bin_dir, name + ".exe").exists() else "")) if s.pg_bin_dir else Path(name)
    return str(exe)


@router.post("/admin/backup")
def backup(request: Request, p: Principal = Depends(require("admin:ejecutar")), db: Session = Depends(get_db)):
    """Respaldo lógico con pg_dump (formato custom, comprimido)."""
    s = get_settings()
    url = make_url(s.database_owner_url.replace("+psycopg", ""))
    out = s.backups_dir / f"respaldo_{datetime.now():%Y%m%d_%H%M%S}.dump"
    env = {"PGPASSWORD": url.password or "", "SYSTEMROOT": __import__("os").environ.get("SYSTEMROOT", "")}
    cmd = [_pg_tool("pg_dump"), "-h", url.host, "-p", str(url.port), "-U", url.username, "-d", url.database, "-F", "c", "-f", str(out)]
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
    ok = r.returncode == 0
    audit.record(module="admin", operation="respaldo_bd", status="EXITO" if ok else "ERROR", user=p.user, correlation_id=_cid(request),
                 output_summary={"archivo": out.name, "bytes": out.stat().st_size if ok else 0}, result=None if ok else r.stderr[-800:])
    if not ok:
        raise HTTPException(500, "El respaldo falló; revise la bitácora")
    return {"archivo": out.name, "bytes": out.stat().st_size, "sha256": hashlib.sha256(out.read_bytes()).hexdigest()}


@router.get("/admin/backups")
def backups(p: Principal = Depends(require("admin:ver"))):
    s = get_settings()
    return [{"archivo": f.name, "bytes": f.stat().st_size, "fecha": datetime.fromtimestamp(f.stat().st_mtime)}
            for f in sorted(s.backups_dir.glob("*.dump"), reverse=True)]


@router.post("/admin/restore/{filename}")
def restore(filename: str, request: Request, p: Principal = Depends(require("admin:ejecutar", "roles:editar")), db: Session = Depends(get_db)):
    """Restauración (sólo superadministrador): pg_restore --clean sobre la base actual."""
    s = get_settings()
    f = (s.backups_dir / Path(filename).name).resolve()
    if not f.exists() or s.backups_dir.resolve() not in f.parents:
        raise HTTPException(404, "Respaldo no encontrado")
    url = make_url(s.database_owner_url.replace("+psycopg", ""))
    env = {"PGPASSWORD": url.password or "", "SYSTEMROOT": __import__("os").environ.get("SYSTEMROOT", "")}
    cmd = [_pg_tool("pg_restore"), "-h", url.host, "-p", str(url.port), "-U", url.username, "-d", url.database, "--clean", "--if-exists",
           "--single-transaction", str(f)]
    db.close()
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=1200)
    ok = r.returncode == 0
    audit.record(module="admin", operation="restaurar_bd", status="EXITO" if ok else "ERROR", user=p.user, correlation_id=_cid(request),
                 input_summary={"archivo": f.name}, result=None if ok else r.stderr[-800:])
    if not ok:
        raise HTTPException(500, "La restauración falló; revise la bitácora")
    return {"mensaje": f"Base restaurada desde {f.name}"}


@router.get("/notifications")
def notifications(p: Principal = Depends(get_principal), db: Session = Depends(get_db)):
    q = select(Notification).where(Notification.user_id == p.user.id)
    if "usuarios:editar" in p.permissions:  # las notificaciones de sistema (user_id nulo) son para administradores
        q = select(Notification).where(or_(Notification.user_id == p.user.id, Notification.user_id.is_(None)))
    elif "dashboard:ver" in p.permissions:
        q = select(Notification).where(or_(Notification.user_id == p.user.id,
                                           (Notification.user_id.is_(None)) & (~Notification.title.like("Solicitud de restablecimiento%"))))
    return [{"id": n.id, "nivel": n.level, "titulo": n.title, "mensaje": n.message, "fecha": n.created_at, "leida": n.read_at is not None}
            for n in db.execute(q.order_by(Notification.id.desc()).limit(50)).scalars()]


@router.post("/notifications/{nid}/read")
def read_notification(nid: int, p: Principal = Depends(get_principal), db: Session = Depends(get_db)):
    n = db.get(Notification, nid)
    if n is None or (n.user_id not in (None, p.user.id)):
        raise HTTPException(404, "Notificación no encontrada")
    n.read_at = datetime.now(timezone.utc)
    db.commit()
    return {"ok": True}


@router.get("/jobs/{job_id}")
def job(job_id: int, p: Principal = Depends(get_principal), db: Session = Depends(get_db)):
    j = db.get(Job, job_id)
    if j is None:
        raise HTTPException(404, "Proceso no encontrado")
    return {"id": j.id, "tipo": j.kind, "estado": j.status, "avance": j.progress, "mensaje": j.message, "ref_id": j.ref_id}
