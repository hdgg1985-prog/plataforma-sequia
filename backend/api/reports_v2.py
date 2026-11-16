"""Reportes v2 (Fase 5) a partir de ejecuciones anidadas guardadas: vista previa, generación y procedencia."""
from __future__ import annotations

import hashlib
import json
import uuid
from datetime import date, datetime
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.audit import service as audit
from backend.core.config import get_settings
from backend.core.database import get_db
from backend.models.entities import NestedRun, Report
from backend.security.deps import Principal, require
from reporting.v2 import TEMPLATE_VERSION

router = APIRouter(prefix="/reports/v2", tags=["Reportes v2"])
TYPE_DB = {"operacional": "operacional", "gestion": "gestion", "tecnico": "cientifico"}
_CACHE: dict[str, int] = {}


def _cid(r: Request):
    return getattr(r.state, "correlation_id", None)


class ReportV2In(BaseModel):
    run_id: str = Field(pattern=r"^[0-9a-f-]{36}$")
    tipo: str = Field(pattern="^(operacional|gestion|tecnico)$")
    formato: str = Field("pdf", pattern="^(pdf|docx|xlsx)$")
    estaciones: list[str] | None = None
    desde: date | None = None
    hasta: date | None = None
    pagina: str = Field("A4", pattern="^(A4|Carta)$")
    orientacion: str = Field("vertical", pattern="^(vertical|horizontal)$")


def _load(db: Session, body: ReportV2In, p: Principal) -> tuple[NestedRun, dict, dict]:
    if body.tipo == "tecnico" and "modelos:ver" not in p.permissions:
        raise HTTPException(403, "El reporte técnico requiere el permiso modelos:ver")
    run = db.execute(select(NestedRun).where(NestedRun.run_id == body.run_id)).scalar()
    if run is None:
        raise HTTPException(404, "Ejecución no encontrada")
    if run.status not in ("completed", "cancelled") or not run.results_path or not Path(run.results_path).exists():
        raise HTTPException(409, f"La ejecución está «{run.status}» o no tiene resultados guardados: no hay datos para el reporte")
    res = json.loads(Path(run.results_path).read_text(encoding="utf-8"))
    if res.get("datos", {}).get("sha256") != run.dataset_sha256:
        raise HTTPException(409, "El SHA-256 del dataset en los resultados no coincide con el registrado: ejecución y dataset incompatibles")
    stations = res.get("datos", {}).get("estaciones", [])
    if body.estaciones and set(body.estaciones) - set(stations):
        raise HTTPException(422, f"Estaciones no presentes en la ejecución: {sorted(set(body.estaciones) - set(stations))}")
    if body.desde and body.hasta and body.desde > body.hasta:
        raise HTTPException(422, "Periodo inválido")
    filtros = {"estaciones": body.estaciones, "desde": str(body.desde) if body.desde else None, "hasta": str(body.hasta) if body.hasta else None,
               "pagina": body.pagina, "orientacion": body.orientacion}
    return run, res, filtros


def _build(res: dict, body: ReportV2In, filtros: dict, p: Principal):
    from ml.evaluation.nested_eval import evaluate_cached
    from reporting.nested_reports import build
    ev = evaluate_cached(res)
    evs = evaluate_cached(res, summary="estacion") if body.tipo == "tecnico" else None
    return build(res, ev, evs, body.tipo, filtros, p.user.full_name, get_settings().app_version)


def cache_key(sha: str, body: ReportV2In) -> str:
    return hashlib.sha256(json.dumps({"sha": sha, **body.model_dump(mode="json"), "plantilla": TEMPLATE_VERSION}, sort_keys=True).encode()).hexdigest()


@router.post("/preview")
def preview(body: ReportV2In, p: Principal = Depends(require("reportes:ver", "anidado:ver")), db: Session = Depends(get_db)):
    run, res, filtros = _load(db, body, p)
    r = _build(res, body, filtros, p)
    return {"titulo": r.titulo, "procedencia": r.procedencia, "dataset": r.dataset, "sha256": r.dataset_sha256, "run_id": r.run_id,
            "contenido": r.tabla_contenidos(), "advertencias": r.advertencias, "resumen": r.resumen,
            "no_disponibles": [{"seccion": s.titulo, "motivo": s.no_disponible} for s in r.secciones if s.no_disponible],
            "tablas": sum(len(s.tablas) for s in r.secciones), "figuras": sum(len(s.figuras) for s in r.secciones), "filtros": filtros,
            "estaciones_disponibles": res.get("datos", {}).get("estaciones", []), "periodo": [res["datos"].get("desde"), res["datos"].get("hasta")]}


@router.post("", status_code=201)
def generate(body: ReportV2In, request: Request, p: Principal = Depends(require("reportes:crear", "anidado:ver")), db: Session = Depends(get_db)):
    from reporting.v2 import RENDERERS, figure_png_600, png_info
    run, res, filtros = _load(db, body, p)
    key = cache_key(run.dataset_sha256 or "", body)
    if key in _CACHE:
        rep = db.get(Report, _CACHE[key])
        if rep and Path(rep.file_path).exists():
            return {**_out(rep), "cache": "reutilizado (misma ejecución, dataset, tipo, filtros, formato y plantilla)"}
    r = _build(res, body, filtros, p)
    try:
        payload = RENDERERS[body.formato](r)            # todo en memoria: si falla, no queda ningún archivo
    except Exception as e:  # noqa: BLE001
        audit.record(module="reportes", operation="generar_reporte_v2", status="ERROR", user=p.user, correlation_id=_cid(request),
                     input_summary={"run_id": body.run_id, "tipo": body.tipo, "formato": body.formato}, result=f"{type(e).__name__}")
        raise HTTPException(500, "No se pudo generar el reporte; el detalle técnico quedó registrado") from e
    s = get_settings()
    name = f"{body.tipo}_{body.run_id[:8]}_{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:6]}.{body.formato}"
    path = s.reports_dir / name
    try:
        with open(path, "xb") as fh:                     # «x»: nunca sobrescribe un archivo existente
            fh.write(payload)
    except Exception:
        path.unlink(missing_ok=True)
        raise
    figs = [png_info(figure_png_600(f.fig)) for sec in r.secciones for f in sec.figuras]
    params = {"plantilla": TEMPLATE_VERSION, "tipo_v2": body.tipo, **body.model_dump(mode="json"), "dataset_sha256": run.dataset_sha256,
              "procedencia": r.procedencia, "figuras_png": figs}
    rep = Report(report_type=TYPE_DB[body.tipo], fmt=body.formato, title=r.titulo[:250], file_path=str(path), sha256=hashlib.sha256(payload).hexdigest(),
                 params=params, created_by=p.user.id)
    db.add(rep)
    db.commit()
    _CACHE[key] = rep.id
    audit.record(module="reportes", operation="generar_reporte_v2", user=p.user, correlation_id=_cid(request),
                 input_summary={"run_id": body.run_id, "tipo": body.tipo, "formato": body.formato, "filtros": filtros, "dataset_sha256": run.dataset_sha256},
                 output_summary={"reporte_id": rep.id, "bytes": len(payload), "archivo": name})
    return {**_out(rep), "cache": "generado", "bytes": len(payload)}


def _out(rep: Report) -> dict:
    return {"id": rep.id, "archivo": Path(rep.file_path).name, "sha256": rep.sha256, "formato": rep.fmt, "titulo": rep.title, "parametros": rep.params}
