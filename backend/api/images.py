"""Módulo «Datos e imágenes»: datasets públicos de imágenes, metadatos, grupos y estadística descriptiva.

Las imágenes se guardan en ``IMAGES_DIR`` con nombre interno seguro (nunca BLOB en la base) y la base
conserva la ruta lógica, el SHA-256 y los metadatos. Toda acción que altera datos exige permiso y queda
en la bitácora (sin contenido de archivos ni secretos).
"""
from __future__ import annotations

import hashlib
import io
import json
import uuid
from datetime import date, datetime
from pathlib import Path

import pandas as pd
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.audit import service as audit
from backend.core.config import get_settings
from backend.core.database import get_db
from backend.models.entities import ImageDataset, ImageItem, MetadataChange
from backend.security.deps import Principal, require
from ml.images import groups as G
from ml.images import ingest as I
from ml.images import metadata as M
from ml.images import stats as S

router = APIRouter(prefix="/images", tags=["Datos e imágenes"])
EDITABLE_DS = [f for f, *_ in M.DATASET_FIELDS]


def _cid(r: Request):
    return getattr(r.state, "correlation_id", None)


def _limits() -> I.Limits:
    return I.Limits.from_settings(get_settings())


def _root() -> Path:
    return get_settings().images_dir


def _abs(item: ImageItem) -> Path:
    p = (_root() / item.storage_path).resolve()
    if _root().resolve() not in p.parents:      # defensa: la ruta lógica nunca sale del almacén
        raise HTTPException(500, "Ruta de almacenamiento inválida")
    return p


def _ds(db: Session, ds_id: int) -> ImageDataset:
    d = db.get(ImageDataset, ds_id)
    if d is None:
        raise HTTPException(404, "Dataset de imágenes no encontrado")
    return d


def _item(db: Session, uid: str) -> ImageItem:
    it = db.execute(select(ImageItem).where(ImageItem.uid == uid)).scalar()
    if it is None:
        raise HTTPException(404, "Imagen no encontrada")
    return it


def _ds_out(d: ImageDataset, n: int | None = None) -> dict:
    out = {f: getattr(d, f) for f in EDITABLE_DS}
    out.update(id=d.id, code=d.code, status=d.status, package_sha256=d.package_sha256, created_by=d.created_by,
               created_at=d.created_at, updated_at=d.updated_at, last_validation=d.last_validation or {},
               n_imagenes=n, procedencia_incompleta=M.provenance_gaps(out))
    return out


def _item_out(it: ImageItem) -> dict:
    return {"uid": it.uid, "dataset_id": it.dataset_id, "original_name": it.original_name, "internal_name": it.internal_name,
            "sha256": it.sha256, "size_bytes": it.size_bytes, "fmt": it.fmt, "width": it.width, "height": it.height, "bands": it.bands,
            "dtype": it.dtype, "is_georef": it.is_georef, "crs": it.crs, "epsg": it.epsg, "group_id": it.group_id, "label": it.label,
            "partition": it.partition, "status": it.status, "provided": it.provided or {}, "computed": it.computed or {},
            "uploaded_by": it.uploaded_by, "uploaded_at": it.uploaded_at}


def _items(db: Session, ds_id: int) -> list[ImageItem]:
    return list(db.execute(select(ImageItem).where(ImageItem.dataset_id == ds_id).order_by(ImageItem.id)).scalars())


def _package_hash(db: Session, ds_id: int) -> str | None:
    shas = sorted(db.execute(select(ImageItem.sha256).where(ImageItem.dataset_id == ds_id, ImageItem.status == "activa")).scalars())
    return hashlib.sha256("\n".join(shas).encode()).hexdigest() if shas else None


def _log_changes(db: Session, entity: str, entity_id, old: dict, new: dict, reason: str | None, user_id: int) -> dict:
    changed = {}
    for k, v in new.items():
        o = old.get(k)
        if str(o if o is not None else "") != str(v if v is not None else ""):
            db.add(MetadataChange(entity=entity, entity_id=str(entity_id), field=k, old_value=None if o is None else str(o)[:2000],
                                  new_value=None if v is None else str(v)[:2000], reason=reason, user_id=user_id))
            changed[k] = {"antes": None if o is None else str(o)[:80], "despues": None if v is None else str(v)[:80]}
    return changed


# --------------------------------------------------------------------------- configuración
@router.get("/config")
def config(p: Principal = Depends(require("imagenes:ver"))):
    return {"formatos": I.enabled_formats(), "limites": _limits().as_dict(), "zip": False,
            "zip_motivo": "No se admiten ZIP en esta fase: cargue las imágenes individualmente (evita rutas maliciosas y expansiones desproporcionadas).",
            "campos_dataset": [{"campo": f, "etiqueta": lab, "origen": o, "tipo": t} for f, lab, o, t in M.DATASET_FIELDS],
            "campos_imagen": [{"campo": f, "etiqueta": lab, "tipo": t, "origen": "opcional"} for f, lab, t in M.IMAGE_FIELDS]
            + [{"campo": f, "etiqueta": lab, "tipo": t, "origen": "opcional"} for f, lab, t in M.IMAGE_COLUMNS],
            "campos_calculados": M.IMAGE_COMPUTED, "particiones": list(M.PARTITIONS), "sin_grupo": M.SIN_GRUPO,
            "estados": list(M.DATASET_STATUS)}


# --------------------------------------------------------------------------- datasets
class DatasetIn(BaseModel):
    name: str = Field(min_length=3, max_length=200)
    organization: str = Field(min_length=2, max_length=200)
    license: str = Field(min_length=2, max_length=200)
    acquired_on: date
    url: str | None = None
    doi: str | None = None
    license_terms: str | None = None
    citation: str | None = None
    version: str | None = None
    country: str | None = None
    region: str | None = None
    basin: str | None = None
    purpose: str | None = None
    description: str | None = None
    limitations: str | None = None
    notes: str | None = None
    group_criterion: str | None = None


class DatasetPatch(BaseModel):
    cambios: dict
    motivo: str = Field(min_length=5, max_length=500)


class EstadoIn(BaseModel):
    estado: str
    confirmar: bool = False
    motivo: str | None = None
    reemplaza_id: int | None = None


@router.get("/datasets")
def list_datasets(p: Principal = Depends(require("imagenes:ver")), db: Session = Depends(get_db)):
    counts = dict(db.execute(select(ImageItem.dataset_id, func.count()).where(ImageItem.status == "activa").group_by(ImageItem.dataset_id)).all())
    return [_ds_out(d, counts.get(d.id, 0)) for d in db.execute(select(ImageDataset).order_by(ImageDataset.id)).scalars()]


@router.post("/datasets", status_code=201)
def create_dataset(body: DatasetIn, request: Request, p: Principal = Depends(require("imagenes:crear")), db: Session = Depends(get_db)):
    data = {k: M.clean(v) for k, v in body.model_dump().items()}
    errs = M.validate_dataset(data)
    if errs:
        raise HTTPException(422, {"mensaje": "Metadatos del dataset inválidos", "errores": errs})
    if db.execute(select(ImageDataset).where(ImageDataset.name == data["name"])).scalar():
        raise HTTPException(409, "Ya existe un dataset con ese nombre")
    d = ImageDataset(code="IMG-" + uuid.uuid4().hex[:8].upper(), status="borrador", created_by=p.user.id, last_validation={}, **data)
    db.add(d)
    db.commit()
    audit.record(module="imagenes", operation="crear_dataset", user=p.user, correlation_id=_cid(request),
                 input_summary={"nombre": d.name, "licencia": d.license, "url": d.url, "doi": d.doi}, output_summary={"dataset_id": d.id, "codigo": d.code})
    return _ds_out(d, 0)


@router.get("/datasets/{ds_id}")
def get_dataset(ds_id: int, p: Principal = Depends(require("imagenes:ver")), db: Session = Depends(get_db)):
    d = _ds(db, ds_id)
    return _ds_out(d, len([i for i in _items(db, ds_id) if i.status == "activa"]))


@router.put("/datasets/{ds_id}")
def edit_dataset(ds_id: int, body: DatasetPatch, request: Request, p: Principal = Depends(require("imagenes:editar")), db: Session = Depends(get_db)):
    d = _ds(db, ds_id)
    if d.status == "archivado":
        raise HTTPException(409, "El dataset está archivado: no se puede editar")
    unknown = [k for k in body.cambios if k not in EDITABLE_DS]
    if unknown:
        raise HTTPException(422, {"mensaje": "Campos no editables", "errores": [{"campo": k, "mensaje": "No editable (calculado o desconocido)"} for k in unknown]})
    new = {k: M.clean(v) for k, v in body.cambios.items()}
    errs = M.validate_dataset(new, partial=True)
    if errs:
        raise HTTPException(422, {"mensaje": "Metadatos inválidos", "errores": errs})
    if "acquired_on" in new and new["acquired_on"] is not None:
        new["acquired_on"] = date.fromisoformat(str(new["acquired_on"])[:10])
    old = {k: getattr(d, k) for k in new}
    changed = _log_changes(db, "dataset", d.id, old, new, body.motivo, p.user.id)
    for k, v in new.items():
        setattr(d, k, v)
    if changed and d.status == "validado":
        d.status = "borrador"      # un cambio de metadatos exige volver a validar
    db.commit()
    audit.record(module="imagenes", operation="editar_metadatos_dataset", user=p.user, correlation_id=_cid(request),
                 input_summary={"dataset_id": ds_id, "motivo": body.motivo}, output_summary={"cambios": changed})
    return _ds_out(d)


@router.post("/datasets/{ds_id}/estado")
def set_status(ds_id: int, body: EstadoIn, request: Request, p: Principal = Depends(require("imagenes:ver")), db: Session = Depends(get_db)):
    d = _ds(db, ds_id)
    target = body.estado
    if target not in M.DATASET_STATUS:
        raise HTTPException(422, f"Estado inválido; use {', '.join(M.DATASET_STATUS)}")
    need = "imagenes:eliminar" if target == "archivado" else "imagenes:editar"
    if need not in p.permissions:
        raise HTTPException(403, f"Permiso denegado: {need}")
    if target in ("activo", "archivado") and not body.confirmar:
        raise HTTPException(409, "Confirme la operación (confirmar = true)")
    report = None
    if target in ("validado", "activo"):
        gaps = M.provenance_gaps(_ds_out(d))
        report = G.validate_groups(S.image_table([_item_out(i) for i in _items(db, ds_id)]))
        d.last_validation = _jsonable({**report, "fecha": datetime.now().isoformat(timespec="seconds")})
        if gaps or not report["valido"]:
            db.commit()
            audit.record(module="imagenes", operation=f"cambiar_estado_{target}", status="ERROR", user=p.user, correlation_id=_cid(request),
                         input_summary={"dataset_id": ds_id}, result="; ".join(gaps + report["bloqueantes"])[:1000])
            raise HTTPException(409, {"mensaje": "El dataset no cumple los requisitos", "errores": gaps + report["bloqueantes"],
                                      "advertencias": report["advertencias"]})
    replaced = None
    if target == "activo" and body.reemplaza_id:
        r = _ds(db, body.reemplaza_id)
        if r.id == d.id:
            raise HTTPException(422, "Un dataset no puede reemplazarse a sí mismo")
        r.status = "archivado"
        replaced = r.id
    old = d.status
    d.status = target
    d.package_sha256 = _package_hash(db, ds_id)
    db.add(MetadataChange(entity="dataset", entity_id=str(d.id), field="status", old_value=old, new_value=target, reason=body.motivo, user_id=p.user.id))
    db.commit()
    audit.record(module="imagenes", operation=f"cambiar_estado_{target}", user=p.user, correlation_id=_cid(request),
                 input_summary={"dataset_id": ds_id, "anterior": old, "motivo": body.motivo, "reemplaza": replaced},
                 output_summary={"estado": target, "sha256_paquete": d.package_sha256})
    return {"mensaje": f"Dataset en estado «{target}»", "dataset": _ds_out(d), "validacion": report}


# --------------------------------------------------------------------------- carga
async def _read_limited(f: UploadFile, max_bytes: int) -> tuple[bytes, bool]:
    """Lee como máximo ``max_bytes + 1`` bytes: nunca carga en memoria un archivo arbitrariamente grande."""
    chunks, total = [], 0
    while True:
        chunk = await f.read(1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            return b"", True
        chunks.append(chunk)
    return b"".join(chunks), False


async def _inspect_all(files: list[UploadFile]) -> tuple[list[I.Inspection], list[bytes], list[str]]:
    lim = _limits()
    allowed = I.enabled_formats()
    batch_errs = I.check_batch([(f.filename or "archivo", f.size or 0) for f in files], lim)
    if batch_errs:
        return [], [], batch_errs
    reps, contents, total = [], [], 0
    for f in files:
        content, too_big = await _read_limited(f, lim.max_file_bytes)
        name = Path(f.filename or "archivo").name[:255]
        if too_big:
            r = I.Inspection(original_name=name, errors=[f"Supera el tamaño máximo por archivo ({lim.max_file_bytes / 1048576:.0f} MB)"])
        else:
            total += len(content)
            r = I.inspect(name, content, lim, allowed)
        reps.append(r)
        contents.append(content if r.ok else b"")
    if total > lim.max_total_bytes:
        return [], [], [f"El tamaño total supera el máximo por carga ({lim.max_total_bytes / 1048576:.0f} MB)"]
    return reps, contents, []


@router.post("/prevalidate")
async def prevalidate(files: list[UploadFile] = File(...), dataset_id: int | None = Form(None),
                      p: Principal = Depends(require("imagenes:crear")), db: Session = Depends(get_db)):
    reps, _, errs = await _inspect_all(files)
    if errs:
        raise HTTPException(413, {"mensaje": "Lote rechazado", "errores": errs})
    existing = set()
    if dataset_id:
        existing = set(db.execute(select(ImageItem.sha256).where(ImageItem.dataset_id == dataset_id)).scalars())
    seen = {}
    out = []
    for r in reps:
        d = r.to_dict()
        if r.sha256 and r.sha256 in existing:
            d["warnings"] = d["warnings"] + ["Duplicado exacto: ya existe en el dataset (no se guardará)"]
        if r.sha256 and r.sha256 in seen:
            d["warnings"] = d["warnings"] + [f"Duplicado exacto de «{seen[r.sha256]}» en esta carga (no se guardará)"]
        if r.sha256:
            seen.setdefault(r.sha256, r.original_name)
        out.append(d)
    return {"archivos": out, "validos": sum(1 for r in reps if r.ok), "rechazados": sum(1 for r in reps if not r.ok)}


@router.post("/datasets/{ds_id}/upload", status_code=201)
async def upload(ds_id: int, request: Request, files: list[UploadFile] = File(...), metadata: str = Form("{}"),
                 p: Principal = Depends(require("imagenes:crear")), db: Session = Depends(get_db)):
    d = _ds(db, ds_id)
    if d.status == "archivado":
        raise HTTPException(409, "El dataset está archivado")
    try:
        meta = json.loads(metadata or "{}")
        common, per_file = meta.get("comunes", {}) or {}, meta.get("por_archivo", {}) or {}
    except (ValueError, AttributeError) as e:
        raise HTTPException(422, "El campo «metadata» debe ser JSON {comunes: {...}, por_archivo: {nombre: {...}}}") from e
    errs = M.validate_image({k: v for k, v in common.items()})
    for name, fm in per_file.items():
        errs += [{"campo": f"{name}: {e['campo']}", "mensaje": e["mensaje"]} for e in M.validate_image(fm)]
    if errs:
        raise HTTPException(422, {"mensaje": "Metadatos de imagen inválidos", "errores": errs})
    cid = _cid(request)
    audit.record(module="imagenes", operation="carga_iniciada", user=p.user, correlation_id=cid,
                 input_summary={"dataset_id": ds_id, "archivos": [f.filename for f in files], "n": len(files)})
    reps, contents, batch_errs = await _inspect_all(files)
    if batch_errs:
        audit.record(module="imagenes", operation="carga_completada", status="ERROR", user=p.user, correlation_id=cid,
                     input_summary={"dataset_id": ds_id}, result="; ".join(batch_errs))
        raise HTTPException(413, {"mensaje": "Lote rechazado", "errores": batch_errs})
    existing = set(db.execute(select(ImageItem.sha256).where(ImageItem.dataset_id == ds_id)).scalars())
    folder = _root() / f"ds_{ds_id}"
    folder.mkdir(parents=True, exist_ok=True)
    saved, rejected, written = [], [], []
    try:
        for r, content in zip(reps, contents):
            if not r.ok:
                rejected.append({"archivo": r.original_name, "motivo": "; ".join(r.errors)})
                continue
            if r.sha256 in existing:
                rejected.append({"archivo": r.original_name, "motivo": "Duplicado exacto (SHA-256) de una imagen ya registrada"})
                continue
            existing.add(r.sha256)
            uid = str(uuid.uuid4())
            ext = sorted(I.FORMATS[r.fmt]["ext"])[0] if r.fmt != "JPEG" else ".jpg"
            internal = f"{uid}{ext}"
            path = folder / internal
            path.write_bytes(content)
            written.append(path)
            fm = {**common, **per_file.get(r.original_name, {})}
            provided = {f: M.clean(fm.get(f)) for f, _, _ in M.IMAGE_FIELDS if M.clean(fm.get(f)) is not None}
            if "acquired_at" not in provided and r.exif_datetime:
                dt = I.parse_datetime(r.exif_datetime)
                if dt:
                    provided["acquired_at"] = dt.isoformat(sep=" ")
                    provided["acquired_at_origen"] = "metadato EXIF/TIFF del archivo"
            computed = {k: v for k, v in r.to_dict().items() if k in ("resolution", "bounds", "nodata", "nodata_pct", "dhash", "exif_datetime", "reader", "mode", "warnings")}
            it = ImageItem(uid=uid, dataset_id=ds_id, original_name=r.original_name, internal_name=internal,
                           storage_path=f"ds_{ds_id}/{internal}", sha256=r.sha256, size_bytes=r.size_bytes, fmt=r.fmt, width=r.width,
                           height=r.height, bands=r.bands, dtype=r.dtype, is_georef=r.is_georef, crs=r.crs, epsg=r.epsg,
                           computed=_jsonable(computed), provided=provided, group_id=M.clean(fm.get("group_id")),
                           label=M.clean(fm.get("label")), partition=M.clean(fm.get("partition")), status="activa", uploaded_by=p.user.id)
            db.add(it)
            saved.append({"uid": uid, "archivo": r.original_name, "sha256": r.sha256, "formato": r.fmt, "georreferenciada": r.is_georef,
                          "advertencias": r.warnings})
        if d.status == "validado" and saved:
            d.status = "borrador"
        db.commit()
    except Exception:
        db.rollback()
        for pth in written:              # sin archivos huérfanos si falla la transacción
            pth.unlink(missing_ok=True)
        raise
    d.package_sha256 = _package_hash(db, ds_id)
    db.commit()
    audit.record(module="imagenes", operation="carga_completada", user=p.user, correlation_id=cid,
                 input_summary={"dataset_id": ds_id, "n_archivos": len(files)},
                 output_summary={"guardadas": len(saved), "rechazadas": len(rejected), "sha256": [s["sha256"][:16] for s in saved],
                                 "rechazos": rejected, "sha256_paquete": d.package_sha256})
    return {"guardadas": saved, "rechazadas": rejected, "dataset": _ds_out(d)}


# --------------------------------------------------------------------------- ítems
FILTERS = ("group_id", "label", "partition", "fmt", "status")


@router.get("/datasets/{ds_id}/items")
def list_items(ds_id: int, group_id: str | None = None, label: str | None = None, partition: str | None = None, fmt: str | None = None,
               status: str | None = None, site: str | None = None, sensor: str | None = None, desde: date | None = None, hasta: date | None = None,
               page: int = Query(1, ge=1), size: int = Query(24, ge=1, le=500),
               p: Principal = Depends(require("imagenes:ver")), db: Session = Depends(get_db)):
    _ds(db, ds_id)
    rows = [_item_out(i) for i in _items(db, ds_id)]
    flt = {"group_id": group_id, "label": label, "partition": partition, "fmt": fmt, "status": status}
    rows = [r for r in rows if all(v is None or str(r.get(k)) == v for k, v in flt.items())]
    if site:
        rows = [r for r in rows if (r["provided"].get("site") or "") == site]
    if sensor:
        rows = [r for r in rows if (r["provided"].get("sensor") or "") == sensor]
    if desde or hasta:
        def _in(r):
            dt = I.parse_datetime(r["provided"].get("acquired_at"))
            return dt is not None and (desde is None or dt.date() >= desde) and (hasta is None or dt.date() <= hasta)
        rows = [r for r in rows if _in(r)]
    total = len(rows)
    return {"total": total, "pagina": page, "items": rows[(page - 1) * size: page * size]}


@router.get("/items/{uid}")
def get_item(uid: str, p: Principal = Depends(require("imagenes:ver")), db: Session = Depends(get_db)):
    return _item_out(_item(db, uid))


class ItemPatch(BaseModel):
    cambios: dict
    motivo: str = Field(min_length=5, max_length=500)


@router.put("/items/{uid}")
def edit_item(uid: str, body: ItemPatch, request: Request, p: Principal = Depends(require("imagenes:editar")), db: Session = Depends(get_db)):
    it = _item(db, uid)
    errs = M.validate_image(body.cambios)
    if errs:
        raise HTTPException(422, {"mensaje": "Metadatos inválidos", "errores": errs})
    new = {k: M.clean(v) for k, v in body.cambios.items()}
    cols = {k: v for k, v in new.items() if k in ("group_id", "label", "partition")}
    prov = {k: v for k, v in new.items() if k not in cols}
    old = {k: getattr(it, k) for k in cols} | {k: (it.provided or {}).get(k) for k in prov}
    changed = _log_changes(db, "imagen", it.uid, old, new, body.motivo, p.user.id)
    for k, v in cols.items():
        setattr(it, k, v)
    if prov:
        pv = dict(it.provided or {})
        for k, v in prov.items():
            if v is None:
                pv.pop(k, None)
            else:
                pv[k] = v
        pv["correccion_manual"] = body.motivo
        it.provided = pv
    d = _ds(db, it.dataset_id)
    if changed and d.status == "validado":
        d.status = "borrador"
    db.commit()
    audit.record(module="imagenes", operation="editar_metadatos_imagen", user=p.user, correlation_id=_cid(request),
                 input_summary={"uid": uid, "motivo": body.motivo}, output_summary={"cambios": changed})
    return _item_out(it)


class BulkIn(BaseModel):
    cambios: dict[str, dict]       # uid → {campo: valor}
    motivo: str = Field(min_length=5, max_length=500)


@router.put("/datasets/{ds_id}/items")
def edit_items_bulk(ds_id: int, body: BulkIn, request: Request, p: Principal = Depends(require("imagenes:editar")), db: Session = Depends(get_db)):
    """Edición por lotes (p. ej., asignar grupos o particiones a muchas imágenes)."""
    d = _ds(db, ds_id)
    items = {i.uid: i for i in _items(db, ds_id)}
    errs = []
    for uid, ch in body.cambios.items():
        if uid not in items:
            errs.append({"campo": uid, "mensaje": "Imagen no pertenece al dataset"})
        errs += [{"campo": f"{uid[:8]}: {e['campo']}", "mensaje": e["mensaje"]} for e in M.validate_image(ch)]
    if errs:
        raise HTTPException(422, {"mensaje": "Cambios inválidos", "errores": errs[:50]})
    n = 0
    for uid, ch in body.cambios.items():
        it = items[uid]
        new = {k: M.clean(v) for k, v in ch.items()}
        cols = {k: v for k, v in new.items() if k in ("group_id", "label", "partition")}
        prov = {k: v for k, v in new.items() if k not in cols}
        old = {k: getattr(it, k) for k in cols} | {k: (it.provided or {}).get(k) for k in prov}
        if _log_changes(db, "imagen", uid, old, new, body.motivo, p.user.id):
            n += 1
        for k, v in cols.items():
            setattr(it, k, v)
        if prov:
            pv = dict(it.provided or {})
            pv.update({k: v for k, v in prov.items() if v is not None})
            it.provided = pv
    if n and d.status == "validado":
        d.status = "borrador"
    db.commit()
    audit.record(module="imagenes", operation="editar_metadatos_lote", user=p.user, correlation_id=_cid(request),
                 input_summary={"dataset_id": ds_id, "motivo": body.motivo, "imagenes": len(body.cambios)}, output_summary={"modificadas": n})
    return {"modificadas": n}


class ExcludeIn(BaseModel):
    excluir: bool = True
    motivo: str = Field(min_length=5, max_length=500)


@router.post("/items/{uid}/estado")
def exclude_item(uid: str, body: ExcludeIn, request: Request, p: Principal = Depends(require("imagenes:eliminar")), db: Session = Depends(get_db)):
    """Excluye (o reincorpora) una imagen sin borrar el archivo: conserva la trazabilidad."""
    it = _item(db, uid)
    new = "excluida" if body.excluir else "activa"
    _log_changes(db, "imagen", uid, {"status": it.status}, {"status": new}, body.motivo, p.user.id)
    it.status = new
    d = _ds(db, it.dataset_id)
    d.package_sha256 = _package_hash(db, d.id)
    if d.status == "validado":
        d.status = "borrador"
    db.commit()
    audit.record(module="imagenes", operation="excluir_imagen" if body.excluir else "reincorporar_imagen", user=p.user,
                 correlation_id=_cid(request), input_summary={"uid": uid, "motivo": body.motivo})
    return _item_out(it)


@router.get("/items/{uid}/preview")
def preview(uid: str, max_side: int = Query(512, ge=32, le=2048), bands: str | None = None, stretch: str = "auto",
            p: Principal = Depends(require("imagenes:ver")), db: Session = Depends(get_db)):
    it = _item(db, uid)
    bl = [int(x) for x in bands.split(",") if x.strip()] if bands else None
    cache = _root() / "_cache" / f"{uid}_{max_side}_{bands or 'def'}_{stretch}.png"
    try:
        if cache.exists() and not bl:
            png, info = cache.read_bytes(), json.loads(cache.with_suffix(".json").read_text(encoding="utf-8"))
        else:
            png, info = I.render_png(_abs(it), it.fmt, max_side, bl, stretch)
            if not bl:
                cache.parent.mkdir(parents=True, exist_ok=True)
                cache.write_bytes(png)
                cache.with_suffix(".json").write_text(json.dumps(info), encoding="utf-8")
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    hdr = {"X-Reescalado": str(info.get("reescalado_valores")).lower(), "X-Normalizacion": info.get("normalizacion", "").encode("ascii", "ignore").decode(),
           "X-Reducida": str(info.get("reducida")).lower(), "X-Factor": str(info.get("factor_reduccion", 1))}
    return Response(png, media_type="image/png", headers=hdr)


@router.get("/items/{uid}/preview-info")
def preview_info(uid: str, max_side: int = 512, bands: str | None = None, stretch: str = "auto",
                 p: Principal = Depends(require("imagenes:ver")), db: Session = Depends(get_db)):
    it = _item(db, uid)
    bl = [int(x) for x in bands.split(",") if x.strip()] if bands else None
    try:
        _, info = I.render_png(_abs(it), it.fmt, max_side, bl, stretch)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    return info


@router.get("/history")
def history(entity: str = Query(..., pattern="^(dataset|imagen)$"), entity_id: str = Query(...),
            p: Principal = Depends(require("imagenes:ver")), db: Session = Depends(get_db)):
    rows = db.execute(select(MetadataChange).where(MetadataChange.entity == entity, MetadataChange.entity_id == entity_id)
                      .order_by(MetadataChange.id.desc())).scalars()
    return [{"fecha": r.created_at, "campo": r.field, "antes": r.old_value, "despues": r.new_value, "motivo": r.reason, "usuario_id": r.user_id}
            for r in rows]


# --------------------------------------------------------------------------- grupos y particiones
def _jsonable(o):
    from ml.training.experiment import _jsonable as j
    return j(o)


@router.post("/datasets/{ds_id}/validate-groups")
def validate(ds_id: int, request: Request, p: Principal = Depends(require("imagenes:ver")), db: Session = Depends(get_db)):
    d = _ds(db, ds_id)
    rep = G.validate_groups(S.image_table([_item_out(i) for i in _items(db, ds_id)]))
    rep["procedencia"] = M.provenance_gaps(_ds_out(d))
    rep["criterio_agrupacion"] = d.group_criterion or "no documentado"
    if not d.group_criterion:
        rep["advertencias"].append("Documente el criterio de agrupación (qué significa «grupo» en este dataset)")
    rep["particion"] = G.diagnose_partition(S.image_table([_item_out(i) for i in _items(db, ds_id)]))
    rep = _jsonable(rep)
    if "imagenes:editar" in p.permissions:      # el resultado sólo se persiste si el usuario puede modificar el dataset
        d.last_validation = {**rep, "fecha": datetime.now().isoformat(timespec="seconds")}
        db.commit()
    audit.record(module="imagenes", operation="validar_grupos", user=p.user, correlation_id=_cid(request),
                 input_summary={"dataset_id": ds_id},
                 output_summary={"valido": rep["valido"], "bloqueantes": len(rep["bloqueantes"]), "advertencias": len(rep["advertencias"]),
                                 "grupos": rep["n_grupos"], "imagenes": rep["n_imagenes"]})
    return rep


class PartitionIn(BaseModel):
    metodo: str = Field("group_shuffle", pattern="^(group_shuffle|group_kfold)$")
    entrenamiento: float = 0.7
    validacion: float = 0.15
    prueba: float = 0.15
    n_pliegues: int = Field(5, ge=2, le=20)
    semilla: int = 42
    aplicar: bool = False
    motivo: str | None = None


@router.post("/datasets/{ds_id}/partition")
def partition(ds_id: int, body: PartitionIn, request: Request, p: Principal = Depends(require("imagenes:ver")), db: Session = Depends(get_db)):
    d = _ds(db, ds_id)
    df = S.image_table([_item_out(i) for i in _items(db, ds_id)])
    if df.empty:
        raise HTTPException(409, "El dataset no tiene imágenes")
    try:
        if body.metodo == "group_kfold":
            return {"metodo": "GroupKFold (diagnóstico, no modifica particiones)", "pliegues": G.group_kfold_diagnostic(df, body.n_pliegues)}
        part = G.propose_partition(df, (body.entrenamiento, body.validacion, body.prueba), body.semilla)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    diag = _jsonable(G.diagnose_partition(df, part))
    if body.aplicar:
        if "imagenes:editar" not in p.permissions:
            raise HTTPException(403, "Permiso denegado: imagenes:editar")
        motivo = body.motivo or f"Partición por grupos (GroupShuffleSplit, semilla {body.semilla})"
        items = {i.uid: i for i in _items(db, ds_id)}
        for uid, val in part.items():
            it = items[uid]
            _log_changes(db, "imagen", uid, {"partition": it.partition}, {"partition": val}, motivo, p.user.id)
            it.partition = val
        if d.status == "validado":
            d.status = "borrador"
        db.commit()
    audit.record(module="imagenes", operation="aplicar_particion" if body.aplicar else "proponer_particion", user=p.user,
                 correlation_id=_cid(request), input_summary=body.model_dump(),
                 output_summary={"estado": diag["estado"], "tabla": diag["tabla"]})
    return {"metodo": "GroupShuffleSplit por grupos", "aplicada": body.aplicar, "asignacion": part.to_dict(), **diag}


# --------------------------------------------------------------------------- estadística y exportación
def _loader(it: dict):
    item = ImageItem(storage_path=f"ds_{it['dataset_id']}/{it['internal_name']}")
    return I.read_array(_abs(item), it["fmt"], 1024)


@router.get("/datasets/{ds_id}/stats")
def stats(ds_id: int, pixel: bool = True, max_images: int = Query(60, ge=1, le=500),
          p: Principal = Depends(require("imagenes:ver")), db: Session = Depends(get_db)):
    _ds(db, ds_id)
    items = [_item_out(i) for i in _items(db, ds_id)]
    out = {"imagen": S.image_level(S.image_table(items)) if items else {"n_imagenes": 0}}
    if pixel and items:
        out["pixel"] = S.pixel_level(items, _loader, max_images=max_images)
    return _jsonable(out)


class ExportIn(BaseModel):
    dataset_id: int
    tipo: str = Field(pattern="^(tabla|figura|reporte)$")
    nombre: str = Field(max_length=200)
    formato: str = Field(max_length=10)


@router.post("/audit-export")
def audit_export(body: ExportIn, request: Request, p: Principal = Depends(require("imagenes:exportar"))):
    audit.record(module="imagenes", operation=f"exportar_{body.tipo}", user=p.user, correlation_id=_cid(request), input_summary=body.model_dump())
    return {"registrado": True}


@router.get("/datasets/{ds_id}/stats.xlsx")
def stats_xlsx(ds_id: int, request: Request, p: Principal = Depends(require("imagenes:exportar")), db: Session = Depends(get_db)):
    """Todas las tablas descriptivas en un libro Excel, cada hoja con su nota interpretativa."""
    d = _ds(db, ds_id)
    items = [_item_out(i) for i in _items(db, ds_id)]
    st = S.image_level(S.image_table(items)) if items else {}
    px = S.pixel_level(items, _loader) if items else None
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        meta = pd.DataFrame([{"campo": k, "valor": v} for k, v in _ds_out(d, len(items)).items() if k not in ("last_validation",)])
        meta.astype(str).to_excel(xw, sheet_name="Dataset", index=False)
        blocks = [(k, st[k]) for k in ("cobertura", "dimensiones", "faltantes", "grupos_etiquetas", "geografia") if k in st]
        if px and px["por_banda"]:
            blocks.append(("pixel", {"titulo": "Estadística por banda (nivel de píxel)", "datos": px["por_banda"],
                                     "interpretacion": px["interpretacion"], "limitaciones": px["limitaciones"]}))
        for key, b in blocks:
            df = pd.DataFrame(b["datos"])
            sheet = key[:28]
            df.to_excel(xw, sheet_name=sheet, index=False, startrow=3)
            ws = xw.sheets[sheet]
            ws.cell(row=1, column=1, value=b["titulo"])
            ws.cell(row=2, column=1, value=f"Interpretación: {b['interpretacion']}")
            ws.cell(row=3, column=1, value=f"Limitaciones: {b['limitaciones']}")
    audit.record(module="imagenes", operation="exportar_estadisticas_excel", user=p.user, correlation_id=_cid(request),
                 input_summary={"dataset_id": ds_id}, output_summary={"hojas": 1 + len(blocks) if items else 1})
    return StreamingResponse(io.BytesIO(buf.getvalue()), media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                             headers={"Content-Disposition": f"attachment; filename=estadistica_imagenes_{d.code}.xlsx"})
