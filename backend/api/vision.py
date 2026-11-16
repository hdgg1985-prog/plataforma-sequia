"""Explicabilidad de imágenes (Fase 4). Puerta de compatibilidad: sólo modelos de visión registrados y firmados."""
from __future__ import annotations

import hashlib
import io
import json
import uuid
from pathlib import Path

import numpy as np
from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.audit import service as audit
from backend.core.config import get_settings
from backend.core.database import get_db
from backend.models.entities import ImageDataset, ImageExplanation, ImageItem, MLModel, NestedRun, ReferenceMask, VisionModel
from backend.security.deps import Principal, require
from ml.vision import torch_available
from ml.vision.compat import tabular_capabilities

router = APIRouter(prefix="/vision", tags=["Explicabilidad de imágenes"])
FILES = {"heatmap.png": "image/png", "overlay.png": "image/png"}


def _cid(r: Request):
    return getattr(r.state, "correlation_id", None)


def vision_root() -> Path:
    d = get_settings().artifacts_dir / "vision"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _model_meta(vm: VisionModel) -> dict:
    return {"id": vm.id, "sha256": vm.sha256, "arch": vm.arch, "task": vm.task, "classes": vm.classes, "transform": vm.transform, **vm.extra}


def _caps(vm: VisionModel) -> dict:
    ok, ver = torch_available()
    if not ok:
        return {"gradcampp": False, "atencion": False, "motivo": ver}
    from ml.vision.compat import capabilities
    from ml.vision.models import build
    return capabilities(build(vm.arch, **vm.extra.get("kwargs", {})))


@router.get("/status")
def status(p: Principal = Depends(require("imagenes:ver")), db: Session = Depends(get_db)):
    ok, ver = torch_available()
    vms = list(db.execute(select(VisionModel).order_by(VisionModel.id)).scalars())
    tab = sorted({m.algorithm for m in db.execute(select(MLModel)).scalars()} | {m for r in db.execute(select(NestedRun)).scalars() for m in r.models})
    return {"torch": {"disponible": ok, "detalle": ver, "dispositivo": "CPU" if ok else None},
            "modelos_vision": [{"id": v.id, "nombre": v.name, "arquitectura": v.arch, "tarea": v.task, "clases": v.classes, "sha256": v.sha256,
                                "sintetico": v.is_synthetic, "procedencia": v.provenance, "capacidades": _caps(v)} for v in vms],
            "modelos_tabulares": [tabular_capabilities(t) for t in tab],
            "mascaras_referencia": db.execute(select(func.count()).select_from(ReferenceMask)).scalar(),
            "estado_modulo": "operativo" if (ok and vms) else "pendiente",
            "requisito_faltante": None if (ok and vms) else
            ("No hay un modelo de visión entrenado y registrado (CNN o Vision Transformer con pesos firmados), ni imágenes etiquetadas para "
             "entrenarlo. Grad-CAM++ y los mapas de atención permanecen PENDIENTES; los modelos actuales son tabulares." if ok else
             f"{ver}; además no hay modelos de visión registrados. Instale requirements-vision.txt sólo si se dispone de un modelo de imagen.")}


@router.get("/models")
def models(p: Principal = Depends(require("imagenes:ver")), db: Session = Depends(get_db)):
    return status(p, db)["modelos_vision"]


class ExplainIn(BaseModel):
    image_uid: str
    model_id: int
    method: str = Field(pattern="^(gradcampp|atencion|rollout)$")
    target: int = Field(ge=0)
    layer: str | None = Field(None, max_length=120, pattern=r"^[A-Za-z0-9_.]*$")
    head: int | None = Field(None, ge=0)


def _image(db: Session, uid: str):
    it = db.execute(select(ImageItem).where(ImageItem.uid == uid)).scalar()
    if it is None:
        raise HTTPException(404, "Imagen no encontrada")
    ds = db.get(ImageDataset, it.dataset_id)
    return it, ds


def _rgb(it: ImageItem) -> np.ndarray:
    from ml.images.ingest import read_array
    p = (get_settings().images_dir / it.storage_path).resolve()
    if get_settings().images_dir.resolve() not in p.parents:
        raise HTTPException(500, "Ruta inválida")
    arr, _, _ = read_array(p, it.fmt, 1024)
    if arr.shape[0] < 3:
        arr = np.repeat(arr[:1], 3, axis=0)
    a = arr[:3].astype(float)
    if a.max() > 255:
        a = 255 * (a - a.min()) / max(a.max() - a.min(), 1e-9)
    return np.moveaxis(a, 0, -1).astype(np.uint8)


@router.post("/explain")
def explain(body: ExplainIn, request: Request, p: Principal = Depends(require("imagenes:ejecutar")), db: Session = Depends(get_db)):
    ok, ver = torch_available()
    if not ok:
        raise HTTPException(409, f"No evaluable: {ver}")
    vm = db.get(VisionModel, body.model_id)
    if vm is None:
        raise HTTPException(404, "Modelo de visión no registrado")
    caps = _caps(vm)
    if body.method == "gradcampp":
        if not caps["gradcampp"]:
            raise HTTPException(409, f"Grad-CAM++ no disponible para este modelo: {caps['motivo']}")
        if body.layer not in caps["capas_cam"]:
            raise HTTPException(422, f"Capa incompatible: use una capa convolucional {caps['capas_cam']}")
    elif not caps["atencion"]:
        raise HTTPException(409, f"Mapas de atención no disponibles: {caps['motivo']}")
    it, ds = _image(db, body.image_uid)
    from ml.vision.models import load_checkpoint
    from ml.vision.service import run
    try:
        model = load_checkpoint(vm.arch, vision_root() / vm.file_path, vm.sha256, **vm.extra.get("kwargs", {}))
    except PermissionError as e:
        raise HTTPException(409, str(e)) from e
    pv = it.provided or {}
    meta = run(_rgb(it), {"uid": it.uid, "sha256": it.sha256, "dataset_id": it.dataset_id, "dataset_sha256": ds.package_sha256, "license": pv.get("license") or ds.license,
                          "source": ds.url or ds.doi or ds.organization, "site": pv.get("site"), "basin": pv.get("basin"), "acquired_at": pv.get("acquired_at"),
                          "group_id": it.group_id}, model, _model_meta(vm), body.method, body.target, body.layer, body.head, out_root=vision_root() / "explicaciones")
    if meta.get("cache") != "reutilizada":
        db.add(ImageExplanation(explanation_id=meta["explicacion_id"], run_id=meta["run_id"], image_uid=it.uid, model_id=vm.id, method=body.method,
                                target=body.target, layer=meta.get("capa"), status=meta["estado"], meta=json.loads(json.dumps(meta, default=str)), user_id=p.user.id))
        db.commit()
    audit.record(module="imagenes", operation="explicacion_imagen", status="EXITO" if meta["estado"] == "evaluado" else "ERROR", user=p.user,
                 correlation_id=_cid(request), input_summary={**body.model_dump(), "imagen_sha256": it.sha256[:16], "modelo_sha256": vm.sha256[:16]},
                 output_summary={"explicacion_id": meta["explicacion_id"][:16], "estado": meta["estado"], "cache": meta.get("cache")},
                 result=meta.get("motivo"))
    return {k: v for k, v in meta.items() if k not in ("por_cabeza",)} | ({"por_cabeza": meta["por_cabeza"]} if "por_cabeza" in meta else {})


@router.get("/explanations")
def explanations(image_uid: str | None = None, p: Principal = Depends(require("imagenes:ver")), db: Session = Depends(get_db)):
    q = select(ImageExplanation).order_by(ImageExplanation.id.desc())
    if image_uid:
        q = q.where(ImageExplanation.image_uid == image_uid)
    return [{"explicacion_id": e.explanation_id, "run_id": e.run_id, "imagen": e.image_uid, "modelo_id": e.model_id, "metodo": e.method, "clase": e.target,
             "capa": e.layer, "estado": e.status, "meta": e.meta, "fecha": e.created_at} for e in db.execute(q.limit(500)).scalars()]


@router.get("/explanations/{eid}/{name}")
def explanation_file(eid: str, name: str, request: Request, p: Principal = Depends(require("imagenes:exportar"))):
    if name not in FILES or len(eid) != 64 or not all(c in "0123456789abcdef" for c in eid):
        raise HTTPException(404, "Artefacto no disponible")
    f = vision_root() / "explicaciones" / eid / name
    if not f.exists():
        raise HTTPException(404, "Artefacto no disponible")
    audit.record(module="imagenes", operation="descargar_explicacion", user=p.user, correlation_id=_cid(request), input_summary={"explicacion_id": eid[:16], "archivo": name})
    return Response(f.read_bytes(), media_type=FILES[name])


@router.post("/masks/{image_uid}", status_code=201)
async def upload_mask(image_uid: str, request: Request, file: UploadFile = File(...), source: str = Form(..., min_length=3, max_length=300),
                      license: str | None = Form(None), classes: str = Form("{}"), p: Principal = Depends(require("imagenes:editar")),
                      db: Session = Depends(get_db)):
    from ml.vision.masks import read_categorical_png
    it, _ = _image(db, image_uid)
    content = await file.read()
    if content[:8] != b"\x89PNG\r\n\x1a\n":
        raise HTTPException(422, "La máscara de referencia debe ser un PNG de etiquetas (un canal)")
    try:
        lab = read_categorical_png(content)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    if lab.shape != (it.height, it.width):
        raise HTTPException(422, f"Máscara no alineada: {lab.shape[1]}×{lab.shape[0]} px; la imagen es {it.width}×{it.height} px")
    try:
        cls = json.loads(classes)
    except ValueError as e:
        raise HTTPException(422, "«classes» debe ser JSON {valor: nombre}") from e
    rel = f"mascaras/{uuid.uuid4().hex}.png"
    (vision_root() / "mascaras").mkdir(exist_ok=True)
    (vision_root() / rel).write_bytes(content)
    m = ReferenceMask(image_uid=image_uid, file_path=rel, sha256=hashlib.sha256(content).hexdigest(), source=source, license=license, classes=cls, created_by=p.user.id)
    db.add(m)
    db.commit()
    audit.record(module="imagenes", operation="cargar_mascara_referencia", user=p.user, correlation_id=_cid(request),
                 input_summary={"imagen": image_uid, "fuente": source}, output_summary={"sha256": m.sha256[:16], "clases": sorted(map(int, np.unique(lab)))})
    return {"id": m.id, "sha256": m.sha256, "clases_presentes": sorted(map(int, np.unique(lab)))}


@router.get("/masks/{image_uid}/metrics")
def mask_metrics(image_uid: str, explanation_id: str, threshold: float = 0.5, p: Principal = Depends(require("imagenes:ver")), db: Session = Depends(get_db)):
    """Localización de la máscara de EXPLICACIÓN frente a la referencia (no mide fidelidad ni causalidad)."""
    from PIL import Image

    from ml.vision.masks import Mask, explanation_mask, read_categorical_png, segmentation_metrics
    ref = db.execute(select(ReferenceMask).where(ReferenceMask.image_uid == image_uid).order_by(ReferenceMask.id.desc())).scalars().first()
    if ref is None:
        return segmentation_metrics(None, None)
    f = vision_root() / "explicaciones" / explanation_id / "mapa.npy"
    if not f.exists():
        raise HTTPException(404, "Explicación no encontrada")
    lab = read_categorical_png((vision_root() / ref.file_path).read_bytes())
    mp = np.load(f)
    mp_full = np.asarray(Image.fromarray((mp * 255).astype(np.uint8)).resize((lab.shape[1], lab.shape[0]), Image.BILINEAR), float) / 255
    out = segmentation_metrics(Mask("referencia", (lab > 0).astype(np.uint8), ref.source), explanation_mask(mp_full, threshold, explanation_id))
    out["fuente_referencia"], out["umbral_visualizacion"] = ref.source, threshold
    return out


_ = io
