"""Cálculo reproducible de explicaciones y artefactos derivados (la imagen original nunca se modifica)."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ml.vision import explain as X
from ml.vision import masks as MK

CAPTION_LIMITS = ("El mapa muestra regiones ASOCIADAS a la puntuación del modelo según el método indicado; no prueba causalidad, no valida la "
                  "precisión del modelo, no es un índice oficial de sequía ni mide precipitación, caudal o disponibilidad hídrica.")


def explanation_id(image_sha: str, model_sha: str, method: str, target: int, layer: str | None, transform: dict, params: dict) -> str:
    """Mismo insumo → mismo identificador; cambiar imagen, checkpoint, capa, clase o transformación lo cambia (invalida la caché)."""
    blob = json.dumps({"img": image_sha, "model": model_sha, "m": method, "c": int(target), "layer": layer, "t": transform, "p": params},
                      sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


def caption(meta: dict) -> str:
    return (f"Qué representa: {meta['metodo_nombre']} para la clase «{meta['clase_nombre']}» (puntuación {meta['puntuacion']:.4f}). "
            f"Imagen {meta['imagen_uid'][:8]} (SHA-256 {meta['imagen_sha256'][:12]}…), dataset {meta.get('dataset_id')}, run {meta['run_id'][:8]}. "
            f"Arquitectura {meta['arquitectura']}; {('capa ' + str(meta['capa'])) if meta.get('capa') else ''}{(' ' + meta['atencion_detalle']) if meta.get('atencion_detalle') else ''}. "
            f"Entrada {meta['tamano_entrada']}×{meta['tamano_entrada']} px desde {meta['tamano_original']} px, {meta['canales']} canales; "
            f"preprocesamiento: {meta['transformacion']['descripcion']}. Cómo interpretar: valores altos (colores claros) = mayor asociación con la "
            f"puntuación de esa clase; la escala está normalizada a [0, 1] POR IMAGEN y no es comparable entre imágenes. Limitaciones: {CAPTION_LIMITS}")


def run(image_rgb: np.ndarray, image_meta: dict, model, model_meta: dict, method: str, target: int, layer: str | None = None,
        head: int | None = None, agg: str = "promedio", out_root: Path | None = None) -> dict:
    """Calcula (o reutiliza) una explicación. ``image_meta``: uid, sha256, dataset_id, tamaño; ``model_meta``: id, sha256, arch, clases, transform."""
    from ml.vision.models import preprocess
    t = model_meta["transform"]
    params = {"cabeza": head, "agregacion": agg}
    eid = explanation_id(image_meta["sha256"], model_meta["sha256"], method, target, layer, t, params)
    d = (out_root / eid) if out_root else None
    if d and (d / "meta.json").exists():
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        meta["cache"] = "reutilizada"
        return meta
    x = preprocess(image_rgb, t["size"], t["mean"], t["std"])
    run_id = hashlib.sha256(f"{eid}|{datetime.now(timezone.utc).isoformat()}".encode()).hexdigest()[:32]
    meta = {"explicacion_id": eid, "run_id": run_id, "imagen_uid": image_meta["uid"], "imagen_sha256": image_meta["sha256"],
            "dataset_id": image_meta.get("dataset_id"), "dataset_sha256": image_meta.get("dataset_sha256"), "licencia": image_meta.get("license"),
            "fuente": image_meta.get("source"), "modelo_id": model_meta.get("id"), "modelo_sha256": model_meta["sha256"], "arquitectura": model_meta["arch"],
            "tarea": model_meta.get("task", "clasificacion"), "clase": int(target), "clase_nombre": model_meta["classes"][target] if target < len(model_meta["classes"]) else str(target),
            "transformacion": t, "tamano_original": f"{image_rgb.shape[1]}×{image_rgb.shape[0]}", "tamano_entrada": t["size"], "canales": int(x.shape[1]),
            "capa": layer, "parametros": params, "metodo": method, "fecha": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "contexto": {k: image_meta.get(k) for k in ("site", "basin", "acquired_at", "group_id")}}
    try:
        import torch
        meta["versiones"] = {"torch": torch.__version__}
        if method == "gradcampp":
            r = X.gradcampp(model, x, target, layer)
            mp = r["mapa"]
            meta.update(metodo_nombre="Grad-CAM++", puntuacion=r["puntuacion"], forma_activacion=r["forma_activacion"], aviso=r["aviso"], logits=r["logits"])
        elif method in ("atencion", "rollout"):
            grid, patch = tuple(model_meta["grid"]), int(model_meta["patch"])
            a = X.attention_maps(model, x, grid, patch)
            names = list(a["capas"])
            if method == "rollout":
                vals = X.attention_rollout([a["capas"][n] for n in names])
                meta["atencion_detalle"] = f"attention rollout sobre {len(names)} capas (residual 0,5, filas renormalizadas, promedio de cabezas)"
            else:
                lyr = layer or names[-1]
                if lyr not in a["capas"]:
                    raise X.NotEvaluable(f"Capa de atención «{lyr}» no disponible; opciones: {names}")
                vals = X.cls_attention(a["capas"][lyr], head)
                meta["atencion_detalle"] = f"atención CLS→parches, capa {lyr}, {'cabeza ' + str(head) if head is not None else 'promedio de cabezas'}"
                meta["capa"] = lyr
                meta["por_cabeza"] = [X.cls_attention(a["capas"][lyr], hh).tolist() for hh in range(a["capas"][lyr].shape[0])]
            mp = X.normalize01(X.tokens_to_map(vals, grid, patch))
            logits = np.asarray(a["logits"])
            meta.update(metodo_nombre="Pesos de atención (no es explicación causal ni prueba de fidelidad)", puntuacion=float(logits[target]), logits=a["logits"],
                        patch=patch, grid=list(grid))
        else:
            raise X.NotEvaluable(f"Método desconocido: {method}")
    except X.NotEvaluable as e:
        meta.update(estado="no evaluable", motivo=str(e), metodo_nombre=method, puntuacion=float("nan"))
        return meta
    if not np.isfinite(mp).all() or mp.shape != (t["size"], t["size"]):
        meta.update(estado="no evaluable", motivo=f"mapa no finito o desalineado {mp.shape}")
        return meta
    meta.update(estado="evaluado", forma_mapa=list(mp.shape), alineacion="mapa del tamaño de entrada; overlay reescalado al tamaño original (redimensionado directo, sin recorte)")
    meta["caption"] = caption(meta)
    if d:
        d.mkdir(parents=True, exist_ok=True)
        files = {"mapa.npy": None, "heatmap.png": MK.heatmap_png(mp, (image_rgb.shape[1], image_rgb.shape[0])),
                 "overlay.png": MK.overlay_png(image_rgb, mp)}
        np.save(d / "mapa.npy", mp)
        for n, b in files.items():
            if b is not None:
                (d / n).write_bytes(b)
        meta["artefactos"] = {n: hashlib.sha256((d / n).read_bytes()).hexdigest() for n in files}
        (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    meta["cache"] = "calculada"
    return meta
