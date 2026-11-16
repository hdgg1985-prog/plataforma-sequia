"""Máscaras: referencia (ground truth), predicha (segmentación del modelo) y de EXPLICACIÓN (derivada de un
mapa con un umbral de visualización). Nunca se confunden ni se renombran entre sí."""
from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
from PIL import Image

KINDS = {"referencia": "Máscara de referencia (ground truth, fuente independiente)",
         "predicha": "Máscara predicha por un modelo de segmentación",
         "explicacion": "Máscara de explicación DERIVADA de un mapa (umbral de visualización; no es segmentación verdadera)"}


@dataclass(frozen=True)
class Mask:
    kind: str
    labels: np.ndarray            # enteros por píxel
    source: str
    threshold: float | None = None

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"Tipo de máscara desconocido: {self.kind}")
        if self.kind == "explicacion" and self.threshold is None:
            raise ValueError("Una máscara de explicación debe registrar su umbral de visualización")
        if not np.issubdtype(np.asarray(self.labels).dtype, np.integer):
            raise ValueError("Las máscaras son categóricas (enteros)")

    @property
    def title(self) -> str:
        return KINDS[self.kind] + (f" – umbral {self.threshold:.2f}" if self.threshold is not None else "")


def explanation_mask(heatmap: np.ndarray, threshold: float, source: str) -> Mask:
    return Mask("explicacion", (np.asarray(heatmap) >= threshold).astype(np.uint8), source, float(threshold))


def segmentation_metrics(reference: Mask | None, other: Mask | None) -> dict:
    """Dice, IoU, precisión y recall por clase. No se calculan sin referencia válida y alineada."""
    if reference is None or reference.kind != "referencia":
        return {"estado": "no evaluable", "motivo": "no existe máscara de referencia (ground truth)"}
    if other is None:
        return {"estado": "no evaluable", "motivo": "no hay máscara a comparar"}
    r, o = np.asarray(reference.labels), np.asarray(other.labels)
    if r.shape != o.shape:
        return {"estado": "no evaluable", "motivo": f"máscaras no alineadas: {r.shape} vs {o.shape}"}
    rows = []
    for c in sorted(set(np.unique(r)) | set(np.unique(o))):
        rt, ot = r == c, o == c
        tp, fp, fn = int((rt & ot).sum()), int((~rt & ot).sum()), int((rt & ~ot).sum())
        rows.append({"clase": int(c), "soporte_pixeles": int(rt.sum()), "dice": 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else None,
                     "iou": tp / (tp + fp + fn) if (tp + fp + fn) else None, "precision": tp / (tp + fp) if (tp + fp) else None,
                     "recall": tp / (tp + fn) if (tp + fn) else None})
    nota = ("Métricas de SEGMENTACIÓN." if other.kind == "predicha" else
            "Métricas de LOCALIZACIÓN de una máscara de explicación frente a la referencia: no miden fidelidad ni causalidad.")
    return {"estado": "evaluado", "por_clase": rows, "comparada": other.kind, "umbral": other.threshold, "nota": nota}


def categorical_png(labels: np.ndarray, size: tuple[int, int] | None = None) -> bytes:
    """PNG de una máscara categórica sin interpolación (modo L; reescalado por vecino más cercano)."""
    im = Image.fromarray(np.asarray(labels).astype(np.uint8), mode=None)
    if size and im.size != size:
        im = im.resize(size, Image.NEAREST)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def read_categorical_png(content: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(content)) as im:
        if im.mode not in ("L", "P", "1", "I", "I;16"):
            raise ValueError("La máscara debe ser una imagen de etiquetas de un solo canal (L/P)")
        return np.asarray(im).astype(np.int32)


def heatmap_png(m: np.ndarray, size: tuple[int, int] | None = None, cmap: str = "viridis", vmin: float = 0.0, vmax: float = 1.0) -> bytes:
    import matplotlib
    c = matplotlib.colormaps[cmap]
    z = np.clip((np.asarray(m, float) - vmin) / max(vmax - vmin, 1e-12), 0, 1)
    rgb = (c(z)[..., :3] * 255).astype(np.uint8)
    im = Image.fromarray(rgb)
    if size and im.size != size:
        im = im.resize(size, Image.BILINEAR)
    buf = io.BytesIO()
    im.save(buf, format="PNG", dpi=(300, 300))
    return buf.getvalue()


def overlay_png(image_rgb: np.ndarray, m: np.ndarray, alpha: float = 0.45, cmap: str = "viridis") -> bytes:
    import matplotlib
    h, w = image_rgb.shape[:2]
    mm = np.asarray(Image.fromarray((np.clip(m, 0, 1) * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR), float) / 255
    col = matplotlib.colormaps[cmap](mm)[..., :3] * 255
    out = (1 - alpha) * image_rgb[..., :3].astype(float) + alpha * col
    buf = io.BytesIO()
    Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).save(buf, format="PNG", dpi=(300, 300))
    return buf.getvalue()
