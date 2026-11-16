"""Grad-CAM++ y captura de atención REAL para modelos de PyTorch.

Grad-CAM++ (Chattopadhay et al., 2018): con activaciones A^k y gradientes g = ∂y_c/∂A^k de la puntuación
objetivo y_c (logit de la clase, antes de softmax),
    α = g² / (2g² + Σ_ij A · g³)      (denominador 0 → 1)
    w_k = Σ_ij α · ReLU(g)
    L = ReLU(Σ_k w_k A^k), normalizado a [0, 1] por su máximo.
El mapa se reescala bilinealmente al tamaño de ENTRADA del modelo; la alineación con la imagen original
depende de la transformación registrada (redimensionado directo, sin recorte).

Atención: se capturan los pesos que devuelve cada ``nn.MultiheadAttention`` llamándolo con
``need_weights=True, average_attn_weights=False``; la salida del módulo no cambia (mismo cálculo).
"""
from __future__ import annotations

import contextlib

import numpy as np


class NotEvaluable(Exception):
    """La explicación no es computable para esta capa/modelo/entrada (estado informativo)."""


def gradcampp(model, x, target_class: int, layer_name: str, output_index: int | None = None) -> dict:
    import torch
    import torch.nn.functional as F
    modules = dict(model.named_modules())
    if layer_name not in modules:
        raise NotEvaluable(f"La capa «{layer_name}» no existe en el modelo")
    layer = modules[layer_name]
    store = {}

    def fwd(_m, _i, out):
        if not isinstance(out, torch.Tensor) or out.dim() != 4:
            store["bad"] = f"la salida de «{layer_name}» no es un tensor espacial (N, C, H, W)"
            return
        store["A"] = out
        if out.requires_grad:
            out.register_hook(lambda g: store.__setitem__("G", g))

    h = layer.register_forward_hook(fwd)
    model.eval()
    try:
        with torch.enable_grad():
            x = x.clone().detach().requires_grad_(False)
            logits = model(x)
            if isinstance(logits, (tuple, list)):
                logits = logits[output_index or 0]
            if "bad" in store:
                raise NotEvaluable(store["bad"])
            if target_class < 0 or target_class >= logits.shape[1]:
                raise NotEvaluable(f"Clase objetivo {target_class} fuera de rango (0–{logits.shape[1] - 1})")
            score = logits[0, target_class]
            model.zero_grad(set_to_none=True)
            if not score.requires_grad:
                raise NotEvaluable("La puntuación objetivo no depende de parámetros diferenciables")
            score.backward()
    finally:
        h.remove()
    if "A" not in store:
        raise NotEvaluable(f"La capa «{layer_name}» no se ejecutó en el paso hacia adelante")
    if "G" not in store or store["G"] is None:
        raise NotEvaluable(f"La capa «{layer_name}» no recibe gradientes de la puntuación objetivo (fuera del grafo o desconectada)")
    A, G = store["A"].detach()[0], store["G"].detach()[0]            # (C, H, W)
    if not torch.isfinite(G).all() or not torch.isfinite(A).all():
        raise NotEvaluable("Activaciones o gradientes no finitos")
    if float(G.abs().max()) == 0.0:
        raise NotEvaluable("Gradientes nulos en la capa: la explicación no es computable")
    g2, g3 = G ** 2, G ** 3
    denom = 2 * g2 + A.sum(dim=(1, 2), keepdim=True) * g3
    denom = torch.where(denom != 0, denom, torch.ones_like(denom))
    alpha = g2 / denom
    w = (alpha * F.relu(G)).sum(dim=(1, 2))                           # (C,)
    cam = F.relu((w[:, None, None] * A).sum(0))
    mx = float(cam.max())
    if mx <= 0 or not np.isfinite(mx):
        raise NotEvaluable("Mapa vacío (todas las contribuciones positivas son cero)")
    cam = cam / mx
    up = F.interpolate(cam[None, None], size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0].clamp(0, 1)
    arr = up.numpy().astype(np.float32)
    saturated = float((arr > 0.99).mean())
    return {"mapa": arr, "mapa_capa": cam.numpy().astype(np.float32), "forma_activacion": list(A.shape), "forma_gradiente": list(G.shape),
            "puntuacion": float(score.detach()), "clase": int(target_class), "capa": layer_name,
            "logits": logits.detach()[0].numpy().astype(float).tolist(),
            "aviso": "mapa saturado (>50 % de píxeles en el máximo)" if saturated > 0.5 else None,
            "metodo": "Grad-CAM++ (Chattopadhay et al., 2018) sobre el logit de la clase; reescalado bilineal al tamaño de entrada"}


@contextlib.contextmanager
def capture_attention(model):
    """Captura los pesos reales (N, cabezas, L, L) de cada nn.MultiheadAttention durante el forward."""
    import torch
    import torch.nn as nn
    caught, originals = {}, {}
    fast = getattr(getattr(torch.backends, "mha", None), "get_fastpath_enabled", None)
    prev = fast() if fast else None
    if fast:
        torch.backends.mha.set_fastpath_enabled(False)   # la ruta rápida no devuelve pesos; el cálculo es el mismo
    for name, m in model.named_modules():
        if isinstance(m, nn.MultiheadAttention):
            originals[name] = m.forward

            def wrapped(*a, _orig=m.forward, _name=name, **kw):
                kw["need_weights"] = True
                kw["average_attn_weights"] = False
                out, w = _orig(*a, **kw)
                caught[_name] = w.detach()
                return out, w
            m.forward = wrapped
    try:
        yield caught
    finally:
        for name, m in model.named_modules():
            if name in originals:
                m.forward = originals[name]
        if fast:
            torch.backends.mha.set_fastpath_enabled(prev)


def attention_maps(model, x, grid: tuple[int, int], patch: int, cls_index: int = 0) -> dict:
    import torch
    model.eval()
    with torch.no_grad(), capture_attention(model) as caught:
        logits = model(x)
    if not caught:
        raise NotEvaluable("El modelo no expuso pesos de atención (implementación optimizada o sin nn.MultiheadAttention)")
    layers = {}
    for name, w in caught.items():
        w = w[0].numpy()                                             # (heads, L, L)
        L = w.shape[-1]
        if L != 1 + grid[0] * grid[1]:
            raise NotEvaluable(f"{name}: {L} tokens no corresponden a 1 CLS + {grid[0]}×{grid[1]} parches")
        layers[name] = w
    return {"capas": layers, "logits": logits[0].numpy().astype(float).tolist(), "grid": list(grid), "patch": patch, "cls": cls_index}


def tokens_to_map(values: np.ndarray, grid: tuple[int, int], patch: int) -> np.ndarray:
    """Valores por parche (orden fila por fila) → mapa del tamaño de la entrada; cada parche cubre exactamente
    su bloque patch×patch (sin interpolación, conserva la geometría)."""
    gh, gw = grid
    v = np.asarray(values, float).reshape(gh, gw)
    return np.kron(v, np.ones((patch, patch)))


def cls_attention(weights: np.ndarray, head: int | None = None) -> np.ndarray:
    """Atención del token CLS hacia los parches (cabeza individual o promedio de cabezas)."""
    w = weights[head] if head is not None else weights.mean(0)
    return w[0, 1:]


def attention_rollout(layer_weights: list[np.ndarray], residual: float = 0.5) -> np.ndarray:
    """Abnar y Zuidema (2020): promedio de cabezas, Â = residual·I + (1−residual)·A, filas renormalizadas,
    producto de capas en orden; devuelve la fila CLS → parches."""
    R = None
    for w in layer_weights:
        a = w.mean(0)
        a = residual * np.eye(a.shape[0]) + (1 - residual) * a
        a = a / a.sum(-1, keepdims=True)
        R = a if R is None else a @ R
    return R[0, 1:]


def normalize01(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, float)
    lo, hi = float(np.nanmin(m)), float(np.nanmax(m))
    return np.zeros_like(m) if hi <= lo else (m - lo) / (hi - lo)
