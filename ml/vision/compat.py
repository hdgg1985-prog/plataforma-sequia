"""Puerta de compatibilidad metodológica: qué método de explicación admite cada modelo."""
from __future__ import annotations

TABULAR_METHODS = "coeficientes (lineales), importancia por permutación, importancia interna de árboles; SHAP cuando proceda"


def capabilities(model) -> dict:
    """Capacidades verificables del objeto de modelo (no se infieren por el nombre)."""
    out = {"gradcampp": False, "atencion": False, "capas_cam": [], "capas_atencion": [], "tipo": type(model).__name__, "motivo": ""}
    try:
        import torch.nn as nn
    except Exception:  # noqa: BLE001
        nn = None
    if nn is None or not isinstance(model, nn.Module):
        out["motivo"] = (f"Modelo «{type(model).__name__}» no es una red diferenciable de PyTorch: no tiene activaciones convolucionales ni pesos de "
                         f"atención. Use {TABULAR_METHODS}. No se generan Grad-CAM++ ni mapas de atención.")
        return out
    convs = [n for n, m in model.named_modules() if isinstance(m, nn.Conv2d)]
    mhas = [n for n, m in model.named_modules() if isinstance(m, nn.MultiheadAttention)]
    out["capas_cam"], out["capas_atencion"] = convs, mhas
    out["gradcampp"] = bool(convs) and any(p.requires_grad for p in model.parameters())
    out["atencion"] = bool(mhas)
    reasons = []
    if not out["gradcampp"]:
        reasons.append("sin capas Conv2d con gradientes accesibles: Grad-CAM++ no disponible")
    if not out["atencion"]:
        reasons.append("sin módulos de atención (nn.MultiheadAttention): mapas de atención no disponibles")
    out["motivo"] = "; ".join(reasons)
    return out


def tabular_capabilities(name: str) -> dict:
    return {"modelo": name, "gradcampp": False, "atencion": False,
            "metodos_validos": TABULAR_METHODS, "motivo": "modelo tabular sobre variables hidrometeorológicas: no procesa imágenes"}
