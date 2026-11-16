"""Arquitecturas definidas EN CÓDIGO y carga segura de checkpoints.

Sólo se cargan ``state_dict`` firmados (HMAC con la clave de la instalación) con ``torch.load(weights_only=True)``
sobre una arquitectura de esta lista; nunca se deserializan módulos completos ni rutas del navegador.
"""
from __future__ import annotations

import hashlib
from pathlib import Path


def _nn():
    import torch.nn as nn
    return nn


def tiny_cnn(num_classes: int = 2, channels: int = 3):
    nn = _nn()

    class TinyCNN(nn.Module):
        """CNN pequeña (2 convoluciones). Capas CAM: «features.0», «features.2»."""
        def __init__(self):
            super().__init__()
            self.features = nn.Sequential(nn.Conv2d(channels, 8, 3, padding=1), nn.ReLU(), nn.Conv2d(8, 16, 3, padding=1), nn.ReLU())
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.head = nn.Linear(16, num_classes)

        def forward(self, x):
            return self.head(self.pool(self.features(x)).flatten(1))
    return TinyCNN()


def tiny_vit(num_classes: int = 2, channels: int = 3, img: int = 32, patch: int = 8, dim: int = 32, heads: int = 4, depth: int = 2):
    import torch
    nn = _nn()

    class TinyViT(nn.Module):
        """ViT pequeño: parches patch×patch, token CLS, «depth» capas TransformerEncoder (nn.MultiheadAttention)."""
        def __init__(self):
            super().__init__()
            self.patch, self.grid = patch, (img // patch, img // patch)
            self.embed = nn.Conv2d(channels, dim, patch, stride=patch)
            self.cls = nn.Parameter(torch.zeros(1, 1, dim))
            self.pos = nn.Parameter(torch.zeros(1, 1 + self.grid[0] * self.grid[1], dim))
            self.blocks = nn.ModuleList([nn.TransformerEncoderLayer(dim, heads, dim * 2, dropout=0.0, batch_first=True) for _ in range(depth)])
            self.head = nn.Linear(dim, num_classes)

        def forward(self, x):
            t = self.embed(x).flatten(2).transpose(1, 2)
            t = torch.cat([self.cls.expand(len(t), -1, -1), t], 1) + self.pos
            for b in self.blocks:
                t = b(t)
            return self.head(t[:, 0])
    return TinyViT()


ARCHITECTURES = {"tiny_cnn": tiny_cnn, "tiny_vit": tiny_vit}


def build(arch: str, **kw):
    if arch not in ARCHITECTURES:
        raise ValueError(f"Arquitectura no registrada en código: {arch}")
    return ARCHITECTURES[arch](**kw)


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_checkpoint(model, path: Path) -> dict:
    import torch

    from ml.nested.artifacts import sign_file
    torch.save(model.state_dict(), path)
    return {"sha256": file_sha256(path), "firma_hmac": sign_file(path)}


def load_checkpoint(arch: str, path: Path, expected_sha: str, **kw):
    """Verifica SHA-256 y firma HMAC antes de cargar los pesos (weights_only)."""
    import hmac as _h

    import torch

    from ml.nested.artifacts import _key
    p = Path(path)
    if file_sha256(p) != expected_sha:
        raise PermissionError("El SHA-256 del checkpoint no coincide con el registrado")
    sig = Path(str(p) + ".sig")
    if not sig.exists() or not _h.compare_digest(_h.new(_key(), p.read_bytes(), hashlib.sha256).hexdigest(), sig.read_text().strip()):
        raise PermissionError("Checkpoint sin firma válida: no se carga")
    model = build(arch, **kw)
    model.load_state_dict(torch.load(p, map_location="cpu", weights_only=True))
    model.eval()
    return model


def preprocess(image_rgb, size: int, mean, std):
    """Transformación registrada: redimensionado directo (bilineal, sin recorte) a size×size, [0,1], normalización."""
    import numpy as np
    import torch
    from PIL import Image
    im = Image.fromarray(np.asarray(image_rgb).astype("uint8")).convert("RGB").resize((size, size), Image.BILINEAR)
    a = np.asarray(im, dtype="float32") / 255.0
    a = (a - np.asarray(mean, dtype="float32")) / np.asarray(std, dtype="float32")
    return torch.from_numpy(a.transpose(2, 0, 1))[None]
