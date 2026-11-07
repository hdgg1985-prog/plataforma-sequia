"""Artefactos firmados (HMAC-SHA256) y versiones del entorno.

Un modelo serializado sólo se deserializa si su firma coincide con la clave de la instalación
(``SECRET_KEY``): ``joblib.load`` ejecuta código arbitrario y nunca debe aplicarse a un archivo no verificado.
"""
from __future__ import annotations

import hashlib
import hmac
import importlib.metadata as md
import platform
import sys
from pathlib import Path

import joblib

PACKAGES = ["numpy", "pandas", "scikit-learn", "xgboost", "lightgbm", "optuna", "scipy", "streamlit", "plotly", "sqlalchemy"]


def versions() -> dict:
    out = {"python": sys.version.split()[0], "plataforma": platform.platform()}
    for p in PACKAGES:
        try:
            out[p] = md.version(p)
        except md.PackageNotFoundError:
            out[p] = "no instalado"
    return out


def _key() -> bytes:
    from backend.core.config import get_settings
    k = get_settings().secret_key
    if not k:
        raise RuntimeError("SECRET_KEY no definida: no se pueden firmar ni verificar artefactos")
    return k.encode()


def sign_file(path: Path) -> str:
    sig = hmac.new(_key(), Path(path).read_bytes(), hashlib.sha256).hexdigest()
    Path(str(path) + ".sig").write_text(sig, encoding="utf-8")
    return sig


def dump_signed(obj, path: Path) -> dict:
    joblib.dump(obj, path)
    data = Path(path).read_bytes()
    return {"archivo": Path(path).name, "sha256": hashlib.sha256(data).hexdigest(), "firma_hmac": sign_file(path)}


def load_signed(path: Path):
    sigf = Path(str(path) + ".sig")
    if not sigf.exists():
        raise PermissionError(f"Artefacto sin firma: {Path(path).name} (no se deserializa)")
    expected = hmac.new(_key(), Path(path).read_bytes(), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected, sigf.read_text(encoding="utf-8").strip()):
        raise PermissionError(f"Firma inválida: {Path(path).name} (no se deserializa)")
    return joblib.load(path)
