"""Reproducibilidad: versiones de bibliotecas, huellas SHA-256, configuración y artefactos de cada corrida."""
from __future__ import annotations

import hashlib
import json
import platform
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

BIBLIOTECAS = ["numpy", "pandas", "scipy", "sklearn", "xgboost", "optuna", "shap", "streamlit", "plotly",
               "matplotlib", "joblib"]


def versiones() -> dict:
    import importlib
    v = {"python": sys.version.split()[0], "sistema": platform.platform()}
    for b in BIBLIOTECAS:
        try:
            v[b] = importlib.import_module(b).__version__
        except Exception:  # noqa: BLE001
            v[b] = "no instalada"
    return v


def sha256_df(df: pd.DataFrame) -> str:
    h = pd.util.hash_pandas_object(df, index=False).to_numpy()
    return hashlib.sha256(h.tobytes()).hexdigest()


def sha256_archivo(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _json(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (pd.Timestamp, datetime)):
        return o.isoformat()
    if isinstance(o, pd.DataFrame):
        return o.to_dict(orient="records")
    if isinstance(o, pd.Series):
        return o.to_dict()
    return str(o)


def guardar_json(obj, path) -> None:
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=_json), encoding="utf-8")


def nueva_carpeta(base, etiqueta: str, huella: str) -> Path:
    sello = datetime.now().strftime("%Y%m%d_%H%M%S")
    p = Path(base) / f"{sello}_{etiqueta}_{huella[:8]}"
    p.mkdir(parents=True, exist_ok=True)
    return p


def guardar_modelo(paquete: dict, path) -> str:
    joblib.dump(paquete, path, compress=3)
    return sha256_archivo(path)


def cargar_modelo(path) -> dict:
    return joblib.load(path)


def listar_corridas(base) -> list[Path]:
    b = Path(base)
    if not b.exists():
        return []
    return sorted([p for p in b.iterdir() if (p / "resumen.json").exists()], reverse=True)
