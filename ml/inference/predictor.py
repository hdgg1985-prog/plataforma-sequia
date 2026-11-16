"""Inferencia con un artefacto de modelo (bundle joblib) y validación de entradas."""
from __future__ import annotations

import hashlib
import threading
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scipy.stats import norm

from ml.explainability import xai
from ml.preprocessing.spi import spi_category

_lock = threading.Lock()
Z90 = float(norm.ppf(0.90))      # 1,2816: |residuo| ≤ q80 ⇔ residuo entre los percentiles 10 y 90 si es simétrico
PROB_METODO = ("Indicativa: P(SPI-3 ≤ −1) = Φ((−1 − ŷ)/σ), con σ = q80 conformal / 1,2816 (residuos fuera de muestra de "
               "la validación cruzada, supuestos normales). Misma calidad que un clasificador aparte en la prueba 2015–2024 "
               "(Brier 0,111, AUC 0,66), sin superar a la climatología con significancia.")


def drought_probability(value: float, conformal: dict | None) -> float | None:
    """Probabilidad de sequía (SPI-3 ≤ −1) derivada del pronóstico de SPI-3 y de su error fuera de muestra."""
    if not conformal or conformal.get("q80") is None or not np.isfinite(value):
        return None
    return float(norm.cdf((-1.0 - value) / (float(conformal["q80"]) / Z90)))


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@lru_cache(maxsize=16)
def _load(path: str, sha: str) -> dict:
    return joblib.load(path)


def load_bundle(path: str, expected_sha: str) -> dict:
    """Carga el artefacto verificando su integridad (evita deserializar archivos alterados)."""
    if not Path(path).exists():
        raise FileNotFoundError(f"Artefacto no encontrado: {path}")
    actual = file_sha256(path)
    if actual != expected_sha:
        raise ValueError("La huella SHA-256 del artefacto no coincide con el registro: posible alteración")
    with _lock:
        return _load(path, actual)


def alert_level(task: str, value: float, threshold: float | None = None) -> str:
    """Categoría de apoyo (no aviso oficial) con reglas DOCUMENTADAS únicamente:
    regresión: categorías SPI de McKee et al. (1993) / OMM-N.º 1090 (≤ −1 moderada, ≤ −1,5 severa, ≤ −2 extrema);
    clasificación: score ≥ umbral registrado en el artefacto (elegido con predicciones OOF). Sin umbral no se clasifica."""
    if task == "regresion":
        if value <= -2:
            return "ALERTA EXTREMA"
        if value <= -1.5:
            return "ALERTA SEVERA"
        if value <= -1:
            return "ALERTA MODERADA"
        return "NORMAL"
    if threshold is None:
        return "SIN UMBRAL"
    return "ALERTA UMBRAL" if value >= threshold else "NORMAL"


def build_rows(bundle: dict, obs: pd.DataFrame, requests: list[tuple[str, pd.Timestamp]]) -> pd.DataFrame:
    """Construye las filas de características para pares (estación, mes de referencia)."""
    fb = bundle["feature_builder"]
    tab = fb.transform(obs, with_target=False)
    keys = pd.DataFrame(requests, columns=["station_code", "date"])
    keys["date"] = pd.to_datetime(keys["date"]).dt.to_period("M").dt.to_timestamp()
    rows = keys.merge(tab, on=["station_code", "date"], how="left", indicator=True)
    return rows


def validate_row(row: pd.Series, features: list[str]) -> list[str]:
    errs = []
    if row.get("_merge") == "left_only":
        errs.append("No existen observaciones para la estación y el mes de referencia indicados")
        return errs
    if pd.isna(row.get("spi3")):
        errs.append("SPI-3 no calculable en el mes de referencia (faltan ≥1 de los últimos 3 meses de precipitación)")
    n_missing = int(row[features].isna().sum())
    if n_missing > len(features) * 0.3:
        errs.append(f"Demasiadas variables faltantes ({n_missing}/{len(features)})")
    return errs


def predict_rows(bundle: dict, rows: pd.DataFrame, explain: bool = True) -> list[dict]:
    task, features, model = bundle["task"], bundle["features"], bundle["model"]
    out = []
    for _, row in rows.iterrows():
        errs = validate_row(row, features)
        base = {"station_code": row["station_code"], "ref_date": str(pd.Timestamp(row["date"]).date())}
        if errs:
            out.append({**base, "ok": False, "errores": errs})
            continue
        X = pd.DataFrame([row[features].astype(float).to_numpy()], columns=features)
        target = pd.Timestamp(row["date"]) + pd.DateOffset(months=bundle["horizon"])
        res = {**base, "ok": True, "target_date": str(target.date()), "task": task, "horizon": bundle["horizon"],
               "spi3_actual": float(row["spi3"]), "input": {f: (None if pd.isna(row[f]) else float(row[f])) for f in features}}
        if task == "regresion":
            v = float(model.predict(X)[0])
            c = bundle.get("conformal") or {}
            res.update(value=v, probability=drought_probability(v, c), probability_metodo=PROB_METODO if c else None, categoria=spi_category(v),
                       interval_low=v - c.get("q80", np.nan), interval_high=v + c.get("q80", np.nan),
                       interval95=[v - c.get("q95", np.nan), v + c.get("q95", np.nan)])
            res["alert_level"] = alert_level(task, v)
            interval = (res["interval_low"], res["interval_high"]) if c else None
        else:
            p = float(model.predict_proba(X)[0, 1])
            res.update(value=p, probability=p, interval_low=None, interval_high=None, umbral=bundle.get("threshold"))
            res["alert_level"] = alert_level(task, p, bundle.get("threshold"))
            interval = None
        res["advertencias"] = [
            "Pronóstico estadístico de un índice de precipitación: no equivale a la disponibilidad hídrica total "
            "(caudal, almacenamiento y demanda no están modelados).",
            "Las alertas son de apoyo y no sustituyen avisos oficiales de SENAMHI/ANA/INDECI.",
        ]
        if res["input"].get("oni") is None:
            res["advertencias"].append("ONI no disponible para el mes: se imputó con la mediana de entrenamiento.")
        if explain:
            loc = xai.local_shap(model, task, X, bundle["background"])
            res["explicacion"] = {"metodo": loc["metodo"], "valor_base": loc["valor_base"],
                                  "contribuciones": loc["contribuciones"][:12],
                                  "texto": xai.explanation_text(task, res["value"], loc["contribuciones"], interval,
                                                                bundle.get("threshold"))}
        out.append(res)
    return out
