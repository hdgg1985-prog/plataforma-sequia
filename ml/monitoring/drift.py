"""Detección de cambios en la distribución de los datos (deriva) y degradación predictiva.

* PSI (Population Stability Index) con deciles del entrenamiento: <0,1 estable;
  0,1–0,25 cambio moderado; >0,25 cambio importante (Siddiqi, 2006).
* Kolmogorov–Smirnov de dos muestras sobre la muestra de entrenamiento guardada.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def psi(ref_quantiles: list[float], values: np.ndarray, ref_values: np.ndarray | None = None) -> float:
    """PSI con bordes en los deciles de referencia. Si se entregan los valores de referencia, las
    proporciones esperadas se calculan con ellos (necesario en variables discretas, donde los
    deciles colapsan y las proporciones no son uniformes)."""
    v = values[np.isfinite(values)]
    if len(v) == 0:
        return np.nan
    edges = np.unique(np.asarray(ref_quantiles, float))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    if ref_values is not None:
        rv = np.asarray(ref_values, float)
        rv = rv[np.isfinite(rv)]
        expected = np.histogram(rv, bins=edges)[0] / max(len(rv), 1)
    else:
        expected = np.full(len(edges) - 1, 1 / (len(edges) - 1))
    actual = np.histogram(v, bins=edges)[0] / len(v)
    actual = np.clip(actual, 1e-4, None)
    expected = np.clip(expected, 1e-4, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def drift_report(bundle: dict, current: pd.DataFrame) -> dict:
    ref_stats, train_sample = bundle["reference_stats"], bundle["train_sample"]
    rows = []
    for f in bundle["features"]:
        cur = current[f].to_numpy(float)
        p = psi(ref_stats[f]["q"], cur, train_sample[f].to_numpy(float))
        ks = stats.ks_2samp(train_sample[f].dropna(), current[f].dropna()) if current[f].notna().sum() > 10 else None
        level = "estable" if p < 0.1 else ("moderado" if p < 0.25 else "importante")
        rows.append({"variable": f, "psi": p, "ks": None if ks is None else float(ks.statistic),
                     "ks_p": None if ks is None else float(ks.pvalue), "nivel": level,
                     "media_ref": ref_stats[f]["media"], "media_actual": float(np.nanmean(cur)) if np.isfinite(cur).any() else None})
    n_imp = sum(r["nivel"] == "importante" for r in rows)
    return {"variables": rows, "n_importante": n_imp, "n_moderado": sum(r["nivel"] == "moderado" for r in rows),
            "alerta": n_imp >= 3, "n_registros": int(len(current)),
            "nota": "Con datos de un periodo climático distinto (p. ej. El Niño) se espera PSI elevado en ONI sin que implique error."}


def degradation(pred_obs: pd.DataFrame, task: str, cv_reference: float | None, factor: float = 1.25) -> dict:
    """pred_obs: columnas value, observed (SPI-3 realizado). Compara con el error de CV."""
    d = pred_obs.dropna(subset=["observed"])
    if len(d) < 10:
        return {"n": int(len(d)), "estado": "insuficiente", "mensaje": "Se requieren ≥10 predicciones con valor observado"}
    if task == "regresion":
        mae = float(np.mean(np.abs(d["value"] - d["observed"])))
        alert = cv_reference is not None and mae > factor * cv_reference
        return {"n": int(len(d)), "mae_operacional": mae, "mae_cv": cv_reference, "alerta": bool(alert),
                "estado": "degradado" if alert else "estable"}
    y = (d["observed"] <= -1).astype(int)
    brier = float(np.mean((d["value"] - y) ** 2))
    return {"n": int(len(d)), "brier_operacional": brier, "estado": "informativo", "alerta": False}
