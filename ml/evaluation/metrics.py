"""Métricas de evaluación para regresión (pronóstico de SPI-3) y clasificación (sequía)."""
from __future__ import annotations

import numpy as np
from sklearn import metrics as skm

REG_PRIMARY = "rmse"          # menor es mejor
CLS_PRIMARY = "average_precision"  # mayor es mejor (robusta al desbalance)
LOWER_IS_BETTER = {"mae", "rmse", "bias_abs", "brier", "ece", "log_loss", "mse"}


def regression_metrics(y, yhat, y_persist=None, y_clim=None) -> dict:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    err = yhat - y
    out = {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "sesgo": float(np.mean(err)),
        "r2": float(skm.r2_score(y, yhat)),
        "corr_pearson": float(np.corrcoef(y, yhat)[0, 1]) if np.std(yhat) > 0 else 0.0,
    }
    if y_persist is not None:
        rp = np.sqrt(np.mean((np.asarray(y_persist, float) - y) ** 2))
        out["skill_vs_persistencia"] = float(1 - out["rmse"] / rp) if rp > 0 else np.nan
    if y_clim is not None:
        rc = np.sqrt(np.mean((np.asarray(y_clim, float) - y) ** 2))
        out["skill_vs_climatologia"] = float(1 - out["rmse"] / rc) if rc > 0 else np.nan
    # Capacidad de detectar sequía a partir del pronóstico continuo
    yt, yp = (y <= -1).astype(int), (yhat <= -1).astype(int)
    out["pod_sequia"] = float(yp[yt == 1].mean()) if yt.sum() else np.nan
    out["far_sequia"] = float(1 - yt[yp == 1].mean()) if yp.sum() else np.nan
    return out


def expected_calibration_error(y, p, n_bins: int = 10) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)


def classification_metrics(y, proba, threshold: float = 0.5) -> dict:
    y, proba = np.asarray(y).astype(int), np.asarray(proba, float)
    yhat = (proba >= threshold).astype(int)
    tn, fp, fn, tp = skm.confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    out = {
        "accuracy": float(skm.accuracy_score(y, yhat)),
        "precision": float(skm.precision_score(y, yhat, zero_division=0)),
        "recall": float(skm.recall_score(y, yhat, zero_division=0)),
        "especificidad": float(tn / (tn + fp)) if (tn + fp) else np.nan,
        "f1": float(skm.f1_score(y, yhat, zero_division=0)),
        "balanced_accuracy": float(skm.balanced_accuracy_score(y, yhat)),
        "mcc": float(skm.matthews_corrcoef(y, yhat)),
        "brier": float(skm.brier_score_loss(y, proba)),
        "ece": expected_calibration_error(y, proba),
        "log_loss": float(skm.log_loss(y, np.clip(proba, 1e-6, 1 - 1e-6), labels=[0, 1])),
        "umbral": float(threshold),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        "prevalencia": float(y.mean()),
    }
    if len(np.unique(y)) == 2:
        out["auc_roc"] = float(skm.roc_auc_score(y, proba))
        out["average_precision"] = float(skm.average_precision_score(y, proba))
    else:
        out["auc_roc"] = np.nan
        out["average_precision"] = np.nan
    return out


def curves(y, proba) -> dict:
    y = np.asarray(y).astype(int)
    fpr, tpr, thr = skm.roc_curve(y, proba)
    prec, rec, _ = skm.precision_recall_curve(y, proba)
    frac_pos, mean_pred = [], []
    bins = np.linspace(0, 1, 11)
    idx = np.clip(np.digitize(proba, bins) - 1, 0, 9)
    for b in range(10):
        m = idx == b
        if m.sum() >= 5:
            frac_pos.append(float(y[m].mean()))
            mean_pred.append(float(np.asarray(proba)[m].mean()))
    step = max(1, len(fpr) // 300)
    return {"roc": {"fpr": fpr[::step].tolist(), "tpr": tpr[::step].tolist()},
            "pr": {"precision": prec[::max(1, len(prec) // 300)].tolist(), "recall": rec[::max(1, len(rec) // 300)].tolist()},
            "calibracion": {"pred": mean_pred, "obs": frac_pos}}


def best_threshold(y, proba) -> float:
    """Umbral que maximiza F1 sobre predicciones fuera de muestra (CV), nunca sobre la prueba."""
    prec, rec, thr = skm.precision_recall_curve(np.asarray(y).astype(int), proba)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    return float(thr[np.nanargmax(f1[:-1])]) if len(thr) else 0.5


def primary_metric(task: str) -> str:
    return REG_PRIMARY if task == "regresion" else CLS_PRIMARY


def higher_is_better(name: str) -> bool:
    return name not in LOWER_IS_BETTER
