"""Métricas de regresión, de habilidad y de eventos de sequía; referencias ingenuas; intervalos conformales.

Convenciones: y = SPI-3 observado (juez: PISCOp), ŷ = pronóstico, sequía = SPI-3 ≤ umbral (−1).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

UMBRAL_SEQUIA = -1.0
Z80 = 1.2816  # cuantil 0,9 de la normal estándar: |e| ≤ q0,8 ↔ σ = q0,8 / 1,2816 [manuscrito, ec. 2]


def _limpio(*arrs):
    a = [np.asarray(x, float) for x in arrs]
    ok = np.all([np.isfinite(x) for x in a], axis=0)
    return [x[ok] for x in a]


def regresion(y, yhat) -> dict:
    y, yhat = _limpio(y, yhat)
    e = yhat - y
    mse = float(np.mean(e ** 2))
    sst = float(np.sum((y - y.mean()) ** 2))
    r = float(stats.pearsonr(y, yhat).statistic) if np.std(yhat) > 0 and len(y) > 2 else np.nan
    return {"n": int(len(y)), "r2": 1 - float(np.sum(e ** 2)) / sst if sst > 0 else np.nan, "mse": mse,
            "rmse": float(np.sqrt(mse)), "mae": float(np.mean(np.abs(e))), "r_pearson": r,
            "sesgo": float(np.mean(e))}


def habilidad(y, yhat, yref) -> float:
    """SS = 1 − ECM / ECM_ref (ec. 1 del manuscrito). SS > 0: mejor que la referencia."""
    y, yhat, yref = _limpio(y, yhat, yref)
    ref = np.mean((yref - y) ** 2)
    return float(1 - np.mean((yhat - y) ** 2) / ref) if ref > 0 else np.nan


def sigma_residuos(residuos) -> float:
    """σ = q0,8(|e|) / 1,2816, robusta a colas pesadas [manuscrito, ec. 2]."""
    r = np.abs(np.asarray(residuos, float))
    r = r[np.isfinite(r)]
    return float(np.quantile(r, 0.8) / Z80)


def prob_sequia(yhat, sigma: float, umbral: float = UMBRAL_SEQUIA) -> np.ndarray:
    """P(SPI-3 ≤ umbral) = Φ[(umbral − ŷ) / σ], suponiendo error gaussiano."""
    return stats.norm.cdf((umbral - np.asarray(yhat, float)) / sigma)


def brier(p, o) -> float:
    p, o = _limpio(p, o)
    return float(np.mean((p - o) ** 2))


def bss(p, o, p_ref) -> float:
    """Brier Skill Score frente a la frecuencia climatológica de sequía."""
    p, o, p_ref = _limpio(p, o, p_ref)
    bref = np.mean((p_ref - o) ** 2)
    return float(1 - np.mean((p - o) ** 2) / bref) if bref > 0 else np.nan


def auc(p, o) -> float:
    p, o = _limpio(p, o)
    return float(roc_auc_score(o, p)) if 0 < o.sum() < len(o) else np.nan


def contingencia(evento_pron, evento_obs) -> dict:
    """POD = a/(a+c); FAR (razón de falsas alarmas) = b/(a+b); POFD (tasa de falsas alarmas) = b/(b+d);
    CSI = a/(a+b+c); sesgo de frecuencia = (a+b)/(a+c)."""
    f = np.asarray(evento_pron, bool)
    o = np.asarray(evento_obs, bool)
    a = int((f & o).sum()); b = int((f & ~o).sum()); c = int((~f & o).sum()); d = int((~f & ~o).sum())
    div = lambda x, y: float(x / y) if y > 0 else np.nan  # noqa: E731
    return {"aciertos": a, "falsas_alarmas": b, "omisiones": c, "negativos_correctos": d,
            "pod": div(a, a + c), "far": div(b, a + b), "pofd": div(b, b + d), "csi": div(a, a + b + c),
            "sesgo_frecuencia": div(a + b, a + c)}


def frecuencia_climatologica(entrenamiento: pd.DataFrame, evaluar: pd.DataFrame, col_grupo: str | None,
                             col_obj: str = "y_spi3", col_fecha_obj: str = "target_date",
                             umbral: float = UMBRAL_SEQUIA) -> np.ndarray:
    """Probabilidad de referencia del BSS: frecuencia de sequía por punto y mes objetivo en el entrenamiento."""
    tr = entrenamiento.assign(_m=pd.to_datetime(entrenamiento[col_fecha_obj]).dt.month,
                              _s=(entrenamiento[col_obj] <= umbral).astype(float))
    claves = ["_m"] + ([col_grupo] if col_grupo else [])
    base = tr.groupby(claves)["_s"].mean()
    ev = evaluar.assign(_m=pd.to_datetime(evaluar[col_fecha_obj]).dt.month)
    glob = float(tr["_s"].mean())
    idx = list(zip(ev["_m"], ev[col_grupo])) if col_grupo else list(ev["_m"])
    return np.array([base.get(k, glob) for k in idx], float)


def cuantil_conformal(residuos_abs, nivel: float) -> float:
    """Cuantil conformal partido con corrección de muestra finita: ⌈(n+1)·nivel⌉ / n."""
    r = np.sort(np.abs(np.asarray(residuos_abs, float)[np.isfinite(residuos_abs)]))
    n = len(r)
    k = int(np.ceil((n + 1) * nivel))
    return float(r[min(k, n) - 1])


def cobertura(y, yhat, q) -> float:
    y, yhat = _limpio(y, yhat)
    return float(np.mean(np.abs(y - yhat) <= q))


def evaluar_completo(df: pd.DataFrame, col_pred: str, sigma: float, p_ref: np.ndarray,
                     referencias: dict[str, str], umbral: float = UMBRAL_SEQUIA,
                     q_conformal: dict | None = None) -> dict:
    """Todas las métricas de un pronóstico sobre un subconjunto."""
    y, yhat = df["y_spi3"].to_numpy(float), df[col_pred].to_numpy(float)
    out = regresion(y, yhat)
    out["ss_climatologia"] = habilidad(y, yhat, np.zeros_like(y))
    for nombre, col in referencias.items():
        if col in df:
            out[f"ss_{nombre}"] = habilidad(y, yhat, df[col].to_numpy(float))
    o = (y <= umbral).astype(float)
    p = prob_sequia(yhat, sigma, umbral)
    out.update({"brier": brier(p, o), "bss": bss(p, o, p_ref), "auc": auc(p, o),
                "prevalencia_sequia": float(o.mean())})
    out.update({f"det_{k}": v for k, v in contingencia(yhat <= umbral, o == 1).items()})
    if q_conformal:
        for nivel, q in q_conformal.items():
            out[f"cobertura_{nivel}"] = cobertura(y, yhat, q)
    return out
