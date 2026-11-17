"""Validación estadística robusta.

* Intervalos de confianza: bootstrap de bloques móviles por mes (Künsch, 1989):
  conserva la autocorrelación temporal y la dependencia espacial entre estaciones
  del mismo mes (remuestrea meses completos).
* Diebold–Mariano con corrección de Harvey–Leybourne–Newbold (1997): compara la
  exactitud de dos pronósticos con pérdidas autocorrelacionadas (varianza HAC con
  h−1 rezagos, u opcionalmente Newey–West con L = max(h−1, ⌊T^1/3⌋)). Se aplica a la
  serie mensual de pérdidas promediadas entre estaciones.
* Friedman (Demšar, 2006): comparación de k modelos sobre los pliegues de CV;
  post hoc pareado de Wilcoxon con corrección de Holm.
* McNemar (exacta binomial si n_discordantes < 25): compara errores de dos
  clasificadores sobre las mismas observaciones.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats


def holm(pvals: dict) -> dict:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, running = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, (m - i) * p)
        running = max(running, adj)
        out[k] = running
    return out


def block_bootstrap_ci(metric_fn, df: pd.DataFrame, n_boot: int = 400, block: int = 12,
                       alpha: float = 0.05, seed: int = 42) -> tuple[float, float]:
    """df debe tener columna 'date'; metric_fn(df_resample) -> float."""
    rng = np.random.default_rng(seed)
    months = np.sort(df["date"].unique())
    n = len(months)
    groups = {m: g for m, g in df.groupby("date")}
    vals = []
    n_blocks = int(np.ceil(n / block))
    for _ in range(n_boot):
        starts = rng.integers(0, max(1, n - block + 1), n_blocks)
        sel = np.concatenate([months[s:s + block] for s in starts])[:n]
        sample = pd.concat([groups[m] for m in sel], ignore_index=True)
        try:
            v = metric_fn(sample)
            if np.isfinite(v):
                vals.append(v)
        except ValueError:
            continue
    if len(vals) < 10:
        return (np.nan, np.nan)
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def diebold_mariano(loss_a: np.ndarray, loss_b: np.ndarray, h: int = 1, lags: int | str | None = None) -> dict:
    """lags=None: varianza con h−1 rezagos y pesos uniformes (DM clásico). lags="auto": Newey–West (Bartlett) con
    L = max(h−1, ⌊T^(1/3)⌋), robusto a la autocorrelación de las pérdidas aun con h = 1 (p. ej., SPI-3 solapado).
    lags=<entero>: Newey–West con ese número de rezagos."""
    d = np.asarray(loss_a, float) - np.asarray(loss_b, float)
    d = d[np.isfinite(d)]
    T = len(d)
    if T < 10:
        return {"estadistico": np.nan, "p_valor": np.nan, "n": T}
    dbar = d.mean()
    gamma0 = np.mean((d - dbar) ** 2)
    var = gamma0
    if lags is None:
        L, w = h - 1, (lambda k: 1.0)
    else:
        L = max(h - 1, int(np.floor(T ** (1 / 3)))) if lags == "auto" else int(lags)
        w = (lambda k: 1.0 - k / (L + 1))
    for k in range(1, L + 1):
        gk = np.mean((d[k:] - dbar) * (d[:-k] - dbar))
        var += 2 * w(k) * gk
    var = max(var, 1e-12) / T
    dm = dbar / np.sqrt(var)
    hln = np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    stat = dm * hln
    p = 2 * stats.t.sf(abs(stat), df=T - 1)
    return {"estadistico": float(stat), "p_valor": float(p), "n": T, "dif_media_perdida": float(dbar)}


def mcnemar(y, pred_a, pred_b) -> dict:
    y, a, b = map(lambda v: np.asarray(v).astype(int), (y, pred_a, pred_b))
    ca, cb = a == y, b == y
    n01 = int(np.sum(ca & ~cb))  # A acierta, B falla
    n10 = int(np.sum(~ca & cb))
    n = n01 + n10
    if n == 0:
        return {"n01": n01, "n10": n10, "estadistico": 0.0, "p_valor": 1.0, "metodo": "sin discordancias"}
    if n < 25:
        p = float(stats.binomtest(min(n01, n10), n, 0.5).pvalue)
        return {"n01": n01, "n10": n10, "estadistico": float(min(n01, n10)), "p_valor": p, "metodo": "exacta binomial"}
    chi2 = (abs(n01 - n10) - 1) ** 2 / n
    return {"n01": n01, "n10": n10, "estadistico": float(chi2), "p_valor": float(stats.chi2.sf(chi2, 1)),
            "metodo": "chi² con corrección de continuidad"}


def friedman_with_posthoc(fold_scores: dict[str, list[float]], higher_better: bool) -> dict:
    names = list(fold_scores)
    mat = np.array([fold_scores[n] for n in names]).T  # pliegues × modelos
    out: dict = {"modelos": names, "n_pliegues": int(mat.shape[0])}
    if mat.shape[0] < 3 or mat.shape[1] < 3:
        out["friedman"] = {"estadistico": np.nan, "p_valor": np.nan, "nota": "pliegues insuficientes"}
        return out
    stat, p = stats.friedmanchisquare(*[mat[:, j] for j in range(mat.shape[1])])
    ranks = stats.rankdata(-mat if higher_better else mat, axis=1).mean(axis=0)
    out["friedman"] = {"estadistico": float(stat), "p_valor": float(p)}
    out["rangos_medios"] = {n: float(r) for n, r in zip(names, ranks)}
    raw = {}
    for a, b in combinations(range(len(names)), 2):
        diff = mat[:, a] - mat[:, b]
        if np.allclose(diff, 0):
            raw[f"{names[a]} vs {names[b]}"] = 1.0
            continue
        raw[f"{names[a]} vs {names[b]}"] = float(stats.wilcoxon(mat[:, a], mat[:, b], zero_method="zsplit").pvalue)
    out["wilcoxon_holm"] = {k: {"p_valor": raw[k], "p_ajustado_holm": v} for k, v in holm(raw).items()}
    out["nota"] = ("Con pocos pliegues la prueba de Wilcoxon tiene baja potencia (p mínimo ≈ 2/2^n); "
                   "se complementa con Diebold–Mariano sobre la serie mensual de pérdidas.")
    return out


def pairwise_dm(oof: pd.DataFrame, models: list[str], h: int, task: str) -> dict:
    """oof: columnas date, y y una columna por modelo con su predicción fuera de muestra."""
    res, raw = {}, {}
    for a, b in combinations(models, 2):
        if task == "regresion":
            la, lb = (oof[a] - oof["y"]) ** 2, (oof[b] - oof["y"]) ** 2
        else:
            la, lb = (oof[a] - oof["y"]) ** 2, (oof[b] - oof["y"]) ** 2  # Brier
        tmp = pd.DataFrame({"date": oof["date"], "la": la, "lb": lb}).groupby("date").mean()
        r = diebold_mariano(tmp["la"].to_numpy(), tmp["lb"].to_numpy(), h=h)
        key = f"{a} vs {b}"
        res[key] = r
        raw[key] = r["p_valor"] if np.isfinite(r["p_valor"]) else 1.0
    adj = holm(raw)
    for k in res:
        res[k]["p_ajustado_holm"] = adj[k]
    return res
