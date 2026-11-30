"""Inferencia robusta a la autocorrelación y diagnósticos de robustez.

* Bootstrap de bloques móviles por fecha (Künsch 1989): remuestrea bloques de B meses completos, de modo que conserva
  la autocorrelación temporal y la dependencia entre puntos del mismo mes [manuscrito: B = 12, 1000 réplicas].
* Diebold-Mariano (1995) con la corrección de Harvey, Leybourne y Newbold (1997) y varianza de Newey-West con
  L = máx(h − 1, ⌊T^{1/3}⌋) rezagos, sobre la pérdida mensual promediada entre puntos [manuscrito].
* Holm (1979) para comparaciones múltiples; Friedman para k modelos sobre los pliegues de la validación cruzada.
* Deriva: índice de estabilidad poblacional (PSI) y prueba de Kolmogorov-Smirnov por predictor; rango de
  aplicabilidad (valores fuera del mínimo y máximo del entrenamiento).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from ml.evaluation import stats_tests as _plataforma   # Diebold-Mariano y Holm compartidos con la plataforma


def perdida_por_fecha(df: pd.DataFrame, col_pred: str, col_obs: str = "y_spi3", col_fecha: str = "date",
                      tipo: str = "cuadratica") -> pd.Series:
    e = df[col_pred].to_numpy(float) - df[col_obs].to_numpy(float)
    perd = e ** 2 if tipo == "cuadratica" else np.abs(e)
    return pd.Series(perd, index=df[col_fecha].to_numpy()).groupby(level=0).mean().sort_index()


def diebold_mariano(perd_a: pd.Series, perd_b: pd.Series, h: int = 1) -> dict:
    """H0: igual exactitud. d = pérdida_a − pérdida_b; estadístico negativo ⇒ A tiene menor pérdida."""
    par = pd.concat([perd_a, perd_b], axis=1, join="inner").dropna()
    T = len(par)
    if T < 10:
        return {"dm": np.nan, "p": np.nan, "T": T, "L": None, "d_medio": np.nan}
    r = _plataforma.diebold_mariano(par.iloc[:, 0].to_numpy(float), par.iloc[:, 1].to_numpy(float), h=h, lags="auto")
    return {"dm": r["estadistico"], "p": r["p_valor"], "T": r["n"], "L": max(h - 1, int(np.floor(T ** (1 / 3)))),
            "d_medio": r["dif_media_perdida"]}


def holm(pvals: dict) -> dict:
    validos = {k: float(v) for k, v in pvals.items() if np.isfinite(v)}
    out = _plataforma.holm(validos) if validos else {}
    return {k: out.get(k, np.nan) for k in pvals}


def bootstrap_bloques(df: pd.DataFrame, fn, n_rep: int = 1000, bloque: int = 12, alfa: float = 0.05,
                      semilla: int = 42, col_fecha: str = "date") -> tuple[float, float]:
    """IC (1 − alfa) por bootstrap de bloques móviles de `bloque` meses completos."""
    rng = np.random.default_rng(semilla)
    meses = np.sort(df[col_fecha].unique())
    n = len(meses)
    grupos = {m: g.index.to_numpy() for m, g in df.groupby(col_fecha)}
    nb = int(np.ceil(n / bloque))
    vals = []
    for _ in range(n_rep):
        ini = rng.integers(0, max(1, n - bloque + 1), nb)
        sel = np.concatenate([meses[s:s + bloque] for s in ini])[:n]
        idx = np.concatenate([grupos[m] for m in sel])
        try:
            v = fn(df.loc[idx])
        except ValueError:
            continue
        if np.isfinite(v):
            vals.append(v)
    if len(vals) < 20:
        return (np.nan, np.nan)
    return float(np.quantile(vals, alfa / 2)), float(np.quantile(vals, 1 - alfa / 2))


def friedman(tabla_pliegues: pd.DataFrame) -> dict:
    """tabla_pliegues: filas = pliegues, columnas = modelos, valores = RMSE."""
    t = tabla_pliegues.dropna(axis=1)
    if t.shape[1] < 3 or t.shape[0] < 3:
        return {"chi2": np.nan, "p": np.nan, "rangos_medios": {}}
    r = stats.friedmanchisquare(*[t[c].to_numpy() for c in t.columns])
    return {"chi2": float(r.statistic), "p": float(r.pvalue),
            "rangos_medios": t.rank(axis=1).mean().round(2).to_dict()}


def psi(ref, nuevo, n_bins: int = 10) -> float:
    """PSI = Σ (q − p) ln(q / p) con cortes en los cuantiles de la referencia. < 0,10 estable; 0,10–0,25
    cambio moderado; > 0,25 deriva importante."""
    ref = np.asarray(ref, float); ref = ref[np.isfinite(ref)]
    nuevo = np.asarray(nuevo, float); nuevo = nuevo[np.isfinite(nuevo)]
    if len(ref) < 20 or len(nuevo) < 20 or np.unique(ref).size < 3:
        return np.nan
    cortes = np.unique(np.quantile(ref, np.linspace(0, 1, n_bins + 1)))
    cortes[0], cortes[-1] = -np.inf, np.inf
    p = np.histogram(ref, cortes)[0] / len(ref)
    q = np.histogram(nuevo, cortes)[0] / len(nuevo)
    p, q = np.clip(p, 1e-4, None), np.clip(q, 1e-4, None)
    return float(np.sum((q - p) * np.log(q / p)))


def deriva(ref: pd.DataFrame, nuevo: pd.DataFrame, columnas: list[str]) -> pd.DataFrame:
    filas = []
    for c in columnas:
        a, b = ref[c].astype(float), nuevo[c].astype(float)
        ks = stats.ks_2samp(a.dropna(), b.dropna()) if a.notna().sum() > 5 and b.notna().sum() > 5 else None
        fuera = ((b < a.min()) | (b > a.max())).mean()
        v = psi(a, b)
        filas.append({"predictor": c, "psi": v, "ks": float(ks.statistic) if ks else np.nan,
                      "ks_p": float(ks.pvalue) if ks else np.nan, "frac_fuera_de_rango": float(fuera),
                      "min_ref": float(a.min()), "max_ref": float(a.max()), "max_nuevo": float(b.max()),
                      "estado": ("deriva importante" if v > 0.25 else "cambio moderado" if v > 0.10 else "estable")
                      if np.isfinite(v) else "sin dato"})
    return pd.DataFrame(filas).sort_values("psi", ascending=False)


def fuera_de_rango(ref: pd.DataFrame, nuevo: pd.DataFrame, columnas: list[str]) -> pd.Series:
    """Marca las filas nuevas con algún predictor fuera del rango del entrenamiento (comprobación de aplicabilidad)."""
    lo, hi = ref[columnas].min(), ref[columnas].max()
    return ((nuevo[columnas] < lo) | (nuevo[columnas] > hi)).any(axis=1)
