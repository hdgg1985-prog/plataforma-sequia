"""Importancia de variables con SHAP (Lundberg et al. 2020).

RF y XGBoost: TreeExplainer exacto (RF sobre las variables ya winsorizadas e imputadas; XGBoost sobre las crudas,
porque maneja los faltantes de forma nativa).
SVR: explicador por permutación con un fondo de 50 filas del entrenamiento (aproximado y más lento).
Híbridos: por la propiedad de linealidad de los valores de Shapley, si ŷ = β0 + Σ βⱼ fⱼ(x), entonces
φ(ŷ) = Σ βⱼ φ(fⱼ). Se combinan los SHAP de las bases con los pesos de la votación o los coeficientes del ridge.
Estabilidad: τ de Kendall entre el orden de importancia global y el de remuestreos bootstrap de las filas explicadas.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats

from .modelos import BosqueConvergente, Hibrido, SVRRBF, XGBParada


def _shap_base(modelo, X_fondo: pd.DataFrame, X_eval: pd.DataFrame, semilla: int):
    import shap
    cols = list(X_eval.columns)
    if isinstance(modelo, BosqueConvergente):
        return np.asarray(shap.TreeExplainer(modelo.modelo_).shap_values(modelo.prep_.transform(X_eval))), "TreeExplainer"
    if isinstance(modelo, XGBParada):
        return np.asarray(shap.TreeExplainer(modelo.modelo_).shap_values(X_eval.astype(float))), "TreeExplainer"
    fondo = X_fondo.sample(min(50, len(X_fondo)), random_state=semilla)
    med = X_fondo.median()
    fondo = fondo.fillna(med)
    ex = shap.Explainer(lambda a: modelo.predict(pd.DataFrame(a, columns=cols)), shap.maskers.Independent(fondo),
                        algorithm="permutation", seed=semilla)
    return np.asarray(ex(X_eval.fillna(med), max_evals=2 * len(cols) + 1, silent=True).values), "Permutación"


def valores_shap(modelo, X_fondo: pd.DataFrame, X_eval: pd.DataFrame, n_max: int = 400, semilla: int = 42,
                 n_max_permutacion: int = 200):
    rng = np.random.default_rng(semilla)
    usa_perm = isinstance(modelo, SVRRBF) or (isinstance(modelo, Hibrido)
                                              and any(isinstance(b, SVRRBF) for b in modelo.bases_ajustadas_.values()))
    n = min(n_max, n_max_permutacion) if usa_perm else n_max
    if len(X_eval) > n:
        X_eval = X_eval.iloc[np.sort(rng.choice(len(X_eval), n, replace=False))]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if isinstance(modelo, Hibrido):
            pesos = (np.ravel(modelo.meta_.coef_) if modelo.tipo == "stacking" else modelo.w_)
            sv, metodos = 0.0, []
            for w, b in zip(pesos, modelo.bases_ajustadas_.values()):
                v, m = _shap_base(b, X_fondo, X_eval, semilla)
                sv = sv + w * v
                metodos.append(m)
            metodo = "Combinación lineal de SHAP de las bases (" + ", ".join(sorted(set(metodos))) + ")"
        else:
            sv, metodo = _shap_base(modelo, X_fondo, X_eval, semilla)
    return pd.DataFrame(np.asarray(sv), columns=list(X_eval.columns), index=X_eval.index), metodo


def importancia_global(sv: pd.DataFrame) -> pd.Series:
    return sv.abs().mean().sort_values(ascending=False)


def estabilidad_kendall(sv: pd.DataFrame, n_rep: int = 30, semilla: int = 42) -> dict:
    rng = np.random.default_rng(semilla)
    base = sv.abs().mean()
    taus = []
    for _ in range(n_rep):
        idx = rng.integers(0, len(sv), len(sv))
        taus.append(stats.kendalltau(base, sv.iloc[idx].abs().mean()).statistic)
    return {"tau_medio": float(np.mean(taus)), "tau_min": float(np.min(taus)), "n_rep": n_rep}
