"""Dos modelos híbridos metodológicamente fundamentados.

Híbrido 1 – Stacking temporal (Wolpert, 1992; Breiman, 1996)
    ŷ = g(f_RF(x), f_XGB(x), f_SVM(x)), con g lineal regularizado (Ridge o regresión
    logística). Las predicciones de nivel 0 con las que se entrena g son *fuera de
    muestra* y respetan el orden temporal: los modelos base se entrenan con bloques
    anteriores y predicen el bloque siguiente (TimeSeriesSplit con brecha). Así g
    aprende cuánto confiar en cada base sin ver predicciones optimistas.
    Ventaja: aprende combinaciones (incluso pesos negativos/corrección de sesgo).
    Limitación: más costoso y menos interpretable; requiere suficiente historia.

Híbrido 2 – Votación ponderada por error inverso (Bates & Granger, 1969)
    ŷ = Σ w_i f_i(x), w_i ∝ (1/L_i)^p, con L_i el MSE (regresión) o el puntaje de
    Brier (clasificación) fuera de muestra temporal; p ≥ 0 se optimiza (p = 0 es el
    promedio simple). Es la combinación óptima de pronósticos insesgados e
    independientes cuando p = 1.
    Ventaja: robusta, pocos parámetros, pesos interpretables.
    Limitación: no corrige sesgos comunes ni explota correlación entre errores.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, clone
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import TimeSeriesSplit


def _base_output(model, X, task: str) -> np.ndarray:
    return model.predict(X) if task == "regresion" else model.predict_proba(X)[:, 1]


def _temporal_oof(bases: dict, X, y, task: str, n_splits: int, gap_rows: int):
    tss = TimeSeriesSplit(n_splits=n_splits, gap=gap_rows)
    oof = np.full((len(y), len(bases)), np.nan)
    for tr, va in tss.split(X):
        for j, (_, b) in enumerate(bases.items()):
            m = clone(b).fit(X.iloc[tr], y[tr])
            oof[va, j] = _base_output(m, X.iloc[va], task)
    mask = ~np.isnan(oof).any(axis=1)
    return oof, mask


class TemporalStacking(BaseEstimator):
    def __init__(self, bases: dict | None = None, task: str = "regresion", meta_alpha: float = 1.0,
                 n_splits: int = 4, gap_rows: int = 10, seed: int = 42):
        self.bases = bases
        self.task = task
        self.meta_alpha = meta_alpha
        self.n_splits = n_splits
        self.gap_rows = gap_rows
        self.seed = seed

    def fit(self, X, y):
        y = np.asarray(y)
        oof, mask = _temporal_oof(self.bases, X, y, self.task, self.n_splits, self.gap_rows)
        if self.task == "regresion":
            self.meta_ = Ridge(alpha=self.meta_alpha).fit(oof[mask], y[mask])
        else:
            self.meta_ = LogisticRegression(C=1.0 / self.meta_alpha, class_weight="balanced",
                                            max_iter=1000).fit(oof[mask], y[mask].astype(int))
            self.classes_ = np.array([0, 1])
        self.fitted_bases_ = {k: clone(b).fit(X, y) for k, b in self.bases.items()}
        self.feature_names_in_ = np.asarray(X.columns)
        return self

    def _level0(self, X):
        return np.column_stack([_base_output(m, X, self.task) for m in self.fitted_bases_.values()])

    def predict(self, X):
        z = self._level0(X)
        return self.meta_.predict(z) if self.task == "regresion" else (self.meta_.predict_proba(z)[:, 1] >= 0.5).astype(int)

    def predict_proba(self, X):
        p = self.meta_.predict_proba(self._level0(X))[:, 1]
        return np.column_stack([1 - p, p])

    @property
    def meta_weights(self) -> dict:
        coef = np.ravel(self.meta_.coef_)
        return {k: float(c) for k, c in zip(self.bases, coef)}


class WeightedVoting(BaseEstimator):
    def __init__(self, bases: dict | None = None, task: str = "regresion", power: float = 1.0,
                 n_splits: int = 4, gap_rows: int = 10, seed: int = 42):
        self.bases = bases
        self.task = task
        self.power = power
        self.n_splits = n_splits
        self.gap_rows = gap_rows
        self.seed = seed

    def fit(self, X, y):
        y = np.asarray(y, dtype=float)
        oof, mask = _temporal_oof(self.bases, X, y, self.task, self.n_splits, self.gap_rows)
        losses = np.mean((oof[mask] - y[mask, None]) ** 2, axis=0)  # MSE o Brier
        w = (1.0 / np.maximum(losses, 1e-9)) ** self.power
        self.weights_ = w / w.sum()
        self.oof_losses_ = losses
        self.fitted_bases_ = {k: clone(b).fit(X, y if self.task == "regresion" else y.astype(int))
                              for k, b in self.bases.items()}
        if self.task == "clasificacion":
            self.classes_ = np.array([0, 1])
        self.feature_names_in_ = np.asarray(X.columns)
        return self

    def _combine(self, X):
        z = np.column_stack([_base_output(m, X, self.task) for m in self.fitted_bases_.values()])
        return z @ self.weights_

    def predict(self, X):
        out = self._combine(X)
        return out if self.task == "regresion" else (out >= 0.5).astype(int)

    def predict_proba(self, X):
        p = np.clip(self._combine(X), 0, 1)
        return np.column_stack([1 - p, p])

    @property
    def meta_weights(self) -> dict:
        return {k: float(w) for k, w in zip(self.bases, self.weights_)}


def build_hybrid(name: str, task: str, bases: dict, params: dict, gap_rows: int, seed: int = 42):
    if name == "stacking":
        return TemporalStacking(bases=bases, task=task, meta_alpha=params.get("meta_alpha", 1.0),
                                gap_rows=gap_rows, seed=seed)
    if name == "voting":
        return WeightedVoting(bases=bases, task=task, power=params.get("power", 1.0), gap_rows=gap_rows, seed=seed)
    raise ValueError(name)


def suggest_hybrid_params(trial, name: str) -> dict:
    if name == "stacking":
        return {"meta_alpha": trial.suggest_float("meta_alpha", 1e-3, 100.0, log=True)}
    return {"power": trial.suggest_float("power", 0.0, 4.0)}
