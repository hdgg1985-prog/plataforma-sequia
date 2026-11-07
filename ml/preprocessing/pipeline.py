"""Transformadores scikit-learn. Se ajustan sólo con datos de entrenamiento de cada
partición, al estar dentro del Pipeline del modelo (prevención de data leakage)."""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class Winsorizer(BaseEstimator, TransformerMixin):
    """Recorta valores atípicos a cuantiles del entrenamiento.

    Justificación: los extremos hidrometeorológicos son reales (no errores) y no se
    eliminan; sólo se acotan para que no dominen modelos sensibles a escala (SVM).
    Los errores físicos ya se anularon en la validación de esquema."""

    def __init__(self, lower: float = 0.005, upper: float = 0.995):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        X = np.asarray(X, dtype=float)
        self.lo_ = np.nanquantile(X, self.lower, axis=0)
        self.hi_ = np.nanquantile(X, self.upper, axis=0)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return np.clip(X, self.lo_, self.hi_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features) if input_features is not None else None


def preprocessor(scale: bool = True) -> Pipeline:
    steps = [("winsor", Winsorizer()), ("imputer", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scaler", StandardScaler()))
    return Pipeline(steps)
