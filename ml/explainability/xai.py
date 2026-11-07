"""Explicabilidad global y local (SHAP, LIME e importancia por permutación).

Advertencia metodológica: las contribuciones SHAP/LIME describen cómo el MODELO usa
las variables (contribución predictiva). No son evidencia causal: una variable
puede ser influyente por correlación con el proceso físico real o por
estacionalidad compartida.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import shap
from scipy import stats
from sklearn.inspection import permutation_importance

from ml.preprocessing.features import FEATURE_LABELS

TREE_MODELS = {"random_forest", "xgboost"}


def predict_fn(model, task: str, features: list[str] | None = None):
    cols = features if features is not None else list(model.feature_names_in_)

    def _df(X):
        return X if isinstance(X, pd.DataFrame) else pd.DataFrame(np.asarray(X), columns=cols)

    if task == "regresion":
        return lambda X: model.predict(_df(X))
    return lambda X: model.predict_proba(_df(X))[:, 1]


def _ensure_names(model, features):
    """Las funciones de predicción reciben siempre la lista de variables explícita."""
    return None


def global_shap(model, algorithm: str, task: str, X: pd.DataFrame, background: pd.DataFrame,
                max_rows: int = 300, seed: int = 42) -> dict:
    features = list(X.columns)
    _ensure_names(model, features)
    Xs = X.sample(min(max_rows, len(X)), random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if algorithm in TREE_MODELS:
            prep, est = model.named_steps["prep"], model.named_steps["model"]
            Xt = prep.transform(Xs)
            expl = shap.TreeExplainer(est)
            sv = expl.shap_values(Xt)
            if isinstance(sv, list):
                sv = sv[1]
            sv = np.asarray(sv)
            if sv.ndim == 3:
                sv = sv[:, :, 1]
            method = "SHAP TreeExplainer"
            if task == "clasificacion" and algorithm == "xgboost":
                method += " (escala log-odds)"
        else:
            Xs = Xs.iloc[: min(60, len(Xs))]
            bg = background.sample(min(25, len(background)), random_state=seed)
            masker = shap.maskers.Independent(bg, max_samples=25)
            expl = shap.PermutationExplainer(predict_fn(model, task, features), masker)
            sv = expl(Xs, max_evals=2 * len(features) + 1, silent=True).values
            method = "SHAP PermutationExplainer (independiente del modelo)"
    mean_abs = np.abs(sv).mean(axis=0)
    order = np.argsort(-mean_abs)
    dep = {}
    for j in order[:4]:
        f = features[j]
        dep[f] = {"x": Xs[f].astype(float).round(4).tolist(), "shap": np.round(sv[:, j], 5).tolist()}
    return {
        "metodo": method,
        "importancia": [{"variable": features[j], "etiqueta": FEATURE_LABELS.get(features[j], features[j]),
                         "media_abs_shap": float(mean_abs[j])} for j in order],
        "dependencia": dep,
        "n_filas": int(len(Xs)),
        "_sv": sv, "_X": Xs,
    }


def permutation_global(model, task: str, X: pd.DataFrame, y, seed: int = 42) -> list[dict]:
    from sklearn.metrics import average_precision_score

    # Evaluador explícito: funciona igual para pipelines de sklearn y para los híbridos propios
    if task == "regresion":
        def scoring(est, Xs, ys):
            return -float(np.sqrt(np.mean((est.predict(Xs) - ys) ** 2)))
    else:
        def scoring(est, Xs, ys):
            return float(average_precision_score(ys, est.predict_proba(Xs)[:, 1]))
    r = permutation_importance(model, X, y, scoring=scoring, n_repeats=3, random_state=seed, n_jobs=1)
    order = np.argsort(-r.importances_mean)
    return [{"variable": X.columns[j], "etiqueta": FEATURE_LABELS.get(X.columns[j], X.columns[j]),
             "importancia_media": float(r.importances_mean[j]), "desviacion": float(r.importances_std[j])} for j in order]


def shap_stability(sv: np.ndarray, features: list[str], n_boot: int = 30, top: int = 10, seed: int = 42) -> dict:
    """Estabilidad de la jerarquía global: Kendall τ entre rankings de submuestras bootstrap."""
    rng = np.random.default_rng(seed)
    base = np.abs(sv).mean(axis=0)
    taus, jacc = [], []
    top_base = set(np.argsort(-base)[:top])
    for _ in range(n_boot):
        idx = rng.integers(0, len(sv), len(sv))
        imp = np.abs(sv[idx]).mean(axis=0)
        taus.append(stats.kendalltau(base, imp).statistic)
        jacc.append(len(top_base & set(np.argsort(-imp)[:top])) / len(top_base | set(np.argsort(-imp)[:top])))
    return {"kendall_tau_media": float(np.nanmean(taus)), "kendall_tau_min": float(np.nanmin(taus)),
            "jaccard_top10_media": float(np.mean(jacc)), "n_bootstrap": n_boot}


def local_shap(model, task: str, row: pd.DataFrame, background: pd.DataFrame, seed: int = 42) -> dict:
    features = list(row.columns)
    _ensure_names(model, features)
    bg = background.sample(min(40, len(background)), random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        expl = shap.PermutationExplainer(predict_fn(model, task, features), shap.maskers.Independent(bg, max_samples=40), seed=seed)
        res = expl(row, max_evals=2 * len(features) + 1, silent=True)
    vals = res.values[0]
    order = np.argsort(-np.abs(vals))
    return {
        "metodo": "SHAP PermutationExplainer",
        "valor_base": float(np.ravel(res.base_values)[0]),
        "contribuciones": [{"variable": features[j], "etiqueta": FEATURE_LABELS.get(features[j], features[j]),
                            "valor": None if pd.isna(row.iloc[0, j]) else float(row.iloc[0, j]),
                            "contribucion": float(vals[j])} for j in order],
    }


def local_lime(model, task: str, row: pd.DataFrame, train_X: pd.DataFrame, seed: int = 42, n_features: int = 8) -> dict:
    from lime.lime_tabular import LimeTabularExplainer

    features = list(row.columns)
    _ensure_names(model, features)
    tx = train_X.fillna(train_X.median(numeric_only=True))
    expl = LimeTabularExplainer(tx.to_numpy(), feature_names=features, mode="regression" if task == "regresion" else "classification",
                                discretize_continuous=True, random_state=seed)
    f = predict_fn(model, task, features)
    fn = f if task == "regresion" else (lambda X: np.column_stack([1 - f(X), f(X)]))
    exp = expl.explain_instance(row.fillna(tx.median()).to_numpy()[0], fn, num_features=n_features, num_samples=1500)
    return {"metodo": "LIME tabular", "reglas": [{"regla": r, "peso": float(w)} for r, w in exp.as_list()],
            "r2_local": float(getattr(exp, "score", np.nan))}


def explanation_text(task: str, value: float, contributions: list[dict], interval=None, threshold=None) -> str:
    top = contributions[:3]
    if task == "regresion":
        from ml.preprocessing.spi import spi_category
        txt = f"El modelo pronostica un SPI-3 de {value:.2f} ({spi_category(value).lower()})"
        if interval:
            txt += f", con un intervalo de predicción del 80 % entre {interval[0]:.2f} y {interval[1]:.2f}"
        txt += ". "
    else:
        txt = f"La probabilidad estimada de sequía (SPI-3 ≤ −1) es {value:.0%}"
        if threshold is not None:
            txt += f" frente a un umbral operativo de {threshold:.0%}"
        txt += ". "
    parts = []
    for c in top:
        sentido = "aumenta" if c["contribucion"] > 0 else "reduce"
        efecto = ("el SPI pronosticado (condiciones más húmedas)" if task == "regresion" and c["contribucion"] > 0 else
                  "el SPI pronosticado (condiciones más secas)" if task == "regresion" else "la probabilidad de sequía")
        val = "" if c["valor"] is None else f" = {c['valor']:.2f}"
        parts.append(f"«{c['etiqueta']}»{val} {sentido} {efecto} en {abs(c['contribucion']):.3f}")
    txt += "Variables más influyentes: " + "; ".join(parts) + ". "
    txt += ("Estas contribuciones describen el comportamiento del modelo y no implican causalidad. "
            "El pronóstico es una herramienta de apoyo y no reemplaza los avisos oficiales de SENAMHI/ANA.")
    return txt
