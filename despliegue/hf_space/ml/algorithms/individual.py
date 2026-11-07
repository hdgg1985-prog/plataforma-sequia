"""Tres algoritmos individuales: Random Forest, XGBoost y SVM (SVR/SVC).

Justificación: son de los métodos más empleados en pronóstico de sequía e índices
SPI con datos tabulares (p. ej. Mokhtarzad et al., 2017; Dikshit et al., 2021;
Prodhan et al., 2022), cubren tres sesgos inductivos distintos (bagging de árboles,
boosting por gradiente y márgenes con kernel RBF) y se combinan después en los
modelos híbridos.
"""
from __future__ import annotations

from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC, SVR
from xgboost import XGBClassifier, XGBRegressor

from ml.preprocessing.pipeline import preprocessor

INDIVIDUAL = ["random_forest", "xgboost", "svm"]
LABELS = {
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "svm": "Máquina de vectores de soporte (RBF)",
    "stacking": "Híbrido 1 – Stacking temporal (RF+XGB+SVM → metamodelo)",
    "voting": "Híbrido 2 – Votación ponderada por error inverso",
    "persistencia": "Referencia – Persistencia",
    "climatologia": "Referencia – Climatología",
}
INTERPRETABILITY = {"random_forest": 0.8, "xgboost": 0.7, "svm": 0.4, "stacking": 0.3, "voting": 0.4}


def default_params(name: str, task: str) -> dict:
    if name == "random_forest":
        return {"n_estimators": 300, "max_depth": 12, "min_samples_leaf": 3, "max_features": 0.5}
    if name == "xgboost":
        return {"n_estimators": 300, "max_depth": 4, "learning_rate": 0.05, "subsample": 0.8,
                "colsample_bytree": 0.8, "min_child_weight": 3, "reg_lambda": 1.0}
    if name == "svm":
        return {"C": 1.0, "gamma": "scale", "epsilon": 0.1} if task == "regresion" else {"C": 1.0, "gamma": "scale"}
    raise ValueError(name)


def suggest_params(trial, name: str, task: str) -> dict:
    """Espacios de búsqueda para Optuna."""
    if name == "random_forest":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 400, step=50),
            "max_depth": trial.suggest_int("max_depth", 4, 14),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 2, 25),
            "max_features": trial.suggest_float("max_features", 0.2, 1.0),
        }
    if name == "xgboost":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 600, step=50),
            "max_depth": trial.suggest_int("max_depth", 2, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        }
    if name == "svm":
        p = {"C": trial.suggest_float("C", 0.05, 50.0, log=True),
             "gamma": trial.suggest_float("gamma", 1e-3, 0.5, log=True)}
        if task == "regresion":
            p["epsilon"] = trial.suggest_float("epsilon", 0.01, 0.5, log=True)
        return p
    raise ValueError(name)


def build(name: str, task: str, params: dict | None = None, seed: int = 42, pos_weight: float = 1.0) -> Pipeline:
    p = dict(default_params(name, task))
    p.update(params or {})
    if name == "random_forest":
        est = (RandomForestRegressor(random_state=seed, n_jobs=-1, **p) if task == "regresion"
               else RandomForestClassifier(random_state=seed, n_jobs=-1, class_weight="balanced_subsample", **p))
        return Pipeline([("prep", preprocessor(scale=False)), ("model", est)])
    if name == "xgboost":
        common = dict(random_state=seed, n_jobs=4, tree_method="hist", verbosity=0, **p)
        est = (XGBRegressor(objective="reg:squarederror", **common) if task == "regresion"
               else XGBClassifier(objective="binary:logistic", eval_metric="logloss", scale_pos_weight=pos_weight, **common))
        return Pipeline([("prep", preprocessor(scale=False)), ("model", est)])
    if name == "svm":
        # Probabilidades calibradas por Platt (sigmoide) con CV interna de 3 pliegues
        est = SVR(kernel="rbf", **p) if task == "regresion" else CalibratedClassifierCV(
            SVC(kernel="rbf", class_weight="balanced", random_state=seed, **p), method="sigmoid", cv=3, ensemble=False)
        return Pipeline([("prep", preprocessor(scale=True)), ("model", est)])
    raise ValueError(f"Algoritmo desconocido: {name}")
