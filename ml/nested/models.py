"""Modelos candidatos y espacios de búsqueda de Optuna (rangos documentados).

Todo preprocesamiento (imputación, escalamiento) vive DENTRO del pipeline, de modo que se ajusta
sólo con el entrenamiento de cada pliegue. Las ponderaciones de clase se calculan con el ``y`` del
entrenamiento que recibe ``fit``. Los modelos que necesitan la cronología (stacking) reciben la
metadata del entrenamiento.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.svm import SVC, SVR

warnings.filterwarnings("ignore", message=".*does not have valid feature names.*")
warnings.filterwarnings("ignore", category=UserWarning, module="lightgbm")


class NotEvaluableError(RuntimeError):
    """El candidato no puede entrenarse sin fuga con los datos disponibles."""


# --------------------------------------------------------------------------- espacios de búsqueda
SPACES_DOC: dict[str, dict[str, dict[str, str]]] = {
    "clasificacion": {
        "logreg": {"C": "log-uniforme 1e-4 – 1e3", "class_weight": "None | balanced", "penalty": "l2 (fijo)", "max_iter": "2000 (fijo)",
                   "escalamiento": "StandardScaler en el pipeline"},
        "random_forest": {"n_estimators": "200 – 800", "max_depth": "None | 4 | 8 | 12 | 20", "min_samples_split": "2 – 20",
                          "min_samples_leaf": "1 – 10", "max_features": "sqrt | 0.5 | 0.8", "class_weight": "None | balanced_subsample",
                          "bootstrap": "True (fijo)"},
        "svc": {"C": "log-uniforme 1e-3 – 1e3", "kernel": "linear | rbf", "gamma (rbf)": "scale | auto | log-uniforme 1e-4 – 1",
                "class_weight": "None | balanced", "escalamiento": "standard | robust", "puntaje": "decision_function (sin calibración → sin Brier)"},
        "xgboost": {"n_estimators": "100 – 800", "max_depth": "2 – 8", "learning_rate": "log-uniforme 0.01 – 0.3", "min_child_weight": "1 – 10",
                    "subsample": "0.6 – 1.0", "colsample_bytree": "0.6 – 1.0", "reg_alpha": "log-uniforme 1e-8 – 10",
                    "reg_lambda": "log-uniforme 1e-3 – 100", "ponderar_clases": "no | sí (scale_pos_weight del entrenamiento)",
                    "objetivo": "binary:logistic / logloss"},
        "stacking_rf_lgbm": {"rf_n_estimators": "100 – 400", "rf_max_depth": "4 – 16", "rf_min_samples_leaf": "1 – 10",
                             "lgbm_num_leaves": "7 – 63", "lgbm_n_estimators": "100 – 500", "lgbm_learning_rate": "log-uniforme 0.01 – 0.2",
                             "lgbm_min_child_samples": "5 – 50", "lgbm_subsample": "0.6 – 1.0", "lgbm_colsample_bytree": "0.6 – 1.0",
                             "meta_C": "log-uniforme 1e-3 – 1e2",
                             "metacaracteristicas": "OOF cronológicas y purgadas (3 ventanas internas del entrenamiento recibido)"},
    },
    "regresion": {
        "ridge": {"alpha": "log-uniforme 1e-4 – 1e4", "fit_intercept": "True | False", "escalamiento": "StandardScaler en el pipeline"},
        "random_forest": {"n_estimators": "200 – 800", "max_depth": "None | 4 | 8 | 12 | 20", "min_samples_split": "2 – 20",
                          "min_samples_leaf": "1 – 10", "max_features": "sqrt | 0.5 | 0.8"},
        "svr": {"C": "log-uniforme 1e-3 – 1e3", "epsilon": "0.001 – 0.5 (sobre el objetivo estandarizado con la media y DE del entrenamiento)",
                "kernel": "linear | rbf", "gamma (rbf)": "scale | auto | log-uniforme 1e-4 – 1"},
        "xgboost": {"n_estimators": "100 – 800", "max_depth": "2 – 8", "learning_rate": "log-uniforme 0.01 – 0.3", "min_child_weight": "1 – 10",
                    "subsample": "0.6 – 1.0", "colsample_bytree": "0.6 – 1.0", "reg_alpha": "log-uniforme 1e-8 – 10",
                    "reg_lambda": "log-uniforme 1e-3 – 100", "objetivo": "reg:squarederror"},
        "hibrido_persistencia_lgbm": {"n_estimators": "100 – 600", "num_leaves": "7 – 63", "learning_rate": "log-uniforme 0.01 – 0.2",
                                      "min_child_samples": "5 – 50", "subsample": "0.6 – 1.0", "colsample_bytree": "0.6 – 1.0",
                                      "reg_lambda": "log-uniforme 1e-3 – 10",
                                      "estructura": "ŷ = persistencia(t) + residuo LightGBM; residuo = y(t+h) − valor(t)"},
    },
}
LABELS = {"logreg": "Regresión logística", "random_forest": "Random Forest", "svc": "SVC", "xgboost": "XGBoost",
          "stacking_rf_lgbm": "Stacking temporal RF + LightGBM (meta logístico)", "ridge": "Ridge", "svr": "SVR",
          "hibrido_persistencia_lgbm": "Híbrido persistencia + residuo LightGBM"}
MODELS = {t: list(v) for t, v in SPACES_DOC.items()}


def suggest(trial, name: str, task: str, overrides: dict | None = None) -> dict:
    """Sugiere desde el espacio declarativo (ml.nested.spaces); ``overrides`` sólo puede estrechar rangos."""
    from ml.nested import spaces as SP
    return SP.to_model_params(SP.suggest_from(trial, SP.spec(task, name, overrides)))


def _suggest_legacy(trial, name: str, task: str) -> dict:
    s = trial
    if name == "logreg":
        return {"C": s.suggest_float("C", 1e-4, 1e3, log=True), "class_weight": s.suggest_categorical("class_weight", ["none", "balanced"])}
    if name == "random_forest":
        p = {"n_estimators": s.suggest_int("n_estimators", 200, 800, step=50),
             "max_depth": s.suggest_categorical("max_depth", ["none", 4, 8, 12, 20]),
             "min_samples_split": s.suggest_int("min_samples_split", 2, 20), "min_samples_leaf": s.suggest_int("min_samples_leaf", 1, 10),
             "max_features": s.suggest_categorical("max_features", ["sqrt", 0.5, 0.8])}
        if task == "clasificacion":
            p["class_weight"] = s.suggest_categorical("class_weight", ["none", "balanced_subsample"])
        return p
    if name in ("svc", "svr"):
        p = {"C": s.suggest_float("C", 1e-3, 1e3, log=True), "kernel": s.suggest_categorical("kernel", ["linear", "rbf"])}
        if p["kernel"] == "rbf":
            mode = s.suggest_categorical("gamma_mode", ["scale", "auto", "valor"])
            p["gamma"] = s.suggest_float("gamma_valor", 1e-4, 1.0, log=True) if mode == "valor" else mode
        if name == "svc":
            p["class_weight"] = s.suggest_categorical("class_weight", ["none", "balanced"])
            p["scaler"] = s.suggest_categorical("scaler", ["standard", "robust"])
        else:
            p["epsilon"] = s.suggest_float("epsilon", 0.001, 0.5, log=True)
        return p
    if name == "xgboost":
        p = {"n_estimators": s.suggest_int("n_estimators", 100, 800, step=50), "max_depth": s.suggest_int("max_depth", 2, 8),
             "learning_rate": s.suggest_float("learning_rate", 0.01, 0.3, log=True), "min_child_weight": s.suggest_int("min_child_weight", 1, 10),
             "subsample": s.suggest_float("subsample", 0.6, 1.0), "colsample_bytree": s.suggest_float("colsample_bytree", 0.6, 1.0),
             "reg_alpha": s.suggest_float("reg_alpha", 1e-8, 10, log=True), "reg_lambda": s.suggest_float("reg_lambda", 1e-3, 100, log=True)}
        if task == "clasificacion":
            p["ponderar_clases"] = s.suggest_categorical("ponderar_clases", [False, True])
        return p
    if name == "stacking_rf_lgbm":
        return {"rf_n_estimators": s.suggest_int("rf_n_estimators", 100, 400, step=50), "rf_max_depth": s.suggest_int("rf_max_depth", 4, 16),
                "rf_min_samples_leaf": s.suggest_int("rf_min_samples_leaf", 1, 10), "lgbm_num_leaves": s.suggest_int("lgbm_num_leaves", 7, 63),
                "lgbm_n_estimators": s.suggest_int("lgbm_n_estimators", 100, 500, step=50),
                "lgbm_learning_rate": s.suggest_float("lgbm_learning_rate", 0.01, 0.2, log=True),
                "lgbm_min_child_samples": s.suggest_int("lgbm_min_child_samples", 5, 50),
                "lgbm_subsample": s.suggest_float("lgbm_subsample", 0.6, 1.0), "lgbm_colsample_bytree": s.suggest_float("lgbm_colsample_bytree", 0.6, 1.0),
                "meta_C": s.suggest_float("meta_C", 1e-3, 1e2, log=True)}
    if name == "ridge":
        return {"alpha": s.suggest_float("alpha", 1e-4, 1e4, log=True), "fit_intercept": s.suggest_categorical("fit_intercept", [True, False])}
    if name == "hibrido_persistencia_lgbm":
        return {"n_estimators": s.suggest_int("n_estimators", 100, 600, step=50), "num_leaves": s.suggest_int("num_leaves", 7, 63),
                "learning_rate": s.suggest_float("learning_rate", 0.01, 0.2, log=True), "min_child_samples": s.suggest_int("min_child_samples", 5, 50),
                "subsample": s.suggest_float("subsample", 0.6, 1.0), "colsample_bytree": s.suggest_float("colsample_bytree", 0.6, 1.0),
                "reg_lambda": s.suggest_float("reg_lambda", 1e-3, 10, log=True)}
    raise ValueError(f"Modelo desconocido: {name}")


def _none(v):
    return None if v == "none" else v


# --------------------------------------------------------------------------- candidatos
class Candidate:
    """Adaptador común: ``fit(X, y, meta)``, ``score(X)`` (clasificación: probabilidad o puntaje de
    decisión; mayor = más riesgo) y ``predict(X)`` (regresión, en unidades del objetivo)."""

    has_proba = False
    calibrated = False      # probabilidades de salida logística (Brier interpretable)

    def __init__(self, name: str, task: str, params: dict, seed: int, n_jobs: int = 1, persist_feature: str | None = None):
        self.name, self.task, self.params, self.seed, self.n_jobs, self.persist_feature = name, task, dict(params), seed, n_jobs, persist_feature
        self.features_: list[str] = []

    # --- construcción
    def _build(self, y: np.ndarray):
        p, n, t, sd = self.params, self.name, self.task, self.seed
        imp = ("imputer", SimpleImputer(strategy="median"))
        if t == "clasificacion":
            if n == "logreg":
                self.has_proba = self.calibrated = True
                return Pipeline([imp, ("scaler", StandardScaler()),
                                 ("model", LogisticRegression(C=p["C"], class_weight=_none(p["class_weight"]), max_iter=2000, random_state=sd))])
            if n == "random_forest":
                self.has_proba = True
                return Pipeline([imp, ("model", RandomForestClassifier(n_estimators=p["n_estimators"], max_depth=_none(p["max_depth"]),
                                                                       min_samples_split=p["min_samples_split"], min_samples_leaf=p["min_samples_leaf"],
                                                                       max_features=p["max_features"], class_weight=_none(p["class_weight"]),
                                                                       bootstrap=True, random_state=sd, n_jobs=self.n_jobs))])
            if n == "svc":
                sc = StandardScaler() if p.get("scaler", "standard") == "standard" else RobustScaler()
                return Pipeline([imp, ("scaler", sc), ("model", SVC(C=p["C"], kernel=p["kernel"], gamma=p.get("gamma", "scale"),
                                                                     class_weight=_none(p["class_weight"]), random_state=sd))])
            if n == "xgboost":
                from xgboost import XGBClassifier
                self.has_proba = True
                pos = max(1, int((y == 1).sum()))
                spw = float((y == 0).sum() / pos) if p.get("ponderar_clases") else 1.0
                return XGBClassifier(n_estimators=p["n_estimators"], max_depth=p["max_depth"], learning_rate=p["learning_rate"],
                                     min_child_weight=p["min_child_weight"], subsample=p["subsample"], colsample_bytree=p["colsample_bytree"],
                                     reg_alpha=p["reg_alpha"], reg_lambda=p["reg_lambda"], objective="binary:logistic", eval_metric="logloss",
                                     scale_pos_weight=spw, random_state=sd, n_jobs=self.n_jobs, verbosity=0)
        else:
            if n == "ridge":
                return Pipeline([imp, ("scaler", StandardScaler()), ("model", Ridge(alpha=p["alpha"], fit_intercept=p["fit_intercept"]))])
            if n == "random_forest":
                return Pipeline([imp, ("model", RandomForestRegressor(n_estimators=p["n_estimators"], max_depth=_none(p["max_depth"]),
                                                                      min_samples_split=p["min_samples_split"], min_samples_leaf=p["min_samples_leaf"],
                                                                      max_features=p["max_features"], random_state=sd, n_jobs=self.n_jobs))])
            if n == "svr":
                inner = Pipeline([imp, ("scaler", StandardScaler()),
                                  ("model", SVR(C=p["C"], kernel=p["kernel"], gamma=p.get("gamma", "scale"), epsilon=p["epsilon"]))])
                return TransformedTargetRegressor(regressor=inner, transformer=StandardScaler())   # salida en unidades del objetivo
            if n == "xgboost":
                from xgboost import XGBRegressor
                return XGBRegressor(n_estimators=p["n_estimators"], max_depth=p["max_depth"], learning_rate=p["learning_rate"],
                                    min_child_weight=p["min_child_weight"], subsample=p["subsample"], colsample_bytree=p["colsample_bytree"],
                                    reg_alpha=p["reg_alpha"], reg_lambda=p["reg_lambda"], objective="reg:squarederror",
                                    random_state=sd, n_jobs=self.n_jobs, verbosity=0)
        raise ValueError(f"Modelo {n} no disponible para {t}")

    def fit(self, X: pd.DataFrame, y, meta: pd.DataFrame | None = None) -> "Candidate":
        y = np.asarray(y)
        self.features_ = list(X.columns)
        self.model_ = self._build(y)
        self.model_.fit(X, y)
        return self

    def score(self, X: pd.DataFrame) -> np.ndarray:
        if self.has_proba:
            return self.model_.predict_proba(X)[:, 1]
        return self.model_.decision_function(X)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.model_.predict(X), dtype=float)

    def intrinsic_importance(self) -> dict | None:
        """Coeficientes (lineales, sobre variables estandarizadas) o importancia interna de árboles."""
        m = self.model_
        est = m.regressor_ if isinstance(m, TransformedTargetRegressor) else m
        last = est[-1] if isinstance(est, Pipeline) else est
        if hasattr(last, "coef_") and (not hasattr(last, "kernel") or getattr(last, "kernel", "linear") == "linear"):
            coef = np.ravel(last.coef_)
            return {"tipo": "coeficiente (variables estandarizadas)", "valores": dict(zip(self.features_, map(float, coef)))}
        if hasattr(last, "feature_importances_"):
            return {"tipo": "importancia interna del modelo (impureza/ganancia)", "valores": dict(zip(self.features_, map(float, last.feature_importances_)))}
        return None


class TemporalStackingClassifier(Candidate):
    """RF + LightGBM → regresión logística. Las metacaracterísticas son predicciones OOF de 3
    ventanas cronológicas purgadas DENTRO del entrenamiento recibido; el metamodelo nunca ve
    predicciones dentro de muestra."""

    has_proba = True
    calibrated = True

    def _bases(self):
        from lightgbm import LGBMClassifier
        p = self.params
        rf = Pipeline([("imputer", SimpleImputer(strategy="median")),
                       ("model", RandomForestClassifier(n_estimators=p["rf_n_estimators"], max_depth=p["rf_max_depth"],
                                                        min_samples_leaf=p["rf_min_samples_leaf"], class_weight="balanced_subsample",
                                                        random_state=self.seed, n_jobs=self.n_jobs))])
        lg = LGBMClassifier(num_leaves=p["lgbm_num_leaves"], n_estimators=p["lgbm_n_estimators"], learning_rate=p["lgbm_learning_rate"],
                            min_child_samples=p["lgbm_min_child_samples"], subsample=p["lgbm_subsample"], subsample_freq=1,
                            colsample_bytree=p["lgbm_colsample_bytree"], random_state=self.seed, n_jobs=self.n_jobs, verbose=-1)
        return [rf, lg]

    def fit(self, X, y, meta=None):
        from ml.nested.splits import InsufficientDataError, make_inner_splits
        if meta is None:
            raise NotEvaluableError("El stacking temporal requiere la cronología del entrenamiento")
        y = np.asarray(y)
        self.features_ = list(X.columns)
        try:
            splits = make_inner_splits(meta.reset_index(drop=True), 3, horizon_weeks=0)
        except InsufficientDataError as e:
            raise NotEvaluableError(f"No hay datos para metacaracterísticas OOF sin fuga: {e}") from e
        oof_rows, oof = [], []
        for s in splits:
            if len(np.unique(y[s.train_idx])) < 2:
                raise NotEvaluableError("Una ventana OOF del stacking tiene una sola clase")
            cols = []
            for b in self._bases():
                b.fit(X.iloc[s.train_idx], y[s.train_idx])
                cols.append(b.predict_proba(X.iloc[s.val_idx])[:, 1])
            oof_rows.append(s.val_idx)
            oof.append(np.column_stack(cols))
        idx = np.concatenate(oof_rows)
        Z = np.vstack(oof)
        if len(np.unique(y[idx])) < 2:
            raise NotEvaluableError("Las metacaracterísticas OOF contienen una sola clase")
        self.meta_ = LogisticRegression(C=self.params["meta_C"], max_iter=2000).fit(Z, y[idx])
        self.bases_ = [b.fit(X, y) for b in self._bases()]
        self.oof_rows_ = int(len(idx))
        return self

    def score(self, X):
        Z = np.column_stack([b.predict_proba(X)[:, 1] for b in self.bases_])
        return self.meta_.predict_proba(Z)[:, 1]

    def intrinsic_importance(self):
        return {"tipo": "peso del metamodelo logístico por modelo base", "valores": {"Random Forest": float(self.meta_.coef_[0][0]),
                                                                                    "LightGBM": float(self.meta_.coef_[0][1])}}


class PersistenceResidualLGBM(Candidate):
    """ŷ(t+h) = valor(t) + residuo predicho por LightGBM. El valor en t es el observado en la fecha de
    emisión (columna ``persist_feature``); nunca se usa una medición futura."""

    def fit(self, X, y, meta=None):
        from lightgbm import LGBMRegressor
        if self.persist_feature not in X:
            raise NotEvaluableError(f"Falta la columna de persistencia «{self.persist_feature}»")
        y = np.asarray(y, dtype=float)
        base = X[self.persist_feature].to_numpy(dtype=float)
        ok = np.isfinite(base)
        p = self.params
        self.features_ = list(X.columns)
        self.model_ = LGBMRegressor(n_estimators=p["n_estimators"], num_leaves=p["num_leaves"], learning_rate=p["learning_rate"],
                                    min_child_samples=p["min_child_samples"], subsample=p["subsample"], subsample_freq=1,
                                    colsample_bytree=p["colsample_bytree"], reg_lambda=p["reg_lambda"], random_state=self.seed,
                                    n_jobs=self.n_jobs, verbose=-1)
        self.model_.fit(X[ok], y[ok] - base[ok])
        return self

    def predict(self, X):
        return X[self.persist_feature].to_numpy(dtype=float) + self.model_.predict(X)

    def intrinsic_importance(self):
        return {"tipo": "importancia interna de LightGBM sobre el residuo", "valores": dict(zip(self.features_, map(float, self.model_.feature_importances_)))}


def make(name: str, task: str, params: dict, seed: int, n_jobs: int = 1, persist_feature: str | None = None) -> Candidate:
    if name not in MODELS[task]:
        raise ValueError(f"El modelo «{name}» no corresponde a la tarea «{task}»")
    cls = {"stacking_rf_lgbm": TemporalStackingClassifier, "hibrido_persistencia_lgbm": PersistenceResidualLGBM}.get(name, Candidate)
    return cls(name, task, params, seed, n_jobs, persist_feature)


_ = clone
