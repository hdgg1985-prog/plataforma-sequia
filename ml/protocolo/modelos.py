"""Modelos del protocolo: RF, XGBoost, SVR-RBF y los híbridos (apilamiento temporal y votación ponderada).

Todos los pasos que aprenden de los datos (winsorización, imputación, escalado) están dentro de cada estimador, de
modo que se ajustan solo con la ventana de entrenamiento que recibe ``fit``.

Criterios de parada:
    RF      no tiene parada nativa: el número de árboles se fija por convergencia del error OOB (warm start).
    XGBoost parada temprana nativa con un conjunto de parada separado del final de la ventana (con purga).
    SVR     solver SMO de libsvm: se detiene cuando las condiciones KKT se cumplen con tolerancia `tol`;
            `max_iter` es solo un tope de seguridad y, si se alcanza, se registra el aviso de no convergencia.
    Híbridos soluciones cerradas (ridge) o fórmula directa (pesos), sin iteraciones.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from ml.preprocessing.pipeline import Winsorizer  # misma winsorización 0,5–99,5 % que el resto de la plataforma

from .espacios import BASES, FIJOS, SEMILLA
from .validacion import separar_parada, subpliegues_internos


# --------------------------------------------------------------------------- preprocesamiento
def preprocesador(escalar: bool) -> Pipeline:
    pasos = [("winsor", Winsorizer()), ("imputador", SimpleImputer(strategy="median", keep_empty_features=True))]
    if escalar:
        pasos.append(("escalador", StandardScaler()))
    return Pipeline(pasos)


def ajustar(modelo, X, y, fechas=None, fechas_objetivo=None):
    """Llama a fit pasando las fechas solo a los estimadores que las usan."""
    if getattr(modelo, "usa_fechas", False):
        return modelo.fit(X, y, fechas=fechas, fechas_objetivo=fechas_objetivo)
    return modelo.fit(X, y)


# --------------------------------------------------------------------------- RF
class BosqueConvergente(BaseEstimator, RegressorMixin):
    """Bosque aleatorio con número de árboles fijo (búsqueda) o determinado por convergencia OOB (ajuste final)."""

    def __init__(self, max_depth=12, min_samples_leaf=3, max_features=0.5, max_samples=1.0,
                 n_estimators=300, convergencia=False, n_max=1000, paso=50, tol=0.005, rondas=2,
                 random_state=SEMILLA, n_jobs=-1):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.max_samples = max_samples
        self.n_estimators = n_estimators
        self.convergencia = convergencia
        self.n_max = n_max
        self.paso = paso
        self.tol = tol
        self.rondas = rondas
        self.random_state = random_state
        self.n_jobs = n_jobs

    def fit(self, X, y):
        self.columnas_ = list(X.columns) if hasattr(X, "columns") else None
        self.prep_ = preprocesador(escalar=False).fit(X)
        Z = self.prep_.transform(X)
        y = np.asarray(y, float)
        ms = None if self.max_samples is None or self.max_samples >= 1.0 else float(self.max_samples)
        rf = RandomForestRegressor(n_estimators=self.paso if self.convergencia else int(self.n_estimators),
                                   max_depth=int(self.max_depth), min_samples_leaf=int(self.min_samples_leaf),
                                   max_features=float(self.max_features), max_samples=ms, bootstrap=True,
                                   oob_score=self.convergencia, warm_start=self.convergencia,
                                   random_state=self.random_state, n_jobs=self.n_jobs)
        self.curva_oob_ = []
        if not self.convergencia:
            self.modelo_ = rf.fit(Z, y)
            self.n_arboles_ = int(self.n_estimators)
            return self
        estables, anterior = 0, None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            while True:
                rf.fit(Z, y)
                rmse = float(np.sqrt(np.mean((rf.oob_prediction_ - y) ** 2)))
                self.curva_oob_.append((rf.n_estimators, rmse))
                if anterior is not None and abs(anterior - rmse) / anterior < self.tol:
                    estables += 1
                else:
                    estables = 0
                anterior = rmse
                if (estables >= self.rondas and rf.n_estimators >= 100) or rf.n_estimators >= self.n_max:
                    break
                rf.n_estimators += self.paso
        self.modelo_ = rf
        self.n_arboles_ = int(rf.n_estimators)
        return self

    def predict(self, X):
        return self.modelo_.predict(self.prep_.transform(X))


# --------------------------------------------------------------------------- XGBoost
class XGBParada(BaseEstimator, RegressorMixin):
    """XGBoost con parada temprana sobre el último `frac_parada` de las fechas de la ventana (purgado) y
    reajuste con toda la ventana usando el número de árboles óptimo."""

    usa_fechas = True

    def __init__(self, learning_rate=0.05, max_depth=4, min_child_weight=3, subsample=0.8, colsample_bytree=0.8,
                 reg_lambda=1.0, n_estimators_max=2000, early_stopping_rounds=50, min_delta=1e-4, frac_parada=0.15,
                 embargo=2, reajustar=True, n_estimators=None, random_state=SEMILLA, n_jobs=4, max_bin=256):
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_lambda = reg_lambda
        self.n_estimators_max = n_estimators_max
        self.early_stopping_rounds = early_stopping_rounds
        self.min_delta = min_delta
        self.frac_parada = frac_parada
        self.embargo = embargo
        self.reajustar = reajustar
        self.n_estimators = n_estimators       # si se fija, no hay parada temprana
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.max_bin = max_bin

    def _reg(self, n, callbacks=None):
        return xgb.XGBRegressor(
            n_estimators=int(n), learning_rate=float(self.learning_rate), max_depth=int(self.max_depth),
            min_child_weight=float(self.min_child_weight), subsample=float(self.subsample),
            colsample_bytree=float(self.colsample_bytree), reg_lambda=float(self.reg_lambda),
            objective="reg:squarederror", eval_metric="rmse", tree_method="hist", max_bin=int(self.max_bin),
            random_state=self.random_state, n_jobs=self.n_jobs, verbosity=0, callbacks=callbacks)

    def fit(self, X, y, fechas=None, fechas_objetivo=None):
        X = pd.DataFrame(X).astype(float)
        y = np.asarray(y, float)
        self.columnas_ = list(X.columns)
        if self.n_estimators is not None:
            self.modelo_ = self._reg(self.n_estimators).fit(X, y)
            self.n_arboles_, self.curva_parada_ = int(self.n_estimators), None
            return self
        if fechas is None:
            corte = int(len(X) * (1 - self.frac_parada))
            aj, pa = np.arange(corte), np.arange(corte, len(X))
        else:
            if fechas_objetivo is None:
                raise ValueError("XGBParada necesita fechas_objetivo para purgar el conjunto de parada")
            aj, pa = separar_parada(fechas, fechas_objetivo, self.frac_parada, self.embargo)
        cb = [xgb.callback.EarlyStopping(rounds=int(self.early_stopping_rounds), min_delta=float(self.min_delta),
                                         save_best=True, maximize=False)]
        m = self._reg(self.n_estimators_max, callbacks=cb).fit(X.iloc[aj], y[aj], eval_set=[(X.iloc[pa], y[pa])],
                                                               verbose=False)
        mejor = int(m.best_iteration) + 1
        self.curva_parada_ = m.evals_result()["validation_0"]["rmse"]
        self.n_arboles_ = mejor
        self.modelo_ = self._reg(mejor).fit(X, y) if self.reajustar else m
        return self

    def predict(self, X):
        return self.modelo_.predict(pd.DataFrame(X).astype(float))


# --------------------------------------------------------------------------- SVR
class SVRRBF(BaseEstimator, RegressorMixin):
    def __init__(self, C=1.0, gamma=0.03, epsilon=0.1, tol=1e-3, max_iter=1_000_000, cache_size=1000):
        self.C = C
        self.gamma = gamma
        self.epsilon = epsilon
        self.tol = tol
        self.max_iter = max_iter
        self.cache_size = cache_size

    def fit(self, X, y):
        self.prep_ = preprocesador(escalar=True).fit(X)
        self.modelo_ = SVR(kernel="rbf", C=float(self.C), gamma=float(self.gamma), epsilon=float(self.epsilon),
                           tol=float(self.tol), max_iter=int(self.max_iter), cache_size=self.cache_size)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", ConvergenceWarning)
            self.modelo_.fit(self.prep_.transform(X), np.asarray(y, float))
        self.convergio_ = not any(issubclass(x.category, ConvergenceWarning) for x in w)
        self.n_vectores_soporte_ = int(self.modelo_.support_.shape[0])
        return self

    def predict(self, X):
        return self.modelo_.predict(self.prep_.transform(X))


# --------------------------------------------------------------------------- fábrica
def construir_base(nombre: str, params: dict | None = None, fijos: dict | None = None, seed: int = SEMILLA,
                   horizonte: int = 1, embargo: int = 2, final: bool = False):
    params = dict(params or {})
    f = dict(FIJOS[nombre])
    f.update(fijos or {})
    if nombre == "random_forest":
        return BosqueConvergente(**params, n_estimators=f["n_estimators_inicial"], convergencia=final,
                                 n_max=f["n_estimators_max"], paso=f["paso_arboles"], tol=f["tol_convergencia_oob"],
                                 rondas=f["rondas_sin_mejora"], random_state=seed, n_jobs=f["n_jobs"])
    if nombre == "xgboost":
        return XGBParada(**params, n_estimators_max=f["n_estimators_max"],
                         early_stopping_rounds=f["early_stopping_rounds"], min_delta=f["min_delta"],
                         frac_parada=f["frac_parada"], embargo=embargo, random_state=seed, n_jobs=f["n_jobs"],
                         max_bin=f["max_bin"])
    if nombre == "svm":
        return SVRRBF(**params, tol=f["tol"], max_iter=f["max_iter"], cache_size=f["cache_size"])
    raise ValueError(f"Modelo base desconocido: {nombre}")


# --------------------------------------------------------------------------- híbridos
def oof_interno(bases: dict, X, y, fechas, fechas_objetivo, n_internos: int, horizonte: int, embargo: int):
    """Predicciones fuera de muestra temporales de cada base dentro de una ventana de entrenamiento."""
    pl = subpliegues_internos(fechas, fechas_objetivo, n_internos, horizonte, embargo)
    Z = np.full((len(y), len(bases)), np.nan)
    for tr, va in pl:
        for j, b in enumerate(bases.values()):
            m = ajustar(clone(b), X.iloc[tr], y[tr], fechas[tr], fechas_objetivo[tr])
            Z[va, j] = m.predict(X.iloc[va])
    ok = ~np.isnan(Z).any(axis=1)
    return Z[ok], y[ok]


def pesos_votacion(Z, y, p: float) -> np.ndarray:
    L = np.mean((Z - y[:, None]) ** 2, axis=0)
    w = (1.0 / np.maximum(L, 1e-12)) ** float(p)
    return w / w.sum()


def meta_ridge(Z, y, alpha: float, positive: bool = True) -> Ridge:
    return Ridge(alpha=float(alpha), positive=positive, fit_intercept=True).fit(Z, y)


class Hibrido(BaseEstimator, RegressorMixin):
    """tipo='stacking' (metamodelo ridge) o 'voting' (pesos (1/L)^p) sobre las bases RF, XGBoost y SVR."""

    usa_fechas = True

    def __init__(self, tipo="voting", bases=None, param=1.0, n_internos=3, horizonte=1, embargo=2, positive=True):
        self.tipo = tipo
        self.bases = bases
        self.param = param
        self.n_internos = n_internos
        self.horizonte = horizonte
        self.embargo = embargo
        self.positive = positive

    def combinar_desde(self, Z, yZ, bases_ajustadas: dict):
        """Ajusta el combinador con predicciones OOF ya calculadas (evita repetir el costo en la rejilla)."""
        self.bases_ajustadas_ = bases_ajustadas
        if self.tipo == "stacking":
            self.meta_ = meta_ridge(Z, yZ, self.param, self.positive)
            self.pesos_ = dict(zip(bases_ajustadas, np.ravel(self.meta_.coef_).tolist()))
            self.intercepto_ = float(self.meta_.intercept_)
        else:
            w = pesos_votacion(Z, yZ, self.param)
            self.w_ = w
            self.pesos_ = dict(zip(bases_ajustadas, w.tolist()))
        return self

    def fit(self, X, y, fechas=None, fechas_objetivo=None):
        y = np.asarray(y, float)
        fechas = pd.to_datetime(pd.Series(fechas)).to_numpy()
        fechas_objetivo = pd.to_datetime(pd.Series(fechas_objetivo)).to_numpy()
        Z, yZ = oof_interno(self.bases, X, y, fechas, fechas_objetivo, self.n_internos, self.horizonte,
                            self.embargo)
        ajustadas = {k: ajustar(clone(b), X, y, fechas, fechas_objetivo) for k, b in self.bases.items()}
        return self.combinar_desde(Z, yZ, ajustadas)

    def nivel0(self, X) -> np.ndarray:
        return np.column_stack([m.predict(X) for m in self.bases_ajustadas_.values()])

    def predict(self, X):
        Z = self.nivel0(X)
        return self.meta_.predict(Z) if self.tipo == "stacking" else Z @ self.w_


def construir_hibrido(tipo: str, params_bases: dict, param: float, seed: int = SEMILLA, horizonte: int = 1,
                      embargo: int = 2, n_internos: int = 3, positive: bool = True, final: bool = False) -> Hibrido:
    bases = {b: construir_base(b, params_bases[b], seed=seed, horizonte=horizonte, embargo=embargo,
                               final=final) for b in BASES if b in params_bases}
    return Hibrido(tipo=tipo, bases=bases, param=param, n_internos=n_internos, horizonte=horizonte,
                   embargo=embargo, positive=positive)
