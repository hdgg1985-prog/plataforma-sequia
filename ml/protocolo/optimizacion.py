"""Búsqueda de hiperparámetros.

Modelos base: Optuna con el estimador de Parzen en árbol (TPE) multivariado, semilla fija, ensayo 0 = configuración
inicial, poda por mediana tras cada pliegue y detención del estudio si el mejor valor no mejora en `paciencia_ensayos`.
Función objetivo: RMSE medio de los k pliegues de la ventana expansiva (se minimiza).

Híbridos: un solo hiperparámetro (α del ridge o exponente p) → búsqueda en cuadrícula. En cada pliegue externo se
calculan una vez las predicciones fuera de muestra internas de las bases y sus predicciones del bloque de validación;
la cuadrícula solo recombina esas matrices, de modo que todos los modelos se califican en los mismos pliegues.
"""
from __future__ import annotations

import time
import warnings

import numpy as np
import optuna
import pandas as pd
from sklearn.base import clone

from .espacios import OPTUNA, SEMILLA, iniciales, rejilla, sugerir
from .modelos import Hibrido, ajustar, construir_base, meta_ridge, oof_interno, pesos_votacion

optuna.logging.set_verbosity(optuna.logging.WARNING)


def rmse(a, b) -> float:
    return float(np.sqrt(np.mean((np.asarray(a, float) - np.asarray(b, float)) ** 2)))


def cv_base(nombre, params, X, y, fechas, fo, pliegues, seed, horizonte, embargo, trial=None):
    """Evalúa un modelo base en los pliegues. Devuelve RMSE por pliegue, OOF y RMSE de entrenamiento por pliegue."""
    oof = np.full(len(y), np.nan)
    puntajes, ent = [], []
    for k, (tr, va) in enumerate(pliegues):
        m = ajustar(construir_base(nombre, params, seed=seed, horizonte=horizonte, embargo=embargo),
                    X.iloc[tr], y[tr], fechas[tr], fo[tr])
        p = m.predict(X.iloc[va])
        oof[va] = p
        puntajes.append(rmse(y[va], p))
        ent.append(rmse(y[tr], m.predict(X.iloc[tr])))
        if trial is not None:
            trial.report(float(np.mean(puntajes)), k)
            if trial.should_prune():
                raise optuna.TrialPruned()
    return puntajes, oof, ent


class _Paciencia:
    def __init__(self, paciencia: int, mejora: float):
        self.paciencia, self.mejora = paciencia, mejora
        self.mejor, self.sin_mejora = np.inf, 0

    def __call__(self, study, trial):
        if trial.state != optuna.trial.TrialState.COMPLETE:
            return
        if trial.value < self.mejor - self.mejora:
            self.mejor, self.sin_mejora = trial.value, 0
        else:
            self.sin_mejora += 1
            if self.sin_mejora >= self.paciencia:
                study.stop()


def optimizar_base(nombre, espacio, X, y, fechas, fo, pliegues, n_ensayos, seed=SEMILLA, horizonte=1, embargo=2,
                   cfg_optuna: dict | None = None, progreso=None) -> dict:
    c = dict(OPTUNA)
    c.update(cfg_optuna or {})
    sampler = optuna.samplers.TPESampler(seed=seed, n_startup_trials=c["n_startup_trials"],
                                         multivariate=c["multivariate"])
    pruner = optuna.pruners.MedianPruner(**c["pruner"])
    study = optuna.create_study(direction="minimize", sampler=sampler, pruner=pruner,
                                study_name=f"{nombre}_seed{seed}")
    study.enqueue_trial(iniciales(espacio))   # ensayo 0 = configuración inicial documentada

    def objetivo(trial):
        params = sugerir(trial, espacio)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            punt, _, ent = cv_base(nombre, params, X, y, fechas, fo, pliegues, seed, horizonte, embargo, trial)
        trial.set_user_attr("rmse_pliegues", punt)
        trial.set_user_attr("rmse_entrenamiento", float(np.mean(ent)))
        trial.set_user_attr("de_pliegues", float(np.std(punt, ddof=1)))
        return float(np.mean(punt))

    cbs = [_Paciencia(c["paciencia_ensayos"], c["mejora_minima"])]
    if progreso:
        cbs.append(lambda s, t: progreso(t.number + 1, n_ensayos, nombre))
    t0 = time.perf_counter()
    study.optimize(objetivo, n_trials=int(n_ensayos), timeout=c.get("timeout_s_por_modelo"), callbacks=cbs,
                   show_progress_bar=False)
    df = study.trials_dataframe(attrs=("number", "value", "params", "state", "duration", "user_attrs"))
    if "duration" in df:
        df["duration"] = df["duration"].dt.total_seconds()
    completos = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    # desempate: entre los ensayos a ≤ 0,002 del mejor, el de menor desviación entre pliegues
    mejor_v = min(t.value for t in completos)
    cand = [t for t in completos if t.value <= mejor_v + 0.002]
    elegido = min(cand, key=lambda t: t.user_attrs.get("de_pliegues", np.inf))
    try:
        imp = {k: float(v) for k, v in optuna.importance.get_param_importances(study).items()}
    except Exception:  # noqa: BLE001 – requiere varios ensayos completos
        imp = {}
    return {"mejores_params": elegido.params, "mejor_valor": float(elegido.value), "ensayo_elegido": elegido.number,
            "ensayos": df, "n_ensayos": len(study.trials), "n_completos": len(completos),
            "n_podados": sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials),
            "importancia_hiperparametros": imp, "tiempo_s": time.perf_counter() - t0,
            "valor_inicial": float(study.trials[0].value) if study.trials[0].value is not None else np.nan}


def optimizar_hibridos(params_bases: dict, espacios: dict, X, y, fechas, fo, pliegues, oof_bases: dict,
                       seed=SEMILLA, horizonte=1, embargo=2, n_internos=3, positive=True, progreso=None) -> dict:
    """Cuadrícula de α (apilamiento) y p (votación) calificada en los mismos pliegues externos que las bases."""
    nombres = list(params_bases)
    cache = []
    for k, (tr, va) in enumerate(pliegues):
        if progreso:
            progreso(k + 1, len(pliegues), "híbridos")
        bases = {b: construir_base(b, params_bases[b], seed=seed, horizonte=horizonte, embargo=embargo)
                 for b in nombres}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            Z, yZ = oof_interno(bases, X.iloc[tr], y[tr], fechas[tr], fo[tr], n_internos, horizonte, embargo)
        Zva = np.column_stack([oof_bases[b][va] for b in nombres])   # mismas predicciones que la CV de bases
        cache.append((Z, yZ, Zva, y[va], va))
    out = {}
    for tipo, clave in (("stacking", "alpha"), ("voting", "p")):
        if tipo not in espacios:
            continue
        filas = []
        for v in rejilla(espacios[tipo]):
            punt = []
            for Z, yZ, Zva, yva, _ in cache:
                if tipo == "stacking":
                    pred = meta_ridge(Z, yZ, v, positive).predict(Zva)
                else:
                    pred = Zva @ pesos_votacion(Z, yZ, v)
                punt.append(rmse(yva, pred))
            filas.append({clave: float(v), "rmse_medio": float(np.mean(punt)),
                          "de": float(np.std(punt, ddof=1)), "rmse_pliegues": punt})
        tab = pd.DataFrame(filas)
        mejor = tab.loc[tab["rmse_medio"].idxmin()]
        v = float(mejor[clave])
        oof = np.full(len(y), np.nan)
        for Z, yZ, Zva, yva, va in cache:
            oof[va] = (meta_ridge(Z, yZ, v, positive).predict(Zva) if tipo == "stacking"
                       else Zva @ pesos_votacion(Z, yZ, v))
        out[tipo] = {"mejor_param": v, "nombre_param": clave, "rejilla": tab, "rmse_pliegues": list(mejor["rmse_pliegues"]),
                     "oof": oof}
    return out


def reentrenar(nombre, params, X, y, fechas, fo, seed=SEMILLA, horizonte=1, embargo=2, params_bases=None,
               n_internos=3, positive=True, final=True):
    """Reentrena con la configuración óptima (para validación: solo entrenamiento; para prueba: entr. + validación)."""
    if nombre in ("stacking", "voting"):
        from .modelos import construir_hibrido
        m = construir_hibrido(nombre, params_bases, params, seed=seed, horizonte=horizonte, embargo=embargo,
                              n_internos=n_internos, positive=positive, final=final)
    else:
        m = construir_base(nombre, params, seed=seed, horizonte=horizonte, embargo=embargo, final=final)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ajustar(m, X, y, fechas, fo)


__all__ = ["cv_base", "optimizar_base", "optimizar_hibridos", "reentrenar", "rmse", "Hibrido", "clone"]
