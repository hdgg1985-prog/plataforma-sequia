"""Parámetros iniciales, espacios de búsqueda y parámetros fijos de cada modelo.

Cada hiperparámetro buscado se describe con: tipo (int | float), valor inicial, mínimo, máximo, distribución
(uniforme | log | discreta), paso (solo enteros) y origen ([M] manuscrito / código de la plataforma, [R] recomendación).
La aplicación muestra estas tablas en un editor y permite modificarlas antes de ejecutar.
"""
from __future__ import annotations

import copy

SEMILLA = 42

ESPACIOS: dict[str, dict[str, dict]] = {
    "random_forest": {
        "max_depth": {"tipo": "int", "inicial": 12, "min": 4, "max": 14, "dist": "discreta", "paso": 1, "origen": "M"},
        "min_samples_leaf": {"tipo": "int", "inicial": 3, "min": 2, "max": 25, "dist": "discreta", "paso": 1, "origen": "M"},
        "max_features": {"tipo": "float", "inicial": 0.5, "min": 0.2, "max": 1.0, "dist": "uniforme", "origen": "M"},
        "max_samples": {"tipo": "float", "inicial": 1.0, "min": 0.5, "max": 1.0, "dist": "uniforme", "origen": "R"},
    },
    "xgboost": {
        "learning_rate": {"tipo": "float", "inicial": 0.05, "min": 0.01, "max": 0.3, "dist": "log", "origen": "M"},
        "max_depth": {"tipo": "int", "inicial": 4, "min": 2, "max": 8, "dist": "discreta", "paso": 1, "origen": "M"},
        "min_child_weight": {"tipo": "int", "inicial": 3, "min": 1, "max": 10, "dist": "discreta", "paso": 1, "origen": "M"},
        "subsample": {"tipo": "float", "inicial": 0.8, "min": 0.5, "max": 1.0, "dist": "uniforme", "origen": "M"},
        "colsample_bytree": {"tipo": "float", "inicial": 0.8, "min": 0.4, "max": 1.0, "dist": "uniforme", "origen": "M"},
        "reg_lambda": {"tipo": "float", "inicial": 1.0, "min": 1e-3, "max": 10.0, "dist": "log", "origen": "M"},
    },
    "svm": {
        "C": {"tipo": "float", "inicial": 1.0, "min": 0.05, "max": 50.0, "dist": "log", "origen": "M"},
        "gamma": {"tipo": "float", "inicial": 0.03, "min": 1e-3, "max": 0.5, "dist": "log", "origen": "M"},
        "epsilon": {"tipo": "float", "inicial": 0.1, "min": 0.01, "max": 0.5, "dist": "log", "origen": "M"},
    },
    # Híbridos: un solo hiperparámetro → búsqueda en cuadrícula (espacio 1-D, barato y determinista)
    "stacking": {
        "alpha": {"tipo": "float", "inicial": 1.0, "min": 1e-3, "max": 100.0, "dist": "log", "n_rejilla": 26,
                  "origen": "M"},
    },
    "voting": {
        "p": {"tipo": "float", "inicial": 1.0, "min": 0.0, "max": 4.0, "dist": "uniforme", "n_rejilla": 41,
              "origen": "M"},
    },
}

FIJOS: dict[str, dict] = {
    "random_forest": {"n_estimators_inicial": 300, "n_estimators_max": 1000, "paso_arboles": 50,
                      "tol_convergencia_oob": 0.005, "rondas_sin_mejora": 2, "criterion": "squared_error",
                      "bootstrap": True, "n_jobs": -1},
    "xgboost": {"n_estimators_max": 2000, "early_stopping_rounds": 50, "min_delta": 1e-4, "frac_parada": 0.15,
                "objective": "reg:squarederror", "eval_metric": "rmse", "tree_method": "hist", "max_bin": 256,
                "n_jobs": 4},
    "svm": {"kernel": "rbf", "tol": 1e-3, "max_iter": 1_000_000, "cache_size": 1000, "shrinking": True},
    "stacking": {"pliegues_internos": 3, "positive": True, "fit_intercept": True},
    "voting": {"pliegues_internos": 3},
}

OPTUNA: dict = {
    "ensayos": {"random_forest": 40, "xgboost": 80, "svm": 40},
    "n_startup_trials": 10, "multivariate": True,
    "pruner": {"n_startup_trials": 5, "n_warmup_steps": 1, "interval_steps": 1},
    "paciencia_ensayos": 25, "mejora_minima": 1e-3, "timeout_s_por_modelo": 3600,
}

INTERPRETABILIDAD = {"random_forest": 0.8, "xgboost": 0.7, "svm": 0.4, "stacking": 0.3, "voting": 0.4}
ETIQUETAS = {"random_forest": "Bosque aleatorio", "xgboost": "XGBoost", "svm": "SVR-RBF",
             "stacking": "Apilamiento temporal", "voting": "Votación ponderada"}
BASES = ["random_forest", "xgboost", "svm"]
HIBRIDOS = ["stacking", "voting"]


def espacios_por_defecto() -> dict:
    return copy.deepcopy(ESPACIOS)


def iniciales(espacio: dict) -> dict:
    return {k: v["inicial"] for k, v in espacio.items()}


def sugerir(trial, espacio: dict) -> dict:
    """Traduce un espacio a llamadas de Optuna."""
    p = {}
    for k, v in espacio.items():
        if v["tipo"] == "int":
            p[k] = trial.suggest_int(k, int(v["min"]), int(v["max"]), step=int(v.get("paso", 1)),
                                     log=v["dist"] == "log")
        else:
            p[k] = trial.suggest_float(k, float(v["min"]), float(v["max"]), log=v["dist"] == "log")
    return p


def rejilla(espacio_1d: dict) -> list[float]:
    import numpy as np
    (_, v), = espacio_1d.items()
    n = int(v.get("n_rejilla", 21))
    if v["dist"] == "log":
        return list(np.geomspace(v["min"], v["max"], n))
    return list(np.linspace(v["min"], v["max"], n))


def tabla_espacios(espacios: dict | None = None) -> list[dict]:
    espacios = espacios or ESPACIOS
    filas = []
    for m, esp in espacios.items():
        for k, v in esp.items():
            filas.append({"modelo": m, "hiperparametro": k, "tipo": v["tipo"], "inicial": v["inicial"],
                          "min": v["min"], "max": v["max"], "distribucion": v["dist"],
                          "paso": v.get("paso"), "n_rejilla": v.get("n_rejilla"), "origen": v["origen"]})
    return filas


def espacios_desde_tabla(filas: list[dict]) -> dict:
    out: dict = {}
    for f in filas:
        d = {"tipo": f["tipo"], "inicial": f["inicial"], "min": f["min"], "max": f["max"], "dist": f["distribucion"],
             "origen": f.get("origen", "R")}
        if f.get("paso") not in (None, "") and f["tipo"] == "int":
            d["paso"] = int(f["paso"])
        if f.get("n_rejilla") not in (None, ""):
            try:
                d["n_rejilla"] = int(f["n_rejilla"])
            except (TypeError, ValueError):
                pass
        if d["tipo"] == "int":
            d["inicial"], d["min"], d["max"] = int(d["inicial"]), int(d["min"]), int(d["max"])
        else:
            d["inicial"], d["min"], d["max"] = float(d["inicial"]), float(d["min"]), float(d["max"])
        if not d["min"] <= d["inicial"] <= d["max"]:
            raise ValueError(f"{f['modelo']}.{f['hiperparametro']}: el valor inicial está fuera del rango")
        if d["dist"] == "log" and d["min"] <= 0:
            raise ValueError(f"{f['modelo']}.{f['hiperparametro']}: la escala log exige mínimo > 0")
        out.setdefault(f["modelo"], {})[f["hiperparametro"]] = d
    return out
