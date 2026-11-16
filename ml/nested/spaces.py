"""Espacios de búsqueda declarativos (Fase 7): rangos aprobados, acotación validada, versión y compatibilidad de samplers.

Cada parámetro: {"name", "type": float|int|cat, "low", "high", "log", "step", "choices", "cond": (param, valor)}.
Los rangos aprobados son los de la Fase 2; el usuario sólo puede ESTRECHARLOS (nunca ampliarlos).
"""
from __future__ import annotations

import hashlib
import json

SPACE_SCHEMA = "1.0"


def F(name, low, high, log=False, cond=None, desc=""):
    return {"name": name, "type": "float", "low": low, "high": high, "log": log, "cond": cond, "desc": desc}


def I(name, low, high, step=1, cond=None, desc=""):
    return {"name": name, "type": "int", "low": low, "high": high, "step": step, "cond": cond, "desc": desc}


def C(name, choices, cond=None, desc=""):
    return {"name": name, "type": "cat", "choices": list(choices), "cond": cond, "desc": desc}


_RF = [I("n_estimators", 200, 800, 50, desc="árboles"), C("max_depth", ["none", 4, 8, 12, 20], desc="profundidad máxima"),
       I("min_samples_split", 2, 20, desc="mínimo para dividir"), I("min_samples_leaf", 1, 10, desc="mínimo por hoja"),
       C("max_features", ["sqrt", 0.5, 0.8], desc="fracción de variables por división")]
_XGB = [I("n_estimators", 100, 800, 50, desc="árboles"), I("max_depth", 2, 8, desc="profundidad"), F("learning_rate", 0.01, 0.3, True, desc="tasa de aprendizaje"),
        I("min_child_weight", 1, 10, desc="peso mínimo por hoja"), F("subsample", 0.6, 1.0, desc="submuestreo de filas"),
        F("colsample_bytree", 0.6, 1.0, desc="submuestreo de columnas"), F("reg_alpha", 1e-8, 10, True, desc="regularización L1"),
        F("reg_lambda", 1e-3, 100, True, desc="regularización L2")]
_SVM = [F("C", 1e-3, 1e3, True, desc="inverso de la regularización"), C("kernel", ["linear", "rbf"], desc="núcleo"),
        C("gamma_mode", ["scale", "auto", "valor"], cond=("kernel", "rbf"), desc="modo de gamma (sólo rbf)"),
        F("gamma_valor", 1e-4, 1.0, True, cond=("gamma_mode", "valor"), desc="gamma numérico (sólo si modo = valor)")]

SPACES: dict[str, dict[str, list[dict]]] = {
    "clasificacion": {
        "logreg": [F("C", 1e-4, 1e3, True, desc="inverso de la regularización L2"), C("class_weight", ["none", "balanced"], desc="ponderación de clases")],
        "random_forest": _RF + [C("class_weight", ["none", "balanced_subsample"], desc="ponderación de clases")],
        "svc": _SVM + [C("class_weight", ["none", "balanced"], desc="ponderación de clases"), C("scaler", ["standard", "robust"], desc="escalador")],
        "xgboost": _XGB + [C("ponderar_clases", [False, True], desc="scale_pos_weight del entrenamiento")],
        "stacking_rf_lgbm": [I("rf_n_estimators", 100, 400, 50), I("rf_max_depth", 4, 16), I("rf_min_samples_leaf", 1, 10), I("lgbm_num_leaves", 7, 63),
                             I("lgbm_n_estimators", 100, 500, 50), F("lgbm_learning_rate", 0.01, 0.2, True), I("lgbm_min_child_samples", 5, 50),
                             F("lgbm_subsample", 0.6, 1.0), F("lgbm_colsample_bytree", 0.6, 1.0), F("meta_C", 1e-3, 1e2, True, desc="C del metamodelo logístico")],
    },
    "regresion": {
        "ridge": [F("alpha", 1e-4, 1e4, True, desc="regularización L2"), C("fit_intercept", [True, False], desc="intercepto")],
        "random_forest": list(_RF),
        "svr": _SVM + [F("epsilon", 0.001, 0.5, True, desc="tubo ε sobre el objetivo estandarizado")],
        "xgboost": list(_XGB),
        "hibrido_persistencia_lgbm": [I("n_estimators", 100, 600, 50), I("num_leaves", 7, 63), F("learning_rate", 0.01, 0.2, True), I("min_child_samples", 5, 50),
                                      F("subsample", 0.6, 1.0), F("colsample_bytree", 0.6, 1.0), F("reg_lambda", 1e-3, 10, True)],
    },
}


def spec(task: str, model: str, overrides: dict | None = None) -> list[dict]:
    """Espacio efectivo tras aplicar acotaciones validadas."""
    base = [dict(p) for p in SPACES[task][model]]
    ov = overrides or {}
    unknown = set(ov) - {p["name"] for p in base}
    if unknown:
        raise ValueError(f"Parámetros no presentes en el espacio de {model}: {sorted(unknown)}")
    for p in base:
        o = ov.get(p["name"])
        if not o:
            continue
        if p["type"] in ("float", "int"):
            lo, hi = o.get("low", p["low"]), o.get("high", p["high"])
            if lo < p["low"] or hi > p["high"] or lo >= hi:
                raise ValueError(f"«{p['name']}»: [{lo}, {hi}] debe estar dentro de [{p['low']}, {p['high']}] y low < high")
            if p["type"] == "int" and (lo != int(lo) or hi != int(hi)):
                raise ValueError(f"«{p['name']}» es entero")
            p["low"], p["high"] = lo, hi
        else:
            ch = o.get("choices", p["choices"])
            if not ch or any(c not in p["choices"] for c in ch):
                raise ValueError(f"«{p['name']}»: opciones {ch} deben ser un subconjunto no vacío de {p['choices']}")
            p["choices"] = list(ch)
    return base


def space_version(task: str, model: str, overrides: dict | None = None) -> str:
    blob = json.dumps({"schema": SPACE_SCHEMA, "spec": spec(task, model, overrides)}, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def suggest_from(trial, sp: list[dict]) -> dict:
    """Sugiere respetando condiciones (parámetros condicionales sólo cuando su condición se cumple)."""
    raw = {}
    for p in sp:
        if p.get("cond") and raw.get(p["cond"][0]) != p["cond"][1]:
            continue
        if p["type"] == "float":
            raw[p["name"]] = trial.suggest_float(p["name"], p["low"], p["high"], log=p.get("log", False))
        elif p["type"] == "int":
            raw[p["name"]] = trial.suggest_int(p["name"], int(p["low"]), int(p["high"]), step=int(p.get("step") or 1))
        else:
            raw[p["name"]] = trial.suggest_categorical(p["name"], p["choices"])
    return raw


def to_model_params(raw: dict) -> dict:
    """gamma_mode/gamma_valor → gamma (forma que esperan los modelos)."""
    out = {k: v for k, v in raw.items() if k not in ("gamma_mode", "gamma_valor")}
    if raw.get("kernel") == "rbf":
        out["gamma"] = raw["gamma_valor"] if raw.get("gamma_mode") == "valor" else raw.get("gamma_mode", "scale")
    return out


def grid_space(sp: list[dict]) -> tuple[dict | None, str]:
    """GridSampler sólo para espacios discretos, pequeños y sin condiciones."""
    if any(p.get("cond") for p in sp):
        return None, "GridSampler no admite parámetros condicionales"
    grid = {}
    for p in sp:
        if p["type"] == "float":
            return None, f"«{p['name']}» es continuo: GridSampler no aplica (use TPE o Random)"
        if p["type"] == "int":
            vals = list(range(int(p["low"]), int(p["high"]) + 1, int(p.get("step") or 1)))
        else:
            vals = list(p["choices"])
        grid[p["name"]] = vals
    n = 1
    for v in grid.values():
        n *= len(v)
    if n > 200:
        return None, f"la grilla tendría {n} combinaciones (> 200): demasiado grande"
    return grid, f"{n} combinaciones"


def describe(task: str, model: str, overrides: dict | None = None) -> list[dict]:
    rows = []
    for p in spec(task, model, overrides):
        rng = (f"{p['low']} – {p['high']}" + (" (log)" if p.get("log") else "") + (f", paso {p['step']}" if p.get("step", 1) not in (1, None) else "")
               if p["type"] != "cat" else " | ".join(map(str, p["choices"])))
        rows.append({"parametro": p["name"], "tipo": p["type"], "rango": rng, "condicion": f"{p['cond'][0]} = {p['cond'][1]}" if p.get("cond") else "—",
                     "descripcion": p.get("desc", "")})
    return rows
