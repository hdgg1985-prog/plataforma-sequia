"""Inferencia individual (Fase 6): contrato de entrada, aplicabilidad, predicción, incertidumbre, severidad y explicación.

* Sólo se usa el pipeline YA AJUSTADO del artefacto (``model.predict``/``predict_proba``); nunca ``fit``.
* La severidad sólo se asigna con una regla versionada y documentada (tabla ``severity_rules``).
* La incertidumbre sólo se muestra si el artefacto trae un método validado (intervalo conformal con residuos OOF).
* La explicación local (SHAP PermutationExplainer, semilla fija) describe contribuciones al score, no causas.
"""
from __future__ import annotations

import hashlib
import json
from datetime import date

import numpy as np
import pandas as pd

from ml.data.schema import DICTIONARY
from ml.preprocessing.features import FEATURE_LABELS

FORBIDDEN = {"y_spi3", "y_drought", "target_date", "spi3_futuro", "caudal_futuro", "y"}
POSITIVE_CLASS = "1 = sequía (SPI-3 ≤ −1 en t+h)"
SEVERITY_NONE = "Severidad no configurada"


class ContractError(ValueError):
    """La entrada no cumple el contrato del modelo (se detiene la inferencia)."""


def contract(bundle: dict) -> dict:
    fb = bundle["feature_builder"]
    stations = sorted({k[1] for k in getattr(fb.spi_, "params_", {}) or {}})
    return {"tarea": bundle["task"], "horizonte": int(bundle["horizon"]), "variables": list(bundle["features"]), "estaciones": stations,
            "objetivo": "spi3" if bundle["task"] == "regresion" else "riesgo_sequia", "frecuencia": "mensual",
            "inicio_prueba": bundle.get("test_start"), "umbral": bundle.get("threshold")}


def build_case(bundle: dict, obs: pd.DataFrame, station: str, ref_date, overrides: dict | None = None) -> tuple[pd.Series, list[str]]:
    """Construye la fila de predictores en la fecha de emisión con el FeatureBuilder guardado (sin reajustar)."""
    c = contract(bundle)
    notes = []
    overrides = dict(overrides or {})
    bad = sorted(set(overrides) & FORBIDDEN)
    if bad:
        raise ContractError(f"Campos no admitidos (variable objetivo o información futura): {bad}")
    unknown = sorted(set(overrides) - set(c["variables"]))
    if unknown:
        raise ContractError(f"Variables que el modelo no espera: {unknown}")
    if station not in c["estaciones"]:
        raise ContractError(f"No evaluable: la estación «{station}» no se usó en el entrenamiento ({', '.join(c['estaciones'])})")
    rd = pd.Timestamp(ref_date).to_period("M").to_timestamp()
    last = pd.to_datetime(obs.loc[obs["station_code"] == station, "date"]).max()
    if pd.isna(last) or rd > last:
        raise ContractError(f"No hay observaciones de {station} en la fecha de emisión {rd.date()} (último dato: {None if pd.isna(last) else last.date()})")
    hist = obs[(obs["station_code"] == station) & (pd.to_datetime(obs["date"]) <= rd)]   # nunca predictores posteriores a t
    tab = bundle["feature_builder"].transform(hist, with_target=False)
    row = tab[(tab["station_code"] == station) & (tab["date"] == rd)]
    if row.empty:
        raise ContractError("No se pudieron construir los predictores para esa estación y fecha")
    row = row.iloc[0].copy()
    for k, v in overrides.items():
        try:
            row[k] = float(v)
        except (TypeError, ValueError) as e:
            raise ContractError(f"Valor no numérico para «{k}»") from e
        notes.append(f"«{FEATURE_LABELS.get(k, k)}» modificado manualmente a {float(v):g} (análisis exploratorio)")
    if pd.isna(row.get("spi3")):
        raise ContractError("SPI-3 no calculable en la fecha de emisión: falta precipitación de alguno de los 3 meses previos")
    return row, notes


def applicability(row: pd.Series, bundle: dict, synthetic: bool, ref_date) -> dict:
    """Comprobaciones marginales de dominio: rango de entrenamiento (deciles guardados), rangos físicos, faltantes y periodo."""
    feats, rs = bundle["features"], bundle.get("reference_stats") or {}
    checks, out_range, tails = [], [], []
    for f in feats:
        v = row.get(f)
        if v is None or pd.isna(v) or f not in rs:
            continue
        q = rs[f]["q"]
        if v < q[0] or v > q[-1]:
            out_range.append({"variable": FEATURE_LABELS.get(f, f), "valor": float(v), "min_entrenamiento": q[0], "max_entrenamiento": q[-1]})
        elif v < q[1] or v > q[-2]:
            tails.append(FEATURE_LABELS.get(f, f))
    miss = [FEATURE_LABELS.get(f, f) for f in feats if pd.isna(row.get(f))]
    phys = []
    for raw, col in (("precip_mm", "precip_mm"), ("t2m_c", "t2m_c"), ("rh_pct", "rh_pct"), ("wind_ms", "wind_ms")):
        v = row.get(col)
        lo, hi = DICTIONARY[raw]["rango"]
        if v is not None and not pd.isna(v) and not (lo <= v <= hi):
            phys.append(f"{raw}={v} fuera del rango físico [{lo}, {hi}]")
    test_start = pd.Timestamp(bundle.get("test_start") or "2100-01-01")
    after = pd.Timestamp(ref_date) >= test_start
    checks.append({"comprobacion": "Rango de entrenamiento (deciles mín./máx. por variable)", "resultado": f"{len(out_range)} variable(s) fuera de rango"})
    checks.append({"comprobacion": "Colas de la distribución de entrenamiento (< P10 o > P90)", "resultado": f"{len(tails)} variable(s)"})
    checks.append({"comprobacion": "Rangos físicos de las variables observadas", "resultado": "; ".join(phys) or "sin problemas"})
    checks.append({"comprobacion": "Predictores faltantes (se imputan con la mediana de ENTRENAMIENTO del pipeline)", "resultado": f"{len(miss)} de {len(feats)}"})
    checks.append({"comprobacion": "Periodo respecto al entrenamiento", "resultado": f"fecha {'posterior o igual' if after else 'anterior'} al inicio de la prueba ({test_start.date()})"})
    if synthetic:
        label = "No utilizable para operación: dataset de demostración"
    elif phys:
        label = "No evaluable: valores físicamente imposibles en la entrada"
    elif out_range or len(miss) > 0.3 * len(feats):
        label = "Precaución: una o más variables se encuentran fuera del rango de entrenamiento" if out_range else "Precaución: demasiados predictores faltantes"
    else:
        label = "Sin alertas de entrada detectadas"
    return {"estado": label, "comprobaciones": checks, "fuera_de_rango": out_range, "en_colas": tails, "faltantes": miss,
            "posterior_al_entrenamiento": bool(after),
            "alcance": ("Comprobaciones MARGINALES por variable: no detectan combinaciones inusuales de variables ni demuestran que el caso pertenezca "
                        "al dominio de validez del modelo.")}


def apply_severity(rules: list[dict], task: str, value: float, station: str, when: date) -> dict:
    """Aplica la regla vigente de mayor rango cuyo umbral se cumple. Sin regla aplicable → «Severidad no configurada»."""
    valid = [r for r in rules if r["task"] == task and (r.get("valid_from") is None or r["valid_from"] <= when)
             and (r.get("valid_to") is None or r["valid_to"] >= when)]
    if not valid:
        return {"categoria": SEVERITY_NONE, "regla": None, "motivo": "no hay una regla de severidad documentada y vigente para esta tarea"}
    ops = {"<=": lambda a, b: a <= b, "<": lambda a, b: a < b, ">=": lambda a, b: a >= b, ">": lambda a, b: a > b}
    hit = [r for r in valid if ops[r["operator"]](value, r["threshold"])]
    if not hit:
        rs = valid[0]
        return {"categoria": "Sin categoría de sequía según la regla", "regla": {k: rs[k] for k in ("rule_set", "version", "source")},
                "motivo": f"el valor {value:.3f} no cumple ningún umbral de «{rs['rule_set']}» v{rs['version']}"}
    r = max(hit, key=lambda x: x["rank"])
    return {"categoria": r["category"], "regla": {k: r[k] for k in ("rule_set", "rule_id", "version", "variable", "operator", "threshold", "unit", "source",
                                                                      "responsible", "warnings")},
            "motivo": f"{r['variable']} = {value:.3f} {r['operator']} {r['threshold']}"}


def input_hash(release_code: str, artifact_sha: str, station: str, ref_date, row: pd.Series, feats: list[str]) -> str:
    vals = {f: (None if pd.isna(row.get(f)) else round(float(row[f]), 8)) for f in feats}
    return hashlib.sha256(json.dumps({"r": release_code, "a": artifact_sha, "s": station, "d": str(pd.Timestamp(ref_date).date()), "x": vals},
                                     sort_keys=True).encode()).hexdigest()


def predict_case(bundle: dict, row: pd.Series, rules: list[dict], certification: dict, station: str, ref_date, explain: bool = True) -> dict:
    from ml.explainability import xai
    from ml.preprocessing.spi import spi_category
    task, feats, model = bundle["task"], bundle["features"], bundle["model"]
    X = pd.DataFrame([row[feats].astype(float).to_numpy()], columns=feats)
    h = int(bundle["horizon"])
    target = pd.Timestamp(ref_date).to_period("M").to_timestamp() + pd.DateOffset(months=h)
    out = {"tarea": task, "horizonte_meses": h, "fecha_emision": str(pd.Timestamp(ref_date).to_period("M").to_timestamp().date()),
           "fecha_objetivo": str(target.date()), "estacion": station,
           "entrada": [{"variable": f, "etiqueta": FEATURE_LABELS.get(f, f), "valor": None if pd.isna(row[f]) else float(row[f])} for f in feats]}
    if task == "regresion":
        v = float(model.predict(X)[0])
        c = bundle.get("conformal") or {}
        unc = {"tipo": "no disponible", "motivo": "el artefacto no trae un método de intervalo validado"}
        if c.get("q80") is not None:
            unc = {"tipo": "intervalo de PREDICCIÓN (no de confianza)", "metodo": c.get("metodo"), "nivel_80": [v - c["q80"], v + c["q80"]],
                   "nivel_95": [v - c["q95"], v + c["q95"]], "cobertura_empirica_prueba": {"80": c.get("cobertura_prueba_80"), "95": c.get("cobertura_prueba_95")},
                   "advertencia": "Cobertura nominal no garantizada: dependencia temporal y cambio de régimen (2015–2024 más húmedo) la reducen; "
                                  "la entrada individual no recalibra el intervalo."}
        pers = float(row["spi3"])
        from ml.inference.predictor import PROB_METODO, drought_probability
        pd_ = drought_probability(v, c)
        out.update(resultado={"valor": v, "unidad": "SPI-3 (adimensional)", "categoria_spi_descriptiva": spi_category(v),
                              "probabilidad_sequia_indicativa": pd_, "metodo_probabilidad": PROB_METODO if pd_ is not None else None},
                   incertidumbre=unc,
                   referencias={"persistencia (SPI-3 actual)": pers, "diferencia vs persistencia": v - pers, "climatologia (SPI = 0 por construcción)": 0.0})
        sev_value = v
    else:
        p = float(model.predict_proba(X)[0, 1])
        thr = bundle.get("threshold")
        probs = {"0 = sin sequía": 1 - p, "1 = sequía": p}
        cal = certification.get("calibracion") or {}
        out.update(resultado={"clase_positiva": POSITIVE_CLASS, "score_clase_positiva": p, "probabilidades": probs,
                              "tipo_score": cal.get("tipo", "probabilidad del modelo (calibración no documentada)"),
                              "umbral": thr, "origen_umbral": "maximiza F1 en predicciones OOF de la validación cruzada (registrado en el artefacto)" if thr is not None else None,
                              "clase_predicha": (int(p >= thr) if thr is not None else None)},
                   incertidumbre={"tipo": "probabilidad por clase", "metodo": cal.get("metodo", "no documentado"), "ece_prueba": cal.get("ece"),
                                  "intervalo": "no disponible (no se implementaron conjuntos de predicción calibrados para clasificación)"})
        sev_value = p
    out["severidad"] = apply_severity(rules, task, sev_value, station, date.today())   # vigencia: fecha en que se APLICA la regla
    if explain:
        loc = xai.local_shap(model, task, X, bundle["background"])
        out["explicacion"] = {"metodo": f"{loc['metodo']} (semilla 42; fondo: 40 filas de la muestra de entrenamiento guardada)", "valor_base": loc["valor_base"],
                              "contribuciones": loc["contribuciones"][:12],
                              "propiedad": "valor base + Σ contribuciones ≈ score del modelo (aditividad de SHAP)",
                              "limite": "Contribuciones asociadas al score del modelo frente a la referencia de fondo; no son causas ni recomendaciones."}
    return out
