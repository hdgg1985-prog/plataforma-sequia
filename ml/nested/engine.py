"""Motor de validación cruzada anidada 5 × 3.

Para cada modelo y cada pliegue externo k:
  1. outer_train / outer_val cronológicos con purga (``splits.plan``).
  2. tres pliegues internos SÓLO a partir de outer_train.
  3. estudio Optuna independiente: cada ensayo se evalúa en los 3 internos (media de la métrica primaria).
  4. se guardan los mejores hiperparámetros y el historial de ensayos.
  5. (clasificación) el umbral operativo se elige con predicciones OOF INTERNAS.
  6. se reentrena un único pipeline en outer_train y se predice outer_val UNA vez.
  7. se guarda una observación resumen por pliegue externo.
outer_val nunca interviene en hiperparámetros, umbrales, variables ni número de iteraciones. La
importancia por permutación en outer_val se calcula después de las métricas, sólo como explicación.
"""
from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np
import optuna
import pandas as pd
from scipy import stats
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, brier_score_loss, confusion_matrix, f1_score,
                             mean_absolute_error, mean_squared_error, precision_score, r2_score, recall_score, roc_auc_score)

from ml.nested.data import NestedTable
from ml.nested.models import LABELS, NotEvaluableError, make, suggest
from ml.nested.splits import check_classes

optuna.logging.set_verbosity(optuna.logging.WARNING)
PRIMARY = {"clasificacion": {"roc_auc": "ROC-AUC", "pr_auc": "PR-AUC (precisión promedio)", "balanced_accuracy": "Exactitud balanceada (umbral fijo interno)"},
           "regresion": {"rmse": "RMSE", "mae": "MAE"}}
SAMPLERS = {"tpe": "TPE (Tree-structured Parzen Estimator)", "random": "Aleatorio", "grid": "Grilla (sólo espacios discretos pequeños)"}
PRUNERS = {"none": "Sin poda", "median": "Mediana (MedianPruner)"}
TRIAL_CATCH = (ValueError, ArithmeticError, np.linalg.LinAlgError)


class StudyConflict(Exception):
    """Estudio persistente existente sin reanudación solicitada, o con configuración distinta."""


class Cancelled(Exception):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


class NotEvaluableRun(Exception):
    def __init__(self, problems: list[str]):
        super().__init__("; ".join(problems))
        self.problems = problems


# --------------------------------------------------------------------------- métricas
def inner_metric(task: str, metric: str, y, s, has_proba: bool = True) -> float:
    if task == "clasificacion":
        if metric == "balanced_accuracy":     # umbral fijo y declarado: 0,5 (probabilidad) o 0 (función de decisión)
            return float(balanced_accuracy_score(y, (np.asarray(s) >= (0.5 if has_proba else 0.0)).astype(int)))
        return float(roc_auc_score(y, s) if metric == "roc_auc" else average_precision_score(y, s))
    if metric == "mae":
        return float(mean_absolute_error(y, s))
    return float(np.sqrt(mean_squared_error(y, s)))


def make_sampler(name: str, seed: int, sp: list[dict] | None = None):
    if name == "random":
        return optuna.samplers.RandomSampler(seed=seed)
    if name == "grid":
        from ml.nested.spaces import grid_space
        grid, why = grid_space(sp or [])
        if grid is None:
            raise ValueError(f"GridSampler incompatible: {why}")
        return optuna.samplers.GridSampler(grid, seed=seed)
    if name != "tpe":
        raise ValueError(f"Sampler desconocido: {name}")
    return optuna.samplers.TPESampler(seed=seed)


def make_pruner(name: str, min_trials: int = 5, warmup: int = 0):
    if name == "median":
        return optuna.pruners.MedianPruner(n_startup_trials=int(min_trials), n_warmup_steps=int(warmup))
    if name not in (None, "none"):
        raise ValueError(f"Pruner desconocido: {name}")
    return optuna.pruners.NopPruner()


def choose_threshold(y: np.ndarray, s: np.ndarray, rule: str, recall_min: float) -> tuple[float, str]:
    qs = np.unique(np.quantile(s, np.linspace(0.01, 0.99, 199)))
    best, info = None, ""
    if rule == "recall_min":
        cands = []
        for t in qs:
            p = (s >= t).astype(int)
            rec = recall_score(y, p, zero_division=0)
            if rec >= recall_min:
                tn = ((p == 0) & (y == 0)).sum()
                spec = tn / max(1, (y == 0).sum())
                cands.append((spec, t))
        if cands:
            best = max(cands)[1]
            info = f"máxima especificidad con recall interno ≥ {recall_min:.2f}"
        else:
            best = float(qs.min())
            info = f"ningún umbral alcanzó recall {recall_min:.2f}; se usó el de mayor recall"
    else:
        scores = [(balanced_accuracy_score(y, (s >= t).astype(int)), t) for t in qs]
        best = max(scores)[1]
        info = "máxima exactitud balanceada en predicciones internas OOF"
    return float(best), info


def class_metrics(y, s, thr: float, calibrated: bool) -> dict:
    y = np.asarray(y).astype(int)
    p = (np.asarray(s) >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    out = {"roc_auc": float(roc_auc_score(y, s)), "pr_auc": float(average_precision_score(y, s)),
           "precision": float(precision_score(y, p, zero_division=0)), "recall": float(recall_score(y, p, zero_division=0)),
           "f1": float(f1_score(y, p, zero_division=0)), "balanced_accuracy": float(balanced_accuracy_score(y, p)),
           "specificity": float(tn / max(1, tn + fp)), "prevalencia": float(y.mean()), "n": int(len(y)),
           "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}, "umbral": thr}
    out["brier"] = float(brier_score_loss(y, np.clip(s, 0, 1))) if calibrated else None
    return out


def reg_metrics(y, pred) -> dict:
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    return {"mae": float(mean_absolute_error(y, pred)), "rmse": float(np.sqrt(mean_squared_error(y, pred))),
            "sesgo": float(np.mean(pred - y)), "r2": float(r2_score(y, pred)), "n": int(len(y))}


def aggregate(values: list[float]) -> dict:
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], float)
    if v.size == 0:
        return {}
    out = {"media": float(v.mean()), "mediana": float(np.median(v)), "minimo": float(v.min()), "maximo": float(v.max()), "n_pliegues": int(v.size)}
    if v.size > 1:
        sd = float(v.std(ddof=1))
        h = float(stats.t.ppf(0.975, v.size - 1) * sd / np.sqrt(v.size))
        out.update(desv_estandar=sd, ic95_t=[out["media"] - h, out["media"] + h])
    return out


# --------------------------------------------------------------------------- motor
def run_nested(tab: NestedTable, plan: dict, models: list[str], *, trials: int, seed: int, primary_metric: str,
               threshold_rule: str = "balanced_accuracy", recall_min: float = 0.7, n_jobs: int = 1, time_budget_s: float | None = None,
               cancel_check: Callable[[], bool] = lambda: False, emit: Callable[[dict], None] = lambda e: None,
               permutation: bool = True, model_factory: Callable = make, options: dict | None = None) -> dict:
    """``options`` (Fase 7): sampler (tpe|random|grid), pruner (none|median), pruner_min_trials, pruner_warmup,
    space_overrides ({param: …} o {modelo: {param: …}}), storage (URL de Optuna), study_name (fn(modelo, k, versión) → str),
    study_config (dict comparado al reanudar) y resume (bool)."""
    opt = {"sampler": "tpe", "pruner": "none", "pruner_min_trials": 5, "pruner_warmup": 0, "space_overrides": None, "storage": None,
           "study_name": None, "study_config": {}, "resume": False, **(options or {})}
    task = tab.task
    if primary_metric not in PRIMARY[task]:
        raise ValueError(f"Métrica primaria «{primary_metric}» no válida para {task}")
    outer, inner = plan["outer"], plan["inner"]
    if len(outer) != 5 or any(len(inner[s.fold]) != 3 for s in outer):
        raise ValueError("La evaluación científica exige exactamente 5 pliegues externos × 3 internos")
    if task == "clasificacion":
        probs = check_classes(tab.y, outer, inner)
        if probs:
            raise NotEvaluableRun(probs)
    X, y, meta = tab.X, tab.y.to_numpy(), tab.meta
    direction = "maximize" if task == "clasificacion" else "minimize"
    t0 = time.time()
    per_outer = trials * 3 + (3 if task == "clasificacion" else 0) + 1
    total = len(models) * len(outer) * per_outer
    done = [0]

    def tick(stage: str, **kw):
        if cancel_check():
            raise Cancelled("cancelado por el usuario")
        el = time.time() - t0
        if time_budget_s and el > time_budget_s:
            raise Cancelled(f"presupuesto de tiempo agotado ({time_budget_s / 60:.0f} min)")
        frac = done[0] / total
        eta = el / frac * (1 - frac) if frac > 0.02 else None
        emit({"tipo": "progreso", "etapa": stage, "progreso": round(frac, 4), "transcurrido_s": round(el, 1),
              "restante_aprox_s": None if eta is None else round(eta, 0), **kw})

    results = {"modelos": {}, "estado": "completado", "motivo": None, "pliegues_externos": [s.describe() for s in outer],
               "pliegues_internos": {str(k): [i.describe() for i in v] for k, v in inner.items()}}
    try:
        for m in models:
            label = LABELS[m]
            rec = {"modelo": m, "etiqueta": label, "estado": "en curso", "pliegues": []}
            results["modelos"][m] = rec
            emit({"tipo": "modelo_inicio", "modelo": m, "etiqueta": label})
            try:
                for s in outer:
                    rec["pliegues"].append(_outer_fold(tab, X, y, meta, s, inner[s.fold], m, trials, seed, primary_metric, direction,
                                                       threshold_rule, recall_min, n_jobs, permutation, model_factory, tick, done, emit, opt))
                rec["estado"] = "completado"
            except NotEvaluableError as e:
                rec["estado"], rec["motivo"] = "no_evaluable", str(e)
                emit({"tipo": "aviso", "modelo": m, "mensaje": f"{label}: no evaluable en esta ejecución – {e}"})
                done[0] = (models.index(m) + 1) * len(outer) * per_outer
            rec["resumen"] = _summary(rec, task)
            emit({"tipo": "modelo_fin", "modelo": m, "estado": rec["estado"], "pliegues_completados": len(rec["pliegues"])})
    except Cancelled as c:
        results["estado"], results["motivo"] = "cancelado", c.reason
        for rec in results["modelos"].values():
            if rec["estado"] == "en curso":
                rec["estado"] = "incompleto"
                rec["resumen"] = _summary(rec, task)
    results["duracion_s"] = round(time.time() - t0, 1)
    results["comparacion"] = _comparison(results, task, primary_metric)
    return results


def _overrides_for(opt: dict, m: str, task: str):
    ov = opt.get("space_overrides")
    if not ov:
        return None
    from ml.nested.models import MODELS
    if set(ov) <= set(MODELS[task]):
        return ov.get(m)
    return ov


def _open_study(opt, m, k, sv, direction, sampler, pruner, metric, seed):
    import json as _j
    if not opt.get("storage"):
        return optuna.create_study(direction=direction, sampler=sampler, pruner=pruner), False
    name = opt["study_name"](m, k, sv)
    cfg = _j.loads(_j.dumps({**opt.get("study_config", {}), "modelo": m, "externo": k, "space_version": sv, "sampler": opt["sampler"],
                             "pruner": opt["pruner"], "pruner_min_trials": opt["pruner_min_trials"], "pruner_warmup": opt["pruner_warmup"],
                             "metrica": metric, "direccion": direction, "semilla": seed, "internos": 3}, sort_keys=True, default=str))
    exists = name in optuna.study.get_all_study_names(opt["storage"])
    if exists and not opt.get("resume"):
        raise StudyConflict(f"El estudio «{name}» ya existe: active «reanudar» para continuarlo o cambie la semilla/configuración")
    study = optuna.create_study(study_name=name, storage=opt["storage"], direction=direction, sampler=sampler, pruner=pruner, load_if_exists=True)
    if exists:
        if study.user_attrs.get("config") != cfg:
            diff = sorted(k2 for k2 in set(cfg) | set(study.user_attrs.get("config") or {}) if cfg.get(k2) != (study.user_attrs.get("config") or {}).get(k2))
            raise StudyConflict(f"La configuración del estudio «{name}» no coincide con la solicitada (difiere en: {', '.join(diff)}); no se reanuda")
    else:
        study.set_user_attr("config", cfg)
    return study, exists


def _trial_rows(study) -> tuple[list[dict], dict]:
    from ml.nested.spaces import to_model_params
    rows, cnt = [], {"COMPLETE": 0, "PRUNED": 0, "FAIL": 0}
    for t in study.trials:
        st = t.state.name
        if st in cnt:
            cnt[st] += 1
        rows.append({"ensayo": t.number + 1, "estado": st, "valor": t.value if st == "COMPLETE" else None,
                     "duracion_s": round(t.duration.total_seconds(), 3) if t.duration else None, "parametros_crudos": dict(t.params),
                     "parametros": to_model_params(dict(t.params)), "valores_internos": t.user_attrs.get("valores_internos"),
                     "intermedios": {str(s): float(v) for s, v in t.intermediate_values.items()}, "error": t.user_attrs.get("error"),
                     "inicio": t.datetime_start.isoformat() if t.datetime_start else None})
    return rows, cnt


def _importance(study, seed) -> dict:
    comp = [t for t in study.trials if t.state.name == "COMPLETE"]
    if len(comp) < 2:
        return {"valores": None, "motivo": "Se necesitan al menos 2 trials completos para estimar importancias.", "n_trials": len(comp)}
    if np.ptp([t.value for t in comp]) == 0:
        return {"valores": None, "motivo": "Los trials completos tienen el mismo valor: no hay variación que atribuir.", "n_trials": len(comp)}
    try:
        from optuna.importance import FanovaImportanceEvaluator, get_param_importances
        imp = get_param_importances(study, evaluator=FanovaImportanceEvaluator(seed=seed))
        if not imp:
            return {"valores": None, "motivo": "Sin parámetros comunes que varíen entre trials completos.", "n_trials": len(comp)}
        return {"valores": {k: float(v) for k, v in imp.items()}, "metodo": "fANOVA (optuna.importance)", "n_trials": len(comp)}
    except Exception as e:  # noqa: BLE001
        return {"valores": None, "motivo": f"Importancia no calculable: {type(e).__name__}: {str(e)[:200]}", "n_trials": len(comp)}


def _outer_fold(tab, X, y, meta, s, ins, m, trials, seed, metric, direction, rule, recall_min, n_jobs, permutation, factory, tick, done, emit, opt=None):
    from ml.nested import spaces as SP
    opt = opt or {"sampler": "tpe", "pruner": "none", "pruner_min_trials": 5, "pruner_warmup": 0}
    task = tab.task
    k = s.fold
    t_fold = time.time()
    tr, va = s.train_idx, s.val_idx
    Xtr, ytr, mtr = X.iloc[tr], y[tr], meta.iloc[tr]
    Xva, yva, mva = X.iloc[va], y[va], meta.iloc[va]
    ov = _overrides_for(opt, m, task)
    sp = SP.spec(task, m, ov)
    sv = SP.space_version(task, m, ov)
    use_pruner = opt.get("pruner") == "median"

    def objective(trial):
        params = SP.to_model_params(SP.suggest_from(trial, sp))
        emit({"tipo": "trial", "event": "trial_started", "modelo": m, "externo": k, "trial": trial.number + 1})
        vals = []
        for j, i in enumerate(ins):
            tick("optimizando", modelo=m, externo=k, interno=i.fold, ensayo=trial.number + 1, ensayos=trials,
                 mejor_interno=_best(trial.study))
            try:
                c = factory(m, task, params, seed, n_jobs, tab.persist_feature).fit(Xtr.iloc[i.train_idx], ytr[i.train_idx], mtr.iloc[i.train_idx])
                xv = Xtr.iloc[i.val_idx]
                out = c.score(xv) if task == "clasificacion" else c.predict(xv)
                vals.append(inner_metric(task, metric, ytr[i.val_idx], out, getattr(c, "has_proba", True)))
            except TRIAL_CATCH as e:
                trial.set_user_attr("error", f"{type(e).__name__}: {str(e)[:300]}")
                done[0] += len(ins) - j
                raise
            done[0] += 1
            emit({"tipo": "trial", "event": "inner_fold_finished", "modelo": m, "externo": k, "trial": trial.number + 1, "inner_fold": j + 1,
                  "valor_interno": vals[-1]})
            trial.set_user_attr("valores_internos", vals)
            if use_pruner:
                trial.report(float(np.mean(vals)), step=j)
                if trial.should_prune():
                    done[0] += len(ins) - j - 1
                    raise optuna.TrialPruned()
        return float(np.mean(vals))

    def on_trial(study, ft):
        emit({"tipo": "trial", "event": "trial_finished", "modelo": m, "externo": k, "trial": ft.number + 1, "estado": ft.state.name,
              "valor_interno": ft.value if ft.state.name == "COMPLETE" else None,
              "duracion_s": round(ft.duration.total_seconds(), 3) if ft.duration else None})

    sseed = seed + 1000 * k
    study, resumed = _open_study(opt, m, k, sv, direction, make_sampler(opt.get("sampler", "tpe"), sseed, sp),
                                 make_pruner(opt.get("pruner"), opt.get("pruner_min_trials", 5), opt.get("pruner_warmup", 0)), metric, seed)
    tick("preparando datos", modelo=m, externo=k)
    finished = sum(1 for t in study.trials if t.state.is_finished())
    remaining = max(0, trials - finished)
    done[0] += (trials - remaining) * len(ins)
    if remaining:
        study.optimize(objective, n_trials=remaining, catch=TRIAL_CATCH, callbacks=[on_trial])
    trial_log, counts = _trial_rows(study)
    if counts["COMPLETE"] == 0:
        raise NotEvaluableError(f"pliegue externo {k}: ningún trial completo ({counts['PRUNED']} podados, {counts['FAIL']} fallidos)")
    best_params = SP.to_model_params(dict(study.best_trial.params))
    emit({"tipo": "mejores_parametros", "modelo": m, "externo": k, "parametros": best_params, "valor_interno": study.best_value})
    thr, thr_info = None, None
    if task == "clasificacion":
        oy, os_ = [], []
        for i in ins:
            tick("umbral con OOF interno", modelo=m, externo=k, interno=i.fold)
            c = factory(m, task, best_params, seed, n_jobs, tab.persist_feature).fit(Xtr.iloc[i.train_idx], ytr[i.train_idx], mtr.iloc[i.train_idx])
            oy.append(ytr[i.val_idx])
            os_.append(c.score(Xtr.iloc[i.val_idx]))
            done[0] += 1
        thr, thr_info = choose_threshold(np.concatenate(oy), np.concatenate(os_), rule, recall_min)
    tick("reentrenando outer_train", modelo=m, externo=k)
    cand = factory(m, task, best_params, seed, n_jobs, tab.persist_feature).fit(Xtr, ytr, mtr)
    done[0] += 1
    tick("evaluando outer_val", modelo=m, externo=k)
    ids = {"fecha": mva["date"].dt.strftime("%Y-%m-%d"), "fecha_objetivo": mva["target_date"].dt.strftime("%Y-%m-%d"),
           "estacion": mva["station_code"].to_numpy(), "y": yva}
    if task == "clasificacion":
        sc = cand.score(Xva)                                 # única predicción de outer_val
        mets = class_metrics(yva, sc, thr, cand.calibrated)
        base, pers_row, clim_row = _class_baselines(tab, tr, va, ytr, yva, thr)
        preds = pd.DataFrame({**ids, "puntaje": sc, "prediccion": (sc >= thr).astype(int), "persistencia": pers_row, "climatologia": clim_row})
    else:
        pr = cand.predict(Xva)
        mets = reg_metrics(yva, pr)
        base, pers_row, clim_row = _reg_baselines(tab, tr, va, ytr, yva, mets)
        preds = pd.DataFrame({**ids, "prediccion": pr, "persistencia": pers_row, "climatologia": clim_row})
        mets["errores"] = _error_breakdown(mva, yva, pr, ytr)
    tick("explicabilidad (post-evaluación)", modelo=m, externo=k)
    imp = {"intrinseca": cand.intrinsic_importance()}
    if permutation:
        imp["permutacion"] = _permutation(cand, Xva, yva, task, metric, seed)
    fold = {"pliegue": k, **s.describe(), "mejores_parametros": best_params, "mejor_valor_interno": float(study.best_value),
            "metrica_interna": metric, "ensayos": trial_log, "conteo_estados": counts, "mejor_ensayo": study.best_trial.number + 1,
            "estudio": {"nombre": study.study_name if opt.get("storage") else None, "reanudado": resumed, "version_espacio": sv,
                        "sampler": opt.get("sampler", "tpe"), "pruner": opt.get("pruner", "none"), "semilla_sampler": sseed,
                        "espacio": SP.describe(task, m, ov)},
            "importancia_hiperparametros": _importance(study, seed),
            "umbral": thr, "criterio_umbral": thr_info,
            "origen_umbral": "predicciones OOF internas (fijado antes de evaluar outer_val)" if thr is not None else None,
            "tipo_puntaje": ("probabilidad" if cand.has_proba else "puntaje de decisión (no probabilístico)") if task == "clasificacion" else None,
            "probabilidad_calibrada": bool(cand.calibrated) if task == "clasificacion" else None,
            "horizonte": tab.horizon, "metricas": mets,
            "referencias": base, "importancia": imp, "predicciones": preds.to_dict("records"),
            "duracion_s": round(time.time() - t_fold, 1), "_modelo": cand}
    # Sólo el estado: las métricas de outer_val quedan en results.json y se muestran al terminar toda la ejecución.
    emit({"tipo": "externo_fin", "event": "outer_fold_evaluated", "modelo": m, "externo": k, "estado": "evaluado",
          "parametros": best_params, "conteo_estados": counts, "duracion_s": fold["duracion_s"]})
    return fold


def _best(study):
    try:
        return float(study.best_value)
    except ValueError:
        return None


def _class_baselines(tab, tr, va, ytr, yva, thr):
    out = {}
    ps = tab.persistence.to_numpy()[va]
    out["persistencia"] = {"roc_auc": float(roc_auc_score(yva, ps)), "pr_auc": float(average_precision_score(yva, ps))}
    if tab.persistence_label is not None:
        pl = tab.persistence_label.to_numpy()[va]
        out["persistencia"].update(balanced_accuracy=float(balanced_accuracy_score(yva, pl)), recall=float(recall_score(yva, pl, zero_division=0)))
    mtr, mva = tab.meta.iloc[tr], tab.meta.iloc[va]
    prev = pd.Series(ytr).groupby([mtr["station_code"].to_numpy(), mtr["season"].to_numpy()]).mean()
    glob = float(np.mean(ytr))
    clim = np.array([prev.get((a, b), glob) for a, b in zip(mva["station_code"], mva["season"])])
    out["climatologia"] = {"roc_auc": float(roc_auc_score(yva, clim)) if np.ptp(clim) > 0 else None,
                           "pr_auc": float(average_precision_score(yva, clim)), "nota": "prevalencia por estación y mes en outer_train"}
    return out, ps, clim


def _reg_baselines(tab, tr, va, ytr, yva, mets):
    pers = tab.persistence.to_numpy()[va]
    mtr, mva = tab.meta.iloc[tr], tab.meta.iloc[va]
    mean = pd.Series(ytr).groupby([mtr["station_code"].to_numpy(), mtr["season"].to_numpy()]).mean()
    st_mean = pd.Series(ytr).groupby(mtr["station_code"].to_numpy()).mean()
    clim = np.array([mean.get((a, b), st_mean.get(a, float(np.mean(ytr)))) for a, b in zip(mva["station_code"], mva["season"])])
    out = {"persistencia": reg_metrics(yva, pers), "climatologia": {**reg_metrics(yva, clim), "nota": "media por estación y mes en outer_train"}}
    for k in ("persistencia", "climatologia"):
        out[k]["skill_rmse"] = float(1 - mets["rmse"] / out[k]["rmse"]) if out[k]["rmse"] > 0 else None
    return out, pers, clim


def _error_breakdown(mva, y, pred, ytr) -> dict:
    df = pd.DataFrame({"estacion": mva["station_code"].to_numpy(), "mes": mva["season"].to_numpy(), "y": y, "e": pred - y})
    q = np.quantile(ytr, [1 / 3, 2 / 3])
    df["magnitud"] = pd.cut(df["y"], [-np.inf, q[0], q[1], np.inf], labels=["bajo", "medio", "alto"]).astype(str)
    agg = lambda g: pd.Series({"mae": float(g["e"].abs().mean()), "sesgo": float(g["e"].mean()), "n": int(len(g))})  # noqa: E731
    return {k: df.groupby(k).apply(agg, include_groups=False).reset_index().to_dict("records") for k in ("estacion", "mes", "magnitud")}


def _permutation(cand, Xva, yva, task, metric, seed, repeats: int = 3) -> dict:
    rng = np.random.default_rng(seed)
    f = (lambda X: cand.score(X)) if task == "clasificacion" else (lambda X: cand.predict(X))
    hp = getattr(cand, "has_proba", True)
    base = inner_metric(task, metric, yva, f(Xva), hp)
    sign = 1 if task == "clasificacion" else -1      # importancia = degradación de la métrica
    out = {}
    for col in Xva.columns:
        drops = []
        for _ in range(repeats):
            Xp = Xva.copy()
            Xp[col] = rng.permutation(Xp[col].to_numpy())
            drops.append(sign * (base - inner_metric(task, metric, yva, f(Xp), hp)))
        out[col] = float(np.mean(drops))
    return {"tipo": f"permutación en outer_val ({repeats} repeticiones; degradación de {metric})", "valores": out}


def _summary(rec: dict, task: str) -> dict:
    keys = ("roc_auc", "pr_auc", "precision", "recall", "f1", "balanced_accuracy", "specificity", "brier") if task == "clasificacion" \
        else ("mae", "rmse", "sesgo", "r2")
    s = {k: aggregate([f["metricas"].get(k) for f in rec["pliegues"]]) for k in keys}
    if task == "regresion":
        s["skill_vs_persistencia"] = aggregate([f["referencias"]["persistencia"]["skill_rmse"] for f in rec["pliegues"]])
        s["skill_vs_climatologia"] = aggregate([f["referencias"]["climatologia"]["skill_rmse"] for f in rec["pliegues"]])
    s["pliegues_completados"] = len(rec["pliegues"])
    s["valido"] = rec["estado"] == "completado" and len(rec["pliegues"]) == 5
    return s


def _comparison(results: dict, task: str, metric: str) -> list[dict]:
    rows = []
    for m, rec in results["modelos"].items():
        agg = rec.get("resumen", {}).get(metric, {})
        rows.append({"modelo": rec["etiqueta"], "estado": rec["estado"], "pliegues": len(rec["pliegues"]), f"{metric}_media": agg.get("media"),
                     f"{metric}_desv": agg.get("desv_estandar"), **{f"{metric}_pliegue_{f['pliegue']}": f["metricas"].get(metric) for f in rec["pliegues"]}})
    return rows
