"""Fase 3 – Evaluación de ejecuciones anidadas 5×3 a partir de resultados GUARDADOS.

Reglas: no reentrena, no reajusta, no recalibra ni busca hiperparámetros; sólo lee las predicciones de
``outer_val`` que la Fase 2 calculó una vez por pliegue con hiperparámetros y umbral elegidos en los
pliegues internos. Las métricas internas de Optuna nunca se presentan como métricas externas.
La unidad inferencial es el pliegue externo (o bloques temporales en pruebas sobre errores pareados).
"""
from __future__ import annotations

import hashlib
import json
from collections import OrderedDict

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (accuracy_score, auc, average_precision_score, balanced_accuracy_score, brier_score_loss, confusion_matrix,
                             f1_score, log_loss, precision_recall_curve, precision_score, recall_score, roc_auc_score, roc_curve)

SELECTION_WARNING = ("Elegir un «ganador» con los mismos cinco resultados externos introduce sesgo de selección (optimismo): la "
                     "clasificación comparativa es EXPLORATORIA. Confirme el desempeño con una prueba final independiente "
                     "(periodo posterior no usado) o con validación externa en otras estaciones.")
NESTED_NOTE = ("Evaluación de CV anidada (estimación de la generalización del procedimiento a periodos futuros de estaciones ya "
               "observadas). NO es una prueba final independiente ni una validación externa.")
SCOPE_NOTE = ("Un pronóstico de riesgo o de caudal no es un balance de disponibilidad hídrica ni una alerta oficial (SENAMHI/ANA).")
FOLD_DEP = ("Los 5 pliegues temporales pueden ser dependientes y aportan muy poca potencia (con n = 5 el p mínimo exacto de Wilcoxon "
            "bilateral es 0,0625): la ausencia de significancia NO demuestra equivalencia.")


def cap(que: str, variable: str, alcance: str, n: str, metodo: str, interpretacion: str, advertencia: str, implicacion: str) -> str:
    return (f"Qué representa: {que} Variable y unidad: {variable}. Alcance: {alcance}. Muestras: {n}. Método: {metodo}. "
            f"Interpretación permitida: {interpretacion} Advertencia: {advertencia} Implicación para la vigilancia (no es alerta oficial): {implicacion}")


def rir(resultado: str, interpretacion: str, limite: str) -> dict:
    return {"Resultado": resultado, "Interpretación": interpretacion, "Límite": limite}


# --------------------------------------------------------------------------- tabla ordenada y procedencia
def tidy(res: dict) -> pd.DataFrame:
    """Una fila por (modelo, pliegue, observación) con su procedencia completa."""
    rows = []
    rid, task = res.get("run_id"), res["configuracion"]["task"]
    h = res["configuracion"].get("horizon")
    for m, rec in res.get("modelos", {}).items():
        for f in rec.get("pliegues", []):
            for p in f.get("predicciones", []):
                rows.append({"run_id": rid, "modelo": m, "tarea": task, "horizonte": f.get("horizonte", h), "pliegue": f["pliegue"],
                             "fecha": p.get("fecha"), "fecha_objetivo": p.get("fecha_objetivo"), "estacion": p.get("estacion"), "y": p.get("y"),
                             "puntaje": p.get("puntaje"), "prediccion": p.get("prediccion"), "persistencia": p.get("persistencia"),
                             "climatologia": p.get("climatologia"), "umbral": f.get("umbral")})
    df = pd.DataFrame(rows)
    if len(df):
        df["fecha"] = pd.to_datetime(df["fecha"])
        if df["fecha_objetivo"].notna().any():
            df["fecha_objetivo"] = pd.to_datetime(df["fecha_objetivo"])
    return df


def fold_meta(res: dict, m: str, f: dict) -> dict:
    calibrated = f.get("probabilidad_calibrada")
    if calibrated is None and res["configuracion"]["task"] == "clasificacion":
        calibrated = f["metricas"].get("brier") is not None            # ejecuciones antiguas: Brier sólo si era logístico
    return {"calibrada": bool(calibrated), "tipo_puntaje": f.get("tipo_puntaje") or ("probabilidad" if calibrated else "no registrado"),
            "origen_umbral": f.get("origen_umbral") or ("OOF interno (registrado en Fase 2)" if f.get("umbral") is not None else None)}


# --------------------------------------------------------------------------- integridad
def integrity(res: dict, df: pd.DataFrame, expected_folds: int = 5) -> dict:
    checks, evaluable = [], {}
    task = res["configuracion"]["task"]
    def add(control, ok, detalle, nivel="error"):
        checks.append({"control": control, "estado": "correcto" if ok else nivel, "detalle": detalle})
    add("Fuente de resultados", True, f"results.json de la ejecución {res.get('run_id')} (predicciones externas guardadas; sin reentrenamiento)")
    add("Datos sintéticos", not res.get("datos", {}).get("sintetico"),
        "SINTÉTICOS: análisis sólo demostrativo" if res.get("datos", {}).get("sintetico") else "Datos importados (no sintéticos)", "advertencia")
    folds_by_model = {}
    for m, rec in res.get("modelos", {}).items():
        ids = [f["pliegue"] for f in rec.get("pliegues", [])]
        folds_by_model[m] = ids
        add(f"{m}: pliegues externos completos", len(ids) == expected_folds and rec.get("estado") == "completado",
            f"{len(ids)} de {expected_folds} ({rec.get('estado')}{': ' + rec['motivo'] if rec.get('motivo') else ''})", "advertencia")
        add(f"{m}: identificadores de pliegue únicos", len(ids) == len(set(ids)), f"pliegues {ids}")
    if len(df):
        miss = int(df["y"].isna().sum() + (df["puntaje"].isna() & df["prediccion"].isna()).sum())
        add("Observación y predicción presentes", miss == 0, f"{miss} filas sin observado o sin predicción")
        dup = df.groupby(["modelo", "estacion", "fecha"])["pliegue"].nunique()
        nrep = int((dup > 1).sum())
        add("Observaciones en más de un outer_val", nrep == 0,
            f"{nrep} observaciones repetidas" + (" — las curvas agregadas usan TODAS las apariciones sin ponderar y se informa aquí" if nrep else ""),
            "advertencia")
        for m in df["modelo"].unique():
            sub = df[df["modelo"] == m]
            for k, g in sub.groupby("pliegue"):
                ok, motivo = True, ""
                if task == "clasificacion":
                    cls = {int(c) for c in g["y"].dropna().astype(int).unique()}
                    if len(cls) < 2:
                        ok, motivo = False, f"una sola clase en el pliegue ({sorted(cls)}): ROC/PR-AUC no calculables"
                    fm = fold_meta(res, m, next(f for f in res["modelos"][m]["pliegues"] if f["pliegue"] == k))
                    if fm["tipo_puntaje"] == "probabilidad" and ((g["puntaje"] < 0) | (g["puntaje"] > 1)).any():
                        ok, motivo = False, "probabilidades fuera de [0, 1]"
                    unknown = cls - {0, 1}
                    if unknown:
                        ok, motivo = False, f"clases desconocidas {sorted(unknown)}"
                evaluable[(m, int(k))] = (ok, motivo)
        keys = {m: {k: frozenset(zip(g["estacion"], g["fecha"])) for k, g in df[df["modelo"] == m].groupby("pliegue")} for m in df["modelo"].unique()}
        ms = list(keys)
        same = all(keys[a] == keys[ms[0]] for a in ms) if ms else True
        add("Mismos pliegues y poblaciones entre modelos", same, "idénticas filas (estación, fecha) por pliegue" if same else "las poblaciones difieren")
    cfg = res["configuracion"]
    add("Un solo dataset, horizonte, objetivo y tarea", True,
        f"SHA-256 {str(res.get('datos', {}).get('sha256'))[:12]}… · h={cfg.get('horizon')} · {cfg.get('target')} · {task}")
    add("Métricas internas separadas", True, "los valores de Optuna se muestran sólo como «mejor valor interno»; las métricas externas se recalculan de outer_val")
    add("Sin reentrenamiento ni recalibración", True, "la evaluación sólo lee predicciones guardadas")
    n_ok = sum(1 for v in evaluable.values() if v[0])
    return {"controles": checks, "evaluable": {f"{m}|{k}": {"evaluable": v[0], "motivo": v[1]} for (m, k), v in evaluable.items()},
            "pliegues_por_modelo": folds_by_model, "pliegues_evaluables": n_ok}


# --------------------------------------------------------------------------- métricas
def binary_metrics(y, score, thr: float, calibrated: bool, positive: int = 1) -> dict:
    y = (np.asarray(y).astype(int) == positive).astype(int)
    s = np.asarray(score, float)
    p = (s >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    out = {"n": int(len(y)), "positivos": int(y.sum()), "negativos": int(len(y) - y.sum()), "prevalencia": float(y.mean()),
           "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}, "umbral": float(thr),
           "accuracy": float(accuracy_score(y, p)), "balanced_accuracy": float(balanced_accuracy_score(y, p)),
           "precision": float(precision_score(y, p, zero_division=0)), "recall": float(recall_score(y, p, zero_division=0)),
           "specificity": float(tn / (tn + fp)) if tn + fp else None, "f1": float(f1_score(y, p, zero_division=0))}
    if len(np.unique(y)) < 2:
        out.update(roc_auc=None, average_precision=None, pr_auc=None, motivo_auc="una sola clase en el pliegue: no calculable (no se asigna 0,5)")
    else:
        pr, rc, _ = precision_recall_curve(y, s)
        out.update(roc_auc=float(roc_auc_score(y, s)), average_precision=float(average_precision_score(y, s)), pr_auc=float(auc(rc, pr)))
    if calibrated and s.min() >= 0 and s.max() <= 1:
        out["brier"] = float(brier_score_loss(y, s))
        out["log_loss"] = float(log_loss(y, np.clip(s, 1e-15, 1 - 1e-15), labels=[0, 1]))
    else:
        out["brier"] = out["log_loss"] = None
        out["motivo_brier"] = "sin probabilidades calibradas documentadas en Fase 2"
    return out


def multiclass_metrics(y, pred, proba: pd.DataFrame | None = None) -> dict:
    """Métricas por clase y promedios macro/micro/ponderado; ROC/PR one-vs-rest si hay probabilidades por clase."""
    y, pred = np.asarray(y), np.asarray(pred)
    labels = sorted(set(y) | set(pred))
    per = []
    for c in labels:
        yt, yp = (y == c).astype(int), (pred == c).astype(int)
        row = {"clase": c, "soporte": int(yt.sum()), "precision": float(precision_score(yt, yp, zero_division=0)),
               "recall": float(recall_score(yt, yp, zero_division=0)), "f1": float(f1_score(yt, yp, zero_division=0))}
        if proba is not None and c in proba:
            row["roc_auc_ovr"] = float(roc_auc_score(yt, proba[c])) if len(np.unique(yt)) == 2 else None
            row["ap_ovr"] = float(average_precision_score(yt, proba[c])) if yt.sum() else None
            if row["roc_auc_ovr"] is None:
                row["motivo"] = "clase ausente o única en el pliegue: AUC no calculable"
        per.append(row)
    avg = {}
    for a in ("macro", "micro", "weighted"):
        avg[a] = {"precision": float(precision_score(y, pred, average=a, zero_division=0)), "recall": float(recall_score(y, pred, average=a, zero_division=0)),
                  "f1": float(f1_score(y, pred, average=a, zero_division=0))}
    if proba is not None and all(len(np.unique((y == c).astype(int))) == 2 for c in proba.columns):
        avg["macro"]["roc_auc_ovr"] = float(roc_auc_score(y, proba[sorted(proba.columns)], multi_class="ovr", average="macro", labels=sorted(proba.columns)))
    return {"por_clase": per, "promedios": avg, "balanced_accuracy": float(balanced_accuracy_score(y, pred)), "accuracy": float(accuracy_score(y, pred)),
            "metodo": "one-vs-rest por clase; macro = media simple, micro = conteos globales, ponderado = por soporte"}


def confusion(y, pred, labels=(0, 1)) -> dict:
    cm = confusion_matrix(y, pred, labels=list(labels))
    with np.errstate(invalid="ignore", divide="ignore"):
        norm = cm / cm.sum(axis=1, keepdims=True)
    return {"etiquetas": list(labels), "conteos": cm.tolist(), "normalizada_fila": np.nan_to_num(norm).round(4).tolist(), "soporte": cm.sum(axis=1).tolist()}


def regression_metrics(y, pred, pers=None, clim=None) -> dict:
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    e = pred - y
    sst = float(((y - y.mean()) ** 2).sum())
    out = {"n": int(len(y)), "mae": float(np.abs(e).mean()), "rmse": float(np.sqrt((e ** 2).mean())), "sesgo": float(e.mean()),
           "mediana_error_abs": float(np.median(np.abs(e)))}
    if sst > 1e-12 and len(y) > 2:
        out["r2"] = out["nse"] = float(1 - (e ** 2).sum() / sst)
        out["aviso_r2"] = "R² y NSE coinciden (1 − SSE/SST con la media observada del pliegue)" + (
            "; varianza observada muy baja: poco interpretable" if np.std(y) < 0.05 * max(abs(np.mean(y)), 1e-9) else "")
    else:
        out["r2"] = out["nse"] = None
        out["aviso_r2"] = "varianza observada nula: R²/NSE no interpretables"
    if len(y) > 2 and np.std(y) > 0 and np.std(pred) > 0 and abs(y.mean()) > 1e-12:
        r = float(np.corrcoef(y, pred)[0, 1])
        alpha, beta = float(np.std(pred) / np.std(y)), float(pred.mean() / y.mean())
        out["kge"] = float(1 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2))
        out["kge_componentes"] = {"r": r, "alpha": alpha, "beta": beta}
    else:
        out["kge"] = None
    for name, b in (("persistencia", pers), ("climatologia", clim)):
        if b is not None and not pd.isna(np.asarray(b, float)).all():
            b = np.asarray(b, float)
            rb = float(np.sqrt(((b - y) ** 2).mean()))
            out[f"rmse_{name}"] = rb
            out[f"mae_{name}"] = float(np.abs(b - y).mean())
            out[f"skill_rmse_{name}"] = float(1 - out["rmse"] / rb) if rb > 0 else None
    return out


def curves(y, score, positive: int = 1) -> dict:
    y = (np.asarray(y).astype(int) == positive).astype(int)
    if len(np.unique(y)) < 2:
        return {"calculable": False, "motivo": "el pliegue contiene una sola clase: no se grafica ROC/PR"}
    fpr, tpr, _ = roc_curve(y, score)
    pr, rc, _ = precision_recall_curve(y, score)
    return {"calculable": True, "roc": {"fpr": fpr.tolist(), "tpr": tpr.tolist()}, "pr": {"recall": rc.tolist(), "precision": pr.tolist()},
            "prevalencia": float(y.mean()), "positivos": int(y.sum()), "negativos": int(len(y) - y.sum())}


def summarize(values) -> dict:
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], float)
    if v.size == 0:
        return {"n_pliegues": 0}
    return {"media": float(v.mean()), "desv_estandar": float(v.std(ddof=1)) if v.size > 1 else None, "mediana": float(np.median(v)),
            "minimo": float(v.min()), "maximo": float(v.max()), "n_pliegues": int(v.size)}


# --------------------------------------------------------------------------- pruebas estadísticas
def holm(pvals: dict) -> dict:
    items = sorted([(k, p) for k, p in pvals.items() if p is not None], key=lambda x: x[1])
    m, out, run = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    for k, p in pvals.items():
        out.setdefault(k, None)
    return out


def fold_tests(matrix: pd.DataFrame, higher_better: bool) -> dict:
    """``matrix``: filas = pliegues externos, columnas = modelos (NaN = no evaluable). Friedman global y Wilcoxon-Holm por pares."""
    complete = matrix.dropna()
    n, k = complete.shape
    out = {"n_pliegues_completos": int(n), "modelos": list(matrix.columns), "advertencia": FOLD_DEP,
           "excluidos": [int(i) for i in matrix.index.difference(complete.index)]}
    if k >= 3 and n >= 2:
        if (complete.nunique(axis=1) <= 1).all():
            out["friedman"] = {"estado": "no evaluable", "motivo": "todos los modelos empatan en todos los pliegues"}
        else:
            st, p = stats.friedmanchisquare(*[complete[c].to_numpy() for c in complete.columns])
            ranks = complete.rank(axis=1, ascending=not higher_better).mean()
            out["friedman"] = {"estadistico": float(st), "p": float(p), "rangos_medios": ranks.round(3).to_dict(),
                               "estado": "exploratorio" if n < 5 else "evaluado (potencia muy baja con n = 5)"}
    else:
        out["friedman"] = {"estado": "no evaluable", "motivo": f"requiere ≥ 3 modelos y ≥ 2 pliegues completos (hay {k} y {n})"}
    pairs, pv = [], {}
    cols = list(complete.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            a, b = cols[i], cols[j]
            d = (complete[a] - complete[b]).to_numpy()
            nz = d[d != 0]
            row = {"par": f"{a} vs {b}", "n_pares": int(len(d)), "n_no_empatados": int(len(nz)), "diferencia_mediana": float(np.median(d)) if len(d) else None,
                   "diferencia_media": float(np.mean(d)) if len(d) else None}
            if len(nz) == 0:
                row.update(estado="no evaluable", motivo="todas las diferencias son cero (empates)", p=None)
            elif len(d) < 2:
                row.update(estado="no evaluable", motivo="menos de 2 pares", p=None)
            else:
                res = stats.wilcoxon(complete[a], complete[b], zero_method="zsplit", alternative="two-sided")
                rk = stats.rankdata(np.abs(nz))
                wpos, wneg = rk[nz > 0].sum(), rk[nz < 0].sum()
                row.update(estado="exploratorio" if len(d) < 5 else "evaluado", p=float(res.pvalue), w=float(res.statistic),
                           rank_biserial=float((wpos - wneg) / rk.sum()))
            pv[row["par"]] = row["p"]
            pairs.append(row)
    adj = holm(pv)
    for r in pairs:
        r["p_holm"] = adj.get(r["par"])
    out["wilcoxon_holm"] = pairs
    out["metodo"] = ("Friedman (medidas repetidas por pliegue) y Wilcoxon signed-rank bilateral, empates por «zsplit», corrección de Holm; "
                     "tamaño del efecto: diferencia mediana y correlación rango-biserial pareada")
    return out


def diebold_mariano(loss_a: pd.Series, loss_b: pd.Series, horizon: int) -> dict:
    """DM sobre la serie de diferencias de pérdida por FECHA (media entre estaciones), varianza HAC Newey–West
    con L = max(h−1, ⌊n^{1/3}⌋) y corrección de Harvey–Leybourne–Newbold; t con n−1 g.l."""
    d = (loss_a - loss_b).dropna().sort_index().to_numpy()
    n = len(d)
    if n < 10:
        return {"estado": "no evaluable", "motivo": f"sólo {n} fechas pareadas"}
    L = int(max(horizon - 1, np.floor(n ** (1 / 3))))
    dc = d - d.mean()
    gamma = [float(np.dot(dc[k:], dc[:n - k]) / n) for k in range(L + 1)]
    var = gamma[0] + 2 * sum((1 - k / (L + 1)) * gamma[k] for k in range(1, L + 1))
    if var <= 0:
        return {"estado": "no evaluable", "motivo": "varianza HAC no positiva"}
    dm = d.mean() / np.sqrt(var / n)
    hln = np.sqrt((n + 1 - 2 * horizon + horizon * (horizon - 1) / n) / n)
    stat = float(dm * hln)
    p = float(2 * stats.t.sf(abs(stat), n - 1))
    return {"estado": "evaluado", "estadistico": stat, "p": p, "n_fechas": int(n), "rezagos_hac": L, "diferencia_media_perdida": float(d.mean()),
            "metodo": "Diebold–Mariano con Newey–West (Bartlett) y corrección HLN; pérdidas promediadas por fecha entre estaciones"}


def block_bootstrap_indices(n: int, block: int, rng: np.random.Generator) -> np.ndarray:
    """Bootstrap de bloques móviles: concatena bloques CONTIGUOS de longitud ``block`` hasta n."""
    starts = rng.integers(0, n - block + 1, size=int(np.ceil(n / block)))
    return np.concatenate([np.arange(s, s + block) for s in starts])[:n]


def block_bootstrap_ci(diff: pd.Series, horizon: int, n_boot: int = 2000, seed: int = 42) -> dict:
    d = diff.dropna().sort_index().to_numpy()
    n = len(d)
    if n < 10:
        return {"estado": "no evaluable", "motivo": f"sólo {n} fechas"}
    block = int(max(horizon, round(n ** (1 / 3))))
    rng = np.random.default_rng(seed)
    means = np.array([d[block_bootstrap_indices(n, block, rng)].mean() for _ in range(n_boot)])
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"estado": "evaluado", "media": float(d.mean()), "ic95": [float(lo), float(hi)], "longitud_bloque": block, "replicas": n_boot, "semilla": seed,
            "metodo": "bootstrap de bloques móviles sobre la serie de diferencias por fecha (no por fila)"}


def _loss_by_date(df: pd.DataFrame, col: str, task: str) -> pd.Series:
    if task == "regresion":
        loss = (df[col] - df["y"]) ** 2
    else:
        loss = (df[col] - df["y"]) ** 2                       # Brier por fila (sólo con probabilidades)
    return loss.groupby(df["fecha"]).mean()


# --------------------------------------------------------------------------- evaluación completa
def config_key(run_id: str, sha: str, models: list[str], cfg: dict) -> str:
    return hashlib.sha256(json.dumps({"run": run_id, "sha": sha, "m": sorted(models), "c": cfg}, sort_keys=True, default=str).encode()).hexdigest()


_CACHE: "OrderedDict[str, dict]" = OrderedDict()


def evaluate_cached(res: dict, **cfg) -> dict:
    """Caché determinista por run_id + SHA-256 + modelos + configuración (cambiar cualquiera invalida)."""
    key = config_key(res.get("run_id"), res.get("datos", {}).get("sha256"), list(res.get("modelos", {})), cfg)
    if key in _CACHE:
        _CACHE.move_to_end(key)
        return {**_CACHE[key], "cache": "reutilizada"}
    out = evaluate(res, **cfg)
    out["clave_cache"] = key
    _CACHE[key] = out
    while len(_CACHE) > 32:
        _CACHE.popitem(last=False)
    return {**out, "cache": "calculada"}


def evaluate(res: dict, threshold_mode: str = "registrado", threshold: float | None = None, positive: int = 1,
             average: str = "macro", summary: str = "pliegue", models: list[str] | None = None) -> dict:
    task = res["configuracion"]["task"]
    h = int(res["configuracion"].get("horizon") or 1)
    primary = res["configuracion"].get("primary_metric")
    df = tidy(res)
    models = [m for m in (models or list(res.get("modelos", {}))) if m in res.get("modelos", {})]
    integ = integrity(res, df)
    exploratory = threshold_mode != "registrado"
    out = {"run_id": res.get("run_id"), "tarea": task, "horizonte": h, "metrica_primaria": primary, "integridad": integ,
           "configuracion_fase2": {k: res["configuracion"].get(k) for k in ("task", "target", "horizon", "model", "trials", "seed", "primary_metric",
                                                                               "threshold_rule", "recall_min")},
           "configuracion_evaluacion": {"modo_umbral": threshold_mode, "umbral": threshold, "clase_positiva": positive, "promedio": average,
                                        "resumen": summary, "modelos": models},
           "sensibilidad_exploratoria": exploratory, "sintetico": bool(res.get("datos", {}).get("sintetico")), "datos": res.get("datos", {}),
           "advertencias": [NESTED_NOTE, SCOPE_NOTE] + (["Umbral modificado: análisis de SENSIBILIDAD EXPLORATORIA, no resultado preregistrado."] if exploratory else [])
           + (["Datos SINTÉTICOS: métricas y pruebas sólo demostrativas; no son evidencia sobre La Libertad."] if res.get("datos", {}).get("sintetico") else []),
           "por_pliegue": {}, "resumen": {}, "curvas": {}, "confusion": {}, "multiclase": None}
    for m in models:
        rows = []
        for f in res["modelos"][m]["pliegues"]:
            g = df[(df["modelo"] == m) & (df["pliegue"] == f["pliegue"])]
            ev = integ["evaluable"].get(f"{m}|{f['pliegue']}", {"evaluable": True, "motivo": ""})
            row = {"pliegue": f["pliegue"], "validacion": f"{f['validacion_desde']} – {f['validacion_hasta']}", "evaluable": ev["evaluable"],
                   "motivo": ev["motivo"], "mejor_valor_interno (Optuna, no externo)": f.get("mejor_valor_interno"),
                   "hiperparametros": f.get("mejores_parametros")}
            if task == "clasificacion":
                fm = fold_meta(res, m, f)
                thr = float(threshold) if exploratory and threshold is not None else f["umbral"]
                row.update(origen_umbral="sensibilidad (modificado después; exploratorio)" if exploratory else fm["origen_umbral"], tipo_puntaje=fm["tipo_puntaje"])
                bm = binary_metrics(g["y"], g["puntaje"], thr, fm["calibrada"], positive)
                row.update({k: v for k, v in bm.items() if k != "confusion"})
                out["confusion"].setdefault(m, {})[str(f["pliegue"])] = {**confusion((g["y"].astype(int) == positive).astype(int),
                                                                                    (g["puntaje"] >= thr).astype(int)), "umbral": thr}
                out["curvas"].setdefault(m, {})[str(f["pliegue"])] = curves(g["y"], g["puntaje"], positive)
                if g["persistencia"].notna().any():
                    row["roc_auc_persistencia"] = float(roc_auc_score(g["y"], g["persistencia"])) if g["y"].nunique() == 2 else None
            else:
                rm = regression_metrics(g["y"], g["prediccion"], g["persistencia"] if g["persistencia"].notna().any() else None,
                                        g["climatologia"] if g["climatologia"].notna().any() else None)
                if "rmse_persistencia" not in rm:          # ejecuciones antiguas: referencias agregadas guardadas por Fase 2 (mismo pliegue)
                    ref = f.get("referencias", {})
                    for name in ("persistencia", "climatologia"):
                        if name in ref:
                            rm[f"rmse_{name}"] = ref[name]["rmse"]
                            rm[f"skill_rmse_{name}"] = ref[name].get("skill_rmse")
                    rm["referencias_origen"] = "métricas agregadas guardadas en Fase 2 (sin predicciones por fila)"
                row.update(rm)
            rows.append(row)
        out["por_pliegue"][m] = rows
        keys = (["roc_auc", "average_precision", "pr_auc", "balanced_accuracy", "precision", "recall", "specificity", "f1", "accuracy", "brier", "log_loss"]
                if task == "clasificacion" else ["mae", "rmse", "sesgo", "mediana_error_abs", "r2", "nse", "kge", "skill_rmse_persistencia", "skill_rmse_climatologia"])
        out["resumen"][m] = {k: summarize([r.get(k) for r in rows if r["evaluable"]]) for k in keys}
    out["por_grupo"] = _groups(df[df["modelo"].isin(models)], task, summary)
    out["estadistica"] = _tests(res, df, models, task, h, primary)
    out["ranking"] = _ranking(out, models, task, primary)
    out["completitud"] = _completeness(out, integ, models)
    return out


def _groups(df: pd.DataFrame, task: str, mode: str) -> list[dict] | None:
    if mode not in ("estacion", "temporada") or df.empty:
        return None
    key = "estacion" if mode == "estacion" else df["fecha_objetivo"].dt.month if df["fecha_objetivo"].notna().any() else df["fecha"].dt.month
    rows = []
    for (m, gkey), g in df.groupby(["modelo", key]):
        r = {"modelo": m, "grupo": gkey, "n": int(len(g)), "pliegues": int(g["pliegue"].nunique())}
        if task == "regresion":
            e = g["prediccion"] - g["y"]
            r.update(mae=float(e.abs().mean()), sesgo=float(e.mean()))
        else:
            r.update(positivos=int(g["y"].sum()), roc_auc=float(roc_auc_score(g["y"], g["puntaje"])) if g["y"].nunique() == 2 else None)
        r["soporte_suficiente"] = r["n"] >= 30 and (task == "regresion" or (r.get("positivos", 0) >= 5))
        rows.append(r)
    return rows


def _tests(res, df, models, task, h, primary) -> dict:
    higher = task == "clasificacion"
    metric = primary if primary in ("roc_auc", "rmse") else ("roc_auc" if task == "clasificacion" else "rmse")
    mat = pd.DataFrame({m: {f["pliegue"]: f["metricas"].get(metric if metric != "pr_auc" else "pr_auc") for f in res["modelos"][m]["pliegues"]} for m in models})
    out = {"metrica": metric, "pliegues": fold_tests(mat, higher), "pronosticos": []}
    if df.empty:
        return out
    prob = {m: all(fold_meta(res, m, f)["calibrada"] or fold_meta(res, m, f)["tipo_puntaje"] == "probabilidad" for f in res["modelos"][m]["pliegues"]) for m in models}
    col = "prediccion" if task == "regresion" else "puntaje"
    pairs = [(a, b) for i, a in enumerate(models) for b in models[i + 1:]]
    for b_name in ("persistencia",):
        if df[b_name].notna().any() and task == "regresion":
            pairs += [(m, b_name) for m in models]
    pv = {}
    for a, b in pairs:
        if task == "clasificacion" and not (prob.get(a) and prob.get(b, False)):
            out["pronosticos"].append({"par": f"{a} vs {b}", "estado": "no evaluable", "motivo": "requiere probabilidades en ambos modelos (pérdida de Brier)"})
            continue
        da = df[df["modelo"] == a].set_index(["estacion", "fecha"])
        if b in models:
            db = df[df["modelo"] == b].set_index(["estacion", "fecha"])
            common = da.index.intersection(db.index)
            la = _loss_by_date(da.loc[common].reset_index(), col, task)
            lb = _loss_by_date(db.loc[common].reset_index(), col, task)
        else:
            sub = da.reset_index()
            la, lb = _loss_by_date(sub, col, task), _loss_by_date(sub, b, task)
        dm = diebold_mariano(la, lb, h)
        bb = block_bootstrap_ci(la - lb, h)
        row = {"par": f"{a} vs {b}", **dm, "bootstrap_bloques": bb, "perdida": "error cuadrático" if task == "regresion" else "Brier",
               "interpretacion_signo": "estadístico/diferencia negativa = el primero tiene menor pérdida"}
        pv[row["par"]] = dm.get("p")
        out["pronosticos"].append(row)
    adj = holm(pv)
    for r in out["pronosticos"]:
        r["p_holm"] = adj.get(r["par"])
    return out


def _ranking(out, models, task, primary) -> dict:
    metric = primary if primary in ("roc_auc", "pr_auc", "rmse") else ("roc_auc" if task == "clasificacion" else "rmse")
    key = "average_precision" if metric == "pr_auc" else metric
    rows = [{"modelo": m, f"{key}_media": out["resumen"][m].get(key, {}).get("media"), "pliegues": out["resumen"][m].get(key, {}).get("n_pliegues")}
            for m in models]
    rows = [r for r in rows if r[f"{key}_media"] is not None]
    rows.sort(key=lambda r: r[f"{key}_media"], reverse=task == "clasificacion")
    return {"tabla": rows, "estado": "EXPLORATORIO", "advertencia": SELECTION_WARNING, "metrica": key}


def _completeness(out, integ, models) -> list[dict]:
    rows = []
    for m in models:
        pl = out["por_pliegue"][m]
        rows.append({"modelo": m, "pliegues_guardados": len(pl), "pliegues_evaluables": sum(1 for r in pl if r["evaluable"]),
                     "no_evaluables": "; ".join(f"E{r['pliegue']}: {r['motivo']}" for r in pl if not r["evaluable"]) or "—",
                     "intervalos_de_prediccion": "no disponibles (la Fase 2 no los almacenó)"})
    return rows
