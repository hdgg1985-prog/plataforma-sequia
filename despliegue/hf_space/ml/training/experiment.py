"""Orquestador de experimentos CRISP-DM (fases 3–5).

Flujo: tabla de modelado → partición temporal (entrenamiento / prueba independiente)
→ Optuna con validación de origen móvil → CV con mejores hiperparámetros (OOF) →
híbridos → pruebas estadísticas → selección multicriterio (sólo con CV) →
evaluación final en prueba → robustez, sobreajuste, sensibilidad → explicabilidad
→ análisis de errores y transferencia entre estaciones → artefactos + MLflow.
"""
from __future__ import annotations

import hashlib
import json
import logging
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import optuna
import pandas as pd
from scipy import stats
from sklearn.base import clone

from ml.algorithms.individual import INDIVIDUAL, INTERPRETABILITY, LABELS, build, suggest_params
from ml.evaluation import metrics as M
from ml.evaluation.splits import RollingOriginSplit, temporal_holdout
from ml.evaluation.stats_tests import (block_bootstrap_ci, friedman_with_posthoc, mcnemar, pairwise_dm)
from ml.explainability import xai
from ml.hybrid_models.hybrid import build_hybrid, suggest_hybrid_params
from ml.preprocessing.features import FEATURES, modeling_table
from ml.preprocessing.spi import spi_category

log = logging.getLogger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore", category=UserWarning)
HYBRIDS = ["stacking", "voting"]
ALL_MODELS = INDIVIDUAL + HYBRIDS

DEFAULT_CONFIG = {
    "n_trials": 15, "cv_splits": 5, "seed": 42, "test_start": "2015-01-01",
    "selection_weights": {"principal": 0.40, "secundaria": 0.15, "estabilidad": 0.15,
                          "generalizacion": 0.10, "interpretabilidad": 0.10, "costo": 0.10},
    "loso": True, "nested_cv": False, "nested_trials": 5, "bootstrap": 300,
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (pd.Timestamp,)):
        return str(o.date())
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    return o


class Experiment:
    def __init__(self, obs: pd.DataFrame, task: str, horizon: int, out_dir: Path, config: dict | None = None,
                 progress=None, mlflow_uri: str | None = None, experiment_name: str = "sequia-la-libertad"):
        assert task in ("regresion", "clasificacion")
        self.obs, self.task, self.h = obs, task, horizon
        self.cfg = {**DEFAULT_CONFIG, **(config or {})}
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.progress = progress or (lambda f, m: log.info("%.0f%% %s", f * 100, m))
        self.mlflow_uri, self.mlflow_name = mlflow_uri, experiment_name
        self.seed = int(self.cfg["seed"])
        self.primary = M.primary_metric(task)
        self.hib = M.higher_is_better(self.primary)
        self.secondary = "mae" if task == "regresion" else "mcc"

    # ------------------------------------------------------------------ utilidades
    def _y(self, df):
        return df["y_spi3"].to_numpy(float) if self.task == "regresion" else df["y_drought"].to_numpy(int)

    def _out(self, model, X):
        return model.predict(X) if self.task == "regresion" else model.predict_proba(X)[:, 1]

    def _metrics(self, y, pred, df, threshold=0.5):
        if self.task == "regresion":
            return M.regression_metrics(y, pred, y_persist=df["spi3"].to_numpy(), y_clim=np.zeros(len(y)))
        return M.classification_metrics(y, pred, threshold)

    def _score(self, y, pred, df):
        return self._metrics(y, pred, df)[self.primary]

    def _baselines(self, train_fold: pd.DataFrame, df: pd.DataFrame) -> dict:
        if self.task == "regresion":
            return {"persistencia": df["spi3"].to_numpy(float), "climatologia": np.zeros(len(df))}
        resid_sd = float(np.nanstd(train_fold["y_spi3"] - train_fold["spi3"])) or 1.0
        p_persist = stats.norm.cdf((-1.0 - df["spi3"].to_numpy(float)) / resid_sd)
        base = train_fold.assign(m=train_fold["target_date"].dt.month).groupby(["station_code", "m"])["y_drought"].mean()
        key = list(zip(df["station_code"], df["target_date"].dt.month))
        p_clim = np.array([base.get(k, train_fold["y_drought"].mean()) for k in key], float)
        return {"persistencia": p_persist, "climatologia": p_clim}

    # ------------------------------------------------------------------ fases
    def prepare(self):
        self.progress(0.02, "Construyendo tabla de modelado (SPI, rezagos, ONI)")
        self.table, self.fb = modeling_table(self.obs, self.h, self.cfg["test_start"])
        self.train, self.test = temporal_holdout(self.table, self.cfg["test_start"], self.h)
        if len(self.train) < 200 or len(self.test) < 50:
            raise ValueError("Datos insuficientes para entrenamiento/prueba con el corte temporal configurado")
        self.Xtr, self.ytr = self.train[FEATURES], self._y(self.train)
        self.Xte, self.yte = self.test[FEATURES], self._y(self.test)
        self.cv = RollingOriginSplit(self.train["date"], n_splits=self.cfg["cv_splits"], gap=self.h)
        self.splits = list(self.cv.split())
        self.n_stations = self.train["station_code"].nunique()
        self.gap_rows = self.h * self.n_stations
        self.pos_weight = float((1 - self.ytr.mean()) / max(self.ytr.mean(), 1e-6)) if self.task == "clasificacion" else 1.0
        self.data_summary = {
            "filas_modelado": len(self.table), "filas_entrenamiento": len(self.train), "filas_prueba": len(self.test),
            "periodo_entrenamiento": [str(self.train["date"].min().date()), str(self.train["date"].max().date())],
            "periodo_prueba": [str(self.test["date"].min().date()), str(self.test["date"].max().date())],
            "estaciones": sorted(self.train["station_code"].unique().tolist()),
            "variables": FEATURES, "pliegues_cv": [
                {"entrenamiento": [str(self.train["date"].iloc[tr].min().date()), str(self.train["date"].iloc[tr].max().date())],
                 "validacion": [str(self.train["date"].iloc[va].min().date()), str(self.train["date"].iloc[va].max().date())],
                 "n_entrenamiento": int(len(tr)), "n_validacion": int(len(va))} for tr, va in self.splits],
            "prevalencia_sequia_entrenamiento": float(np.nanmean(self.train["y_drought"])),
            "prevalencia_sequia_prueba": float(np.nanmean(self.test["y_drought"])),
        }

    def _cv_individual(self, name: str, params: dict, trial=None):
        scores, oof = [], np.full(len(self.train), np.nan)
        for k, (tr, va) in enumerate(self.splits):
            m = build(name, self.task, params, self.seed, self.pos_weight).fit(self.Xtr.iloc[tr], self.ytr[tr])
            p = self._out(m, self.Xtr.iloc[va])
            oof[va] = p
            s = self._score(self.ytr[va], p, self.train.iloc[va])
            scores.append(s)
            if trial is not None:
                trial.report(float(np.mean(scores)), k)
                if trial.should_prune():
                    raise optuna.TrialPruned()
        return scores, oof

    def tune_individual(self, name: str) -> dict:
        direction = "maximize" if self.hib else "minimize"
        study = optuna.create_study(direction=direction, sampler=optuna.samplers.TPESampler(seed=self.seed),
                                    pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1))

        def objective(trial):
            params = suggest_params(trial, name, self.task)
            scores, _ = self._cv_individual(name, params, trial)
            return float(np.mean(scores))

        t0 = time.perf_counter()
        study.optimize(objective, n_trials=int(self.cfg["n_trials"]), show_progress_bar=False)
        trials = study.trials_dataframe(attrs=("number", "value", "params", "state", "duration"))
        trials["duration"] = trials["duration"].dt.total_seconds()
        trials.to_csv(self.out / f"optuna_{name}.csv", index=False)
        try:
            importance = {k: float(v) for k, v in optuna.importance.get_param_importances(study).items()}
        except Exception:  # noqa: BLE001 – requiere ≥2 ensayos completos
            importance = {}
        done = trials[trials["state"] == "COMPLETE"]["value"]
        return {"best_params": study.best_params, "best_value": float(study.best_value),
                "tuning_time_s": time.perf_counter() - t0, "n_trials": len(trials),
                "n_completos": int(len(done)), "n_podados": int((trials["state"] == "PRUNED").sum()),
                "sensibilidad": {"importancia_hiperparametros": importance,
                                 "rango_objetivo": [float(done.min()), float(done.max())] if len(done) else None,
                                 "desviacion_objetivo": float(done.std()) if len(done) > 1 else None}}

    def _tune_hybrid_on_oof(self, name: str, oof_mat: np.ndarray) -> dict:
        """Optimiza el hiperparámetro de combinación usando las predicciones OOF de los
        modelos base en orden temporal (meta-aprendizaje con bloques previos)."""
        from sklearn.linear_model import LogisticRegression, Ridge

        blocks = [va for _, va in self.splits]

        def objective(trial):
            p = suggest_hybrid_params(trial, name)
            sc = []
            for k in range(1, len(blocks)):
                prev = np.concatenate(blocks[:k])
                cur = blocks[k]
                Z, Zc, y, yc = oof_mat[prev], oof_mat[cur], self.ytr[prev], self.ytr[cur]
                if name == "stacking":
                    if self.task == "regresion":
                        pred = Ridge(alpha=p["meta_alpha"]).fit(Z, y).predict(Zc)
                    else:
                        pred = LogisticRegression(C=1 / p["meta_alpha"], class_weight="balanced", max_iter=1000).fit(Z, y).predict_proba(Zc)[:, 1]
                else:
                    loss = np.mean((Z - y[:, None]) ** 2, axis=0)
                    w = (1 / np.maximum(loss, 1e-9)) ** p["power"]
                    pred = Zc @ (w / w.sum())
                sc.append(self._score(yc, pred, self.train.iloc[cur]))
            return float(np.mean(sc))

        study = optuna.create_study(direction="maximize" if self.hib else "minimize",
                                    sampler=optuna.samplers.TPESampler(seed=self.seed))
        study.optimize(objective, n_trials=max(10, int(self.cfg["n_trials"])), show_progress_bar=False)
        trials = study.trials_dataframe(attrs=("number", "value", "params", "state"))
        trials.to_csv(self.out / f"optuna_{name}.csv", index=False)
        done = trials["value"]
        return {"best_params": study.best_params, "best_value": float(study.best_value), "n_trials": len(trials),
                "sensibilidad": {"rango_objetivo": [float(done.min()), float(done.max())],
                                 "desviacion_objetivo": float(done.std())}}

    def _bases(self):
        return {n: build(n, self.task, self.results[n]["tuning"]["best_params"], self.seed, self.pos_weight)
                for n in INDIVIDUAL}

    def _cv_hybrid(self, name: str, params: dict):
        scores, oof = [], np.full(len(self.train), np.nan)
        for tr, va in self.splits:
            m = build_hybrid(name, self.task, self._bases(), params, self.gap_rows, self.seed).fit(self.Xtr.iloc[tr], self.ytr[tr])
            p = self._out(m, self.Xtr.iloc[va])
            oof[va] = p
            scores.append(self._score(self.ytr[va], p, self.train.iloc[va]))
        return scores, oof

    def _fold_metrics(self, oof, threshold: float = 0.5):
        """Métricas por pliegue; en clasificación con el umbral operativo del modelo (no 0,5)."""
        out = []
        for tr, va in self.splits:
            out.append(self._metrics(self.ytr[va], oof[va], self.train.iloc[va], threshold))
        return out

    def _fit_final(self, name: str):
        t0 = time.perf_counter()
        if name in INDIVIDUAL:
            m = build(name, self.task, self.results[name]["tuning"]["best_params"], self.seed, self.pos_weight)
        else:
            m = build_hybrid(name, self.task, self._bases(), self.results[name]["tuning"]["best_params"], self.gap_rows, self.seed)
        m.fit(self.Xtr, self.ytr)
        train_time = time.perf_counter() - t0
        t1 = time.perf_counter()
        pred = self._out(m, self.Xte)
        infer_ms = (time.perf_counter() - t1) / len(self.Xte) * 1000
        return m, pred, train_time, infer_ms

    # ------------------------------------------------------------------ ejecución
    def run(self) -> dict:
        t_start = time.perf_counter()
        self.prepare()
        self.results: dict = {}
        val_idx = np.concatenate([va for _, va in self.splits])
        oof_df = pd.DataFrame({"date": self.train["date"], "station_code": self.train["station_code"],
                               "target_date": self.train["target_date"], "y": self.ytr, "spi3": self.train["spi3"]})

        # Referencias (persistencia y climatología) sobre los mismos pliegues
        base_oof = {k: np.full(len(self.train), np.nan) for k in ("persistencia", "climatologia")}
        for tr, va in self.splits:
            b = self._baselines(self.train.iloc[tr], self.train.iloc[va])
            for k in base_oof:
                base_oof[k][va] = b[k]
        test_base = self._baselines(self.train, self.test)

        steps = len(ALL_MODELS) + 4
        for i, name in enumerate(INDIVIDUAL):
            self.progress(0.05 + 0.6 * i / steps, f"Optimizando {LABELS[name]} con Optuna ({self.cfg['n_trials']} ensayos)")
            tuning = self.tune_individual(name)
            scores, oof = self._cv_individual(name, tuning["best_params"])
            self.results[name] = {"tuning": tuning, "cv_scores": scores, "oof": oof}
            oof_df[name] = oof

        oof_mat = np.column_stack([oof_df[n].to_numpy() for n in INDIVIDUAL])
        for j, name in enumerate(HYBRIDS):
            self.progress(0.05 + 0.6 * (3 + j) / steps, f"Ajustando {LABELS[name]}")
            tuning = self._tune_hybrid_on_oof(name, oof_mat)
            self.results[name] = {"tuning": tuning}
            scores, oof = self._cv_hybrid(name, tuning["best_params"])
            self.results[name].update({"cv_scores": scores, "oof": oof})
            oof_df[name] = oof

        for k, v in base_oof.items():
            oof_df[k] = v
        oof_val = oof_df.iloc[val_idx].reset_index(drop=True)
        oof_val.to_csv(self.out / "oof_predicciones.csv", index=False)

        # Umbral operativo (clasificación) a partir de OOF
        self.progress(0.70, "Calculando métricas de validación cruzada e intervalos")
        for name in ALL_MODELS:
            r = self.results[name]
            yv = oof_val["y"].to_numpy()
            pv = oof_val[name].to_numpy()
            r["umbral"] = M.best_threshold(yv, pv) if self.task == "clasificacion" else None
            thr = r["umbral"] or 0.5
            r["cv_metricas"] = self._metrics(yv, pv, oof_val.assign(spi3=oof_val["spi3"]), thr)
            folds = self._fold_metrics(self.results[name]["oof"], thr)
            r["cv_por_pliegue"] = folds
            r["cv_media"] = float(np.mean(r["cv_scores"]))
            r["cv_desv"] = float(np.std(r["cv_scores"], ddof=1))
            r["cv_coef_variacion"] = float(r["cv_desv"] / abs(r["cv_media"])) if r["cv_media"] else np.nan
            if self.task == "regresion":
                r["residuos_oof"] = (pv - yv)
        baselines_cv = {k: self._metrics(oof_val["y"].to_numpy(), oof_val[k].to_numpy(), oof_val) for k in base_oof}

        # Pruebas estadísticas sobre CV (las que guían la selección)
        self.progress(0.74, "Pruebas estadísticas (Friedman, Wilcoxon-Holm, Diebold–Mariano, McNemar)")
        tests = {
            "friedman": friedman_with_posthoc({n: self.results[n]["cv_scores"] for n in ALL_MODELS}, self.hib),
            "diebold_mariano_cv": pairwise_dm(oof_val, ALL_MODELS + ["persistencia"], self.h, self.task),
        }
        if self.task == "clasificacion":
            mc = {}
            from itertools import combinations
            for a, b in combinations(ALL_MODELS, 2):
                ya = (oof_val[a] >= self.results[a]["umbral"]).astype(int)
                yb = (oof_val[b] >= self.results[b]["umbral"]).astype(int)
                mc[f"{a} vs {b}"] = mcnemar(oof_val["y"], ya, yb)
            from ml.evaluation.stats_tests import holm
            adj = holm({k: v["p_valor"] for k, v in mc.items()})
            for k in mc:
                mc[k]["p_ajustado_holm"] = adj[k]
            tests["mcnemar_cv"] = mc

        # Ajuste final y prueba independiente
        test_df = pd.DataFrame({"date": self.test["date"], "station_code": self.test["station_code"],
                                "target_date": self.test["target_date"], "y": self.yte, "spi3": self.test["spi3"]})
        for k, v in test_base.items():
            test_df[k] = v
        fitted = {}
        for i, name in enumerate(ALL_MODELS):
            self.progress(0.76 + 0.08 * i / len(ALL_MODELS), f"Entrenamiento final de {LABELS[name]}")
            m, pred, tt, ims = self._fit_final(name)
            fitted[name] = m
            test_df[name] = pred
            r = self.results[name]
            r["train_time_s"], r["infer_ms_por_registro"] = tt, ims
            r["entrenamiento_metricas"] = self._metrics(self.ytr, self._out(m, self.Xtr), self.train, r["umbral"] or 0.5)
            if hasattr(m, "meta_weights"):
                r["pesos_combinacion"] = m.meta_weights
        test_df.to_csv(self.out / "prueba_predicciones.csv", index=False)

        # Selección multicriterio con información de CV únicamente
        self.progress(0.85, "Selección del modelo ganador")
        selection = self.select(tests)
        winner = selection["ganador"]

        # Métricas de prueba con IC bootstrap de bloques
        self.progress(0.87, "Evaluación final en prueba independiente con IC bootstrap")
        for name in ALL_MODELS + ["persistencia", "climatologia"]:
            thr = self.results[name]["umbral"] if name in self.results else 0.5
            thr = thr or 0.5
            met = self._metrics(test_df["y"].to_numpy(), test_df[name].to_numpy(), test_df, thr)
            key = self.primary

            def fn(s, name=name, thr=thr, key=key):
                return self._metrics(s["y"].to_numpy(), s[name].to_numpy(), s, thr)[key]

            ci = block_bootstrap_ci(fn, test_df, n_boot=int(self.cfg["bootstrap"]), seed=self.seed)
            if name in self.results:
                self.results[name]["prueba_metricas"] = met
                self.results[name]["prueba_ic95"] = {key: ci}
            else:
                baselines_cv[name + "_prueba"] = met
                baselines_cv[name + "_prueba_ic95"] = {key: ci}
        tests["diebold_mariano_prueba"] = pairwise_dm(test_df, ALL_MODELS + ["persistencia"], self.h, self.task)

        # Robustez (perturbaciones gaussianas en variables meteorológicas continuas)
        self.progress(0.90, "Análisis de robustez y sobreajuste")
        robust = self.robustness(fitted, test_df)
        overfit = {n: {"entrenamiento": self.results[n]["entrenamiento_metricas"][self.primary],
                       "cv": self.results[n]["cv_media"],
                       "prueba": self.results[n]["prueba_metricas"][self.primary]} for n in ALL_MODELS}

        # Explicabilidad del ganador (+ importancia global de los modelos de árboles)
        self.progress(0.92, "Explicabilidad (SHAP, LIME, estabilidad)")
        explain = self.explain(fitted, winner)

        # Errores y transferencia entre estaciones
        self.progress(0.95, "Análisis de errores y transferencia entre estaciones")
        errors = self.error_analysis(test_df, winner)
        loso = self.leave_one_station_out(winner) if self.cfg.get("loso") else None
        nested = self.nested_cv() if self.cfg.get("nested_cv") else None

        conformal = None
        if self.task == "regresion":
            res = np.abs(self.results[winner]["residuos_oof"])
            conformal = {"q80": float(np.quantile(res, 0.8)), "q95": float(np.quantile(res, 0.95)),
                         "metodo": "Conformal dividido con residuos absolutos OOF de origen móvil"}
            cover80 = float(np.mean(np.abs(test_df[winner] - test_df["y"]) <= conformal["q80"]))
            cover95 = float(np.mean(np.abs(test_df[winner] - test_df["y"]) <= conformal["q95"]))
            conformal["cobertura_prueba_80"] = cover80
            conformal["cobertura_prueba_95"] = cover95

        # Persistencia de artefactos
        self.progress(0.97, "Guardando artefactos y registrando en MLflow")
        bg = self.Xtr.sample(min(200, len(self.Xtr)), random_state=self.seed)
        ref_stats = {f: {"q": np.nanquantile(self.Xtr[f], np.linspace(0, 1, 11)).tolist(),
                         "media": float(np.nanmean(self.Xtr[f])), "sd": float(np.nanstd(self.Xtr[f]))} for f in FEATURES}
        artifacts = {}
        for name in ALL_MODELS:
            bundle = {"model": fitted[name], "algorithm": name, "task": self.task, "horizon": self.h,
                      "features": FEATURES, "feature_builder": self.fb, "threshold": self.results[name]["umbral"],
                      "conformal": conformal if name == winner else self._conformal(name), "background": bg,
                      "train_sample": self.Xtr.sample(min(1000, len(self.Xtr)), random_state=self.seed),
                      "reference_stats": ref_stats, "cv_primary": self.results[name]["cv_media"],
                      "cv_mae": self.results[name]["cv_metricas"].get("mae"), "primary": self.primary,
                      "test_start": self.cfg["test_start"]}
            p = self.out / f"modelo_{name}.joblib"
            joblib.dump(bundle, p, compress=1)
            artifacts[name] = {"ruta": str(p), "sha256": _sha256(p)}

        summary = {
            "tarea": self.task, "horizonte_meses": self.h, "metrica_principal": self.primary,
            "metrica_secundaria": self.secondary, "configuracion": self.cfg, "datos": self.data_summary,
            "modelos": {n: {k: v for k, v in self.results[n].items() if k not in ("oof", "residuos_oof")} for n in ALL_MODELS},
            "referencias": baselines_cv, "pruebas_estadisticas": tests, "seleccion": selection,
            "robustez": robust, "sobreajuste": overfit, "explicabilidad": explain, "errores": errors,
            "transferencia_loso": loso, "cv_anidada": nested, "intervalos_conformales": conformal,
            "artefactos": artifacts, "duracion_total_s": time.perf_counter() - t_start,
            "etiquetas": LABELS,
        }
        summary = _jsonable(summary)
        (self.out / "resultados.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
        summary["mlflow"] = self.log_mlflow(summary)
        (self.out / "resultados.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
        self.progress(1.0, f"Experimento finalizado. Ganador: {LABELS[winner]}")
        return summary

    def _conformal(self, name):
        if self.task != "regresion":
            return None
        res = np.abs(self.results[name]["residuos_oof"])
        return {"q80": float(np.quantile(res, 0.8)), "q95": float(np.quantile(res, 0.95)),
                "metodo": "Conformal dividido con residuos absolutos OOF de origen móvil"}

    # ------------------------------------------------------------------ selección
    def select(self, tests: dict) -> dict:
        w = self.cfg["selection_weights"]
        names = ALL_MODELS
        # Estimador de CV = media por pliegue (el mismo que optimiza Optuna); las métricas OOF
        # agregadas se informan pero no deciden, porque mezclan periodos con calibración distinta.
        prim = np.array([self.results[n]["cv_media"] for n in names], float)
        sec = np.array([np.nanmean([f[self.secondary] for f in self.results[n]["cv_por_pliegue"]]) for n in names], float)
        stab = np.array([self.results[n]["cv_desv"] for n in names], float)
        gen = np.array([abs(self.results[n]["entrenamiento_metricas"][self.primary] - self.results[n]["cv_media"]) for n in names])
        interp = np.array([INTERPRETABILITY[n] for n in names])
        cost = np.array([self.results[n]["infer_ms_por_registro"] + self.results[n]["train_time_s"] / 1000 for n in names])

        def norm(v, higher):
            if np.allclose(v.max(), v.min()):
                return np.ones_like(v)
            z = (v - v.min()) / (v.max() - v.min())
            return z if higher else 1 - z

        score = (w["principal"] * norm(prim, self.hib) + w["secundaria"] * norm(sec, M.higher_is_better(self.secondary))
                 + w["estabilidad"] * norm(stab, False) + w["generalizacion"] * norm(gen, False)
                 + w["interpretabilidad"] * interp + w["costo"] * norm(cost, False))
        order = list(np.argsort(-score))
        best = names[order[0]]
        # Parsimonia: si el mejor por puntaje no difiere significativamente (DM-Holm, CV) de
        # otro modelo más interpretable con puntaje cercano (≤ 0.05), se prefiere el más simple.
        dm = tests["diebold_mariano_cv"]
        notes = []
        for j in order[1:]:
            cand = names[j]
            key = f"{best} vs {cand}" if f"{best} vs {cand}" in dm else f"{cand} vs {best}"
            p_adj = dm.get(key, {}).get("p_ajustado_holm", 0.0)
            if score[order[0]] - score[j] <= 0.05 and p_adj >= 0.05 and INTERPRETABILITY[cand] > INTERPRETABILITY[best]:
                notes.append(f"{LABELS[cand]} no difiere significativamente de {LABELS[best]} (p Holm = {p_adj:.3f}) "
                             f"y es más interpretable: se aplica el criterio de parsimonia.")
                best = cand
                break
        sig_vs_persist = dm.get(f"{best} vs persistencia", {})
        criteria = []
        for i, n in enumerate(names):
            criteria.append({"modelo": n, "etiqueta": LABELS[n], "principal_cv": float(prim[i]), "secundaria_cv": float(sec[i]),
                             "desv_cv": float(stab[i]), "brecha_entrenamiento_cv": float(gen[i]),
                             "interpretabilidad": float(interp[i]), "costo_ms": float(cost[i]), "puntaje": float(score[i])})
        return {"ganador": best, "etiqueta_ganador": LABELS[best], "criterios": criteria, "pesos": w,
                "notas": notes, "dm_ganador_vs_persistencia": sig_vs_persist,
                "regla": ("Puntaje multicriterio calculado SOLO con validación cruzada temporal; el conjunto de "
                          "prueba no interviene en la selección ni en la optimización.")}

    # ------------------------------------------------------------------ análisis
    def robustness(self, fitted: dict, test_df: pd.DataFrame) -> dict:
        rng = np.random.default_rng(self.seed)
        cont = [f for f in FEATURES if f not in ("month_sin", "month_cos", "tmonth_sin", "tmonth_cos",
                                                  "latitude", "longitude", "elevation_m", "is_sierra")]
        sd = self.Xtr[cont].std()
        out = {}
        for level in (0.05, 0.10, 0.20):
            Xp = self.Xte.copy()
            Xp[cont] = Xp[cont] + rng.normal(0, 1, size=(len(Xp), len(cont))) * (sd.to_numpy() * level)
            out[f"ruido_{int(level * 100)}pct_sd"] = {
                n: self._metrics(self.yte, self._out(fitted[n], Xp), self.test, self.results[n]["umbral"] or 0.5)[self.primary]
                for n in ALL_MODELS}
        Xm = self.Xte.copy()
        Xm[["oni", "oni_lag1", "oni_lag3", "oni_delta3"]] = np.nan
        out["sin_oni_imputado"] = {n: self._metrics(self.yte, self._out(fitted[n], Xm), self.test,
                                                   self.results[n]["umbral"] or 0.5)[self.primary] for n in ALL_MODELS}
        out["base_sin_perturbar"] = {n: self.results[n]["prueba_metricas"][self.primary] for n in ALL_MODELS}
        return out

    def explain(self, fitted: dict, winner: str) -> dict:
        out = {"ganador": winner, "advertencia": ("Las explicaciones describen asociaciones aprendidas por el modelo "
                                                 "(contribución predictiva), no relaciones causales.")}
        g = xai.global_shap(fitted[winner], winner, self.task, self.Xte, self.Xtr, seed=self.seed)
        out["shap_global"] = {k: v for k, v in g.items() if not k.startswith("_")}
        out["estabilidad_shap"] = xai.shap_stability(g["_sv"], list(self.Xte.columns), seed=self.seed)
        sub = np.random.default_rng(self.seed).choice(len(self.Xte), min(600, len(self.Xte)), replace=False)
        out["permutacion"] = xai.permutation_global(fitted[winner], self.task, self.Xte.iloc[sub], self.yte[sub],
                                                    seed=self.seed)[:15]
        for n in ("random_forest", "xgboost"):
            if n != winner:
                gi = xai.global_shap(fitted[n], n, self.task, self.Xte, self.Xtr, max_rows=200, seed=self.seed)
                out[f"shap_global_{n}"] = gi["importancia"][:15]
        # Ejemplo local: el mes de prueba con SPI-3 observado más bajo
        idx = int(np.argmin(self.test["y_spi3"].to_numpy()))
        row = self.Xte.iloc[[idx]]
        loc = xai.local_shap(fitted[winner], self.task, row, self.Xtr, seed=self.seed)
        lime_res = xai.local_lime(fitted[winner], self.task, row, self.Xtr, seed=self.seed)
        lime_res2 = xai.local_lime(fitted[winner], self.task, row, self.Xtr, seed=self.seed + 1)
        top_a = {r["regla"].split(" ")[0] for r in lime_res["reglas"][:5]}
        top_b = {r["regla"].split(" ")[0] for r in lime_res2["reglas"][:5]}
        out["ejemplo_local"] = {"estacion": self.test["station_code"].iloc[idx], "fecha": str(self.test["date"].iloc[idx].date()),
                                "observado_spi3": float(self.test["y_spi3"].iloc[idx]), "shap": loc, "lime": lime_res,
                                "estabilidad_lime_jaccard_top5": len(top_a & top_b) / max(1, len(top_a | top_b))}
        return out

    def error_analysis(self, test_df: pd.DataFrame, winner: str) -> dict:
        d = test_df.copy()
        thr = self.results[winner]["umbral"] or 0.5
        out = {}
        if self.task == "regresion":
            d["error"] = d[winner] - d["y"]
            d["abs_error"] = d["error"].abs()
            d["categoria_obs"] = d["y"].map(spi_category)
            out["por_estacion"] = d.groupby("station_code").apply(
                lambda g: pd.Series({"mae": g["abs_error"].mean(), "rmse": np.sqrt((g["error"] ** 2).mean()), "sesgo": g["error"].mean(),
                                     "rmse_persistencia": np.sqrt(((g["persistencia"] - g["y"]) ** 2).mean()), "n": len(g)}),
                include_groups=False).reset_index().to_dict("records")
            out["por_mes_objetivo"] = d.assign(mes=d["target_date"].dt.month).groupby("mes").apply(
                lambda g: pd.Series({"mae": g["abs_error"].mean(), "sesgo": g["error"].mean(), "n": len(g)}),
                include_groups=False).reset_index().to_dict("records")
            out["por_categoria"] = d.groupby("categoria_obs").apply(
                lambda g: pd.Series({"mae": g["abs_error"].mean(), "sesgo": g["error"].mean(), "n": len(g)}),
                include_groups=False).reset_index().to_dict("records")
            top = d.nlargest(10, "abs_error")
        else:
            d["pred"] = (d[winner] >= thr).astype(int)
            d["acierto"] = (d["pred"] == d["y"]).astype(int)
            out["por_estacion"] = d.groupby("station_code").apply(
                lambda g: pd.Series({"exactitud": g["acierto"].mean(), "recall": g.loc[g["y"] == 1, "pred"].mean() if (g["y"] == 1).any() else np.nan,
                                     "falsas_alarmas": int(((g["pred"] == 1) & (g["y"] == 0)).sum()),
                                     "sequias_no_detectadas": int(((g["pred"] == 0) & (g["y"] == 1)).sum()), "n": len(g)}),
                include_groups=False).reset_index().to_dict("records")
            out["por_mes_objetivo"] = d.assign(mes=d["target_date"].dt.month).groupby("mes").apply(
                lambda g: pd.Series({"exactitud": g["acierto"].mean(), "n": len(g), "eventos": int(g["y"].sum())}),
                include_groups=False).reset_index().to_dict("records")
            d["abs_error"] = (d[winner] - d["y"]).abs()
            top = d.nlargest(10, "abs_error")
        out["mayores_errores"] = [{"estacion": r.station_code, "fecha": str(r.date.date()), "objetivo": str(r.target_date.date()),
                                   "observado": float(r.y), "predicho": float(getattr(r, winner))} for r in top.itertuples()]
        return out

    def leave_one_station_out(self, winner: str) -> list[dict]:
        out = []
        params = self.results[winner]["tuning"]["best_params"]
        for st in sorted(self.train["station_code"].unique()):
            tr = self.train[self.train["station_code"] != st]
            te = self.test[self.test["station_code"] == st]
            if len(te) < 12:
                continue
            self.progress(0.95, f"Transferencia: entrenando sin la estación {st}")
            ytr = self._y(tr)
            if winner in INDIVIDUAL:
                m = build(winner, self.task, params, self.seed, self.pos_weight)
            else:
                m = build_hybrid(winner, self.task, self._bases(), params, self.h * (self.n_stations - 1), self.seed)
            m.fit(tr[FEATURES], ytr)
            p = self._out(m, te[FEATURES])
            met = self._metrics(self._y(te), p, te, self.results[winner]["umbral"] or 0.5)
            out.append({"estacion_excluida": st, self.primary: met[self.primary], self.secondary: met[self.secondary],
                        "n_prueba": int(len(te))})
        return out

    def nested_cv(self) -> dict:
        """CV anidada (externa: origen móvil sobre entrenamiento; interna: Optuna con
        origen móvil sobre la porción de entrenamiento externa). Estima el sesgo optimista
        de la sintonización."""
        out = {}
        for name in INDIVIDUAL:
            outer = []
            for tr, va in self.splits[-3:]:
                sub = self.train.iloc[tr].reset_index(drop=True)
                inner = list(RollingOriginSplit(sub["date"], n_splits=3, gap=self.h).split())
                Xs, ys = sub[FEATURES], self._y(sub)

                def obj(trial, Xs=Xs, ys=ys, inner=inner, sub=sub):
                    p = suggest_params(trial, name, self.task)
                    sc = []
                    for itr, iva in inner:
                        m = build(name, self.task, p, self.seed, self.pos_weight).fit(Xs.iloc[itr], ys[itr])
                        sc.append(self._score(ys[iva], self._out(m, Xs.iloc[iva]), sub.iloc[iva]))
                    return float(np.mean(sc))

                st = optuna.create_study(direction="maximize" if self.hib else "minimize",
                                         sampler=optuna.samplers.TPESampler(seed=self.seed))
                st.optimize(obj, n_trials=int(self.cfg["nested_trials"]))
                m = build(name, self.task, st.best_params, self.seed, self.pos_weight).fit(Xs, ys)
                outer.append(self._score(self.ytr[va], self._out(m, self.Xtr.iloc[va]), self.train.iloc[va]))
            out[name] = {"externa": outer, "media": float(np.mean(outer)),
                         "cv_no_anidada_mismos_pliegues": float(np.mean(self.results[name]["cv_scores"][-3:]))}
        return out

    def log_mlflow(self, summary: dict) -> dict:
        if not self.mlflow_uri:
            return {"estado": "deshabilitado"}
        try:
            import os
            os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
            import mlflow
            mlflow.set_tracking_uri(self.mlflow_uri)
            mlflow.set_experiment(self.mlflow_name)
            runs = {}
            for name in ALL_MODELS:
                with mlflow.start_run(run_name=f"{name}-{self.task}-h{self.h}") as run:
                    mlflow.set_tags({"tarea": self.task, "horizonte": self.h, "familia": "hibrido" if name in HYBRIDS else "individual",
                                     "ganador": str(name == summary["seleccion"]["ganador"])})
                    mlflow.log_params({f"hp_{k}": v for k, v in summary["modelos"][name]["tuning"]["best_params"].items()})
                    mlflow.log_params({"n_trials": self.cfg["n_trials"], "cv_splits": self.cfg["cv_splits"], "seed": self.seed,
                                       "test_start": self.cfg["test_start"]})
                    for split in ("cv_metricas", "prueba_metricas"):
                        for k, v in summary["modelos"][name][split].items():
                            if isinstance(v, (int, float)) and v is not None:
                                mlflow.log_metric(f"{split.split('_')[0]}_{k}", float(v))
                    mlflow.log_metric("train_time_s", summary["modelos"][name]["train_time_s"])
                    mlflow.log_artifact(str(self.out / f"optuna_{name}.csv"))
                    runs[name] = run.info.run_id
            return {"estado": "registrado", "uri": self.mlflow_uri, "runs": runs}
        except Exception as e:  # noqa: BLE001 – MLflow es auxiliar: no debe abortar el experimento
            log.exception("MLflow no disponible")
            return {"estado": "error", "detalle": str(e)}
