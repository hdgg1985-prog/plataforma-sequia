"""Pruebas obligatorias del entrenamiento anidado 5 × 3 (datos pequeños y deterministas; sin base de datos)."""
from __future__ import annotations

import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml.nested import data as D
from ml.nested import engine as E
from ml.nested import models as M
from ml.nested import splits as S
from ml.nested.models import make


@pytest.fixture(scope="module")
def obs():
    return D.synthetic_hydro(seed=7, years=8, stations=("QA", "QB"))


@pytest.fixture(scope="module")
def reg(obs):
    return D.build("caudal", obs, "regresion", 2, is_synthetic=True)


@pytest.fixture(scope="module")
def cls(obs):
    return D.build("caudal", obs, "clasificacion", 1, is_synthetic=True)


class Spy:
    """Envuelve un candidato real y registra qué filas (índice original) usa en cada ajuste y predicción."""
    log: list = []

    def __init__(self, inner):
        self.c = inner
        self.calibrated, self.has_proba = inner.calibrated, inner.has_proba

    def fit(self, X, y, meta=None):
        Spy.log.append(("fit", frozenset(X.index)))
        self.c.fit(X, y, meta)
        self.calibrated, self.has_proba = self.c.calibrated, self.c.has_proba
        return self

    def score(self, X):
        Spy.log.append(("score", frozenset(X.index)))
        return self.c.score(X)

    def predict(self, X):
        Spy.log.append(("score", frozenset(X.index)))
        return self.c.predict(X)

    def intrinsic_importance(self):
        return self.c.intrinsic_importance()


def spy_factory(*a, **k):
    return Spy(make(*a, **k))


def _run(tab, plan, models, **kw):
    Spy.log = []
    ev = []

    def emit(e):
        ev.append(e)
        if "externo" in e:
            Spy.log.append(("ev", e.get("modelo"), e["externo"], e.get("etapa")))
    res = E.run_nested(tab, plan, models, trials=1, seed=1, primary_metric="rmse" if tab.task == "regresion" else "roc_auc",
                       emit=emit, permutation=False, model_factory=spy_factory, **kw)
    return res, ev


# 1 ------------------------------------------------------------------------------------------
def test_exactly_5_outer_and_3_inner(reg):
    tab, plan = reg
    assert len(plan["outer"]) == 5
    assert all(len(plan["inner"][s.fold]) == 3 for s in plan["outer"])


# 2 y 3 --------------------------------------------------------------------------------------
def test_chronology_purge_and_no_target_overlap(reg):
    tab, plan = reg
    meta = tab.meta
    h = pd.DateOffset(weeks=tab.horizon)
    prev_end, prev_train = None, 0
    for s in plan["outer"]:
        tr, va = meta.iloc[s.train_idx], meta.iloc[s.val_idx]
        assert tr["target_date"].max() < s.val_start                      # objetivo de entrenamiento antes de validar
        assert tr["date"].max() <= s.val_start - h                         # purga ≥ horizonte
        assert va["date"].min() == s.val_start and va["date"].max() == s.val_end
        assert not set(tr["target_date"]) & set(pd.date_range(s.val_start, s.val_end, freq="D"))
        assert prev_end is None or s.val_start > prev_end                  # ventanas futuras, sin solaparse
        assert len(s.train_idx) > prev_train                               # entrenamiento expansivo
        assert set(va["station_code"]) == set(meta["station_code"])        # frontera común a todas las estaciones
        prev_end, prev_train = s.val_end, len(s.train_idx)
        for i in plan["inner"][s.fold]:
            itr, iva = tr.iloc[i.train_idx], tr.iloc[i.val_idx]
            assert itr["target_date"].max() < i.val_start and itr["date"].max() <= i.val_start - h
            assert iva["date"].max() < s.val_start                         # lo interno nunca toca outer_val


# 4, 6 y 7 -----------------------------------------------------------------------------------
def test_optuna_never_touches_outer_val_same_partitions_and_five_summaries(reg):
    tab, plan = reg
    res, ev = _run(tab, plan, ["ridge", "random_forest"])
    vals = {s.fold: frozenset(tab.meta.index[s.val_idx]) for s in plan["outer"]}
    cur = None
    per = {}
    for item in Spy.log:
        if item[0] == "ev":
            cur = (item[1], item[2])
            continue
        per.setdefault(cur, []).append(item)
    final_eval = {}
    for (m, k), calls in per.items():
        touching = [c for c in calls if c[1] & vals[k]]
        assert all(c[0] == "score" for c in touching), "outer_val usado para ajustar"
        assert len(touching) == 1, f"{m} pliegue {k}: outer_val evaluado {len(touching)} veces"
        assert touching[0] == [c for c in calls if c[0] == "score"][-1]    # es la última predicción del pliegue
        final_eval[(m, k)] = touching[0][1]
    for k in vals:                                                          # mismas particiones para todos los candidatos
        assert final_eval[("ridge", k)] == final_eval[("random_forest", k)] == vals[k]
    for m in ("ridge", "random_forest"):
        rec = res["modelos"][m]
        assert rec["estado"] == "completado" and len(rec["pliegues"]) == 5 and rec["resumen"]["pliegues_completados"] == 5
        assert {f["pliegue"] for f in rec["pliegues"]} == {1, 2, 3, 4, 5}
        assert all(len(f["ensayos"]) == 1 and len(f["ensayos"][0]["valores_internos"]) == 3 for f in rec["pliegues"])


# 5 ------------------------------------------------------------------------------------------
def test_transformers_fit_only_on_training_fold(reg):
    tab, plan = reg
    s = plan["outer"][0]
    X = tab.X.copy()
    X.iloc[s.val_idx[:20], 0] = np.nan
    Xtr = X.iloc[s.train_idx]
    c = make("ridge", "regresion", {"alpha": 1.0, "fit_intercept": True}, 0).fit(Xtr, tab.y.iloc[s.train_idx])
    imp, sc = c.model_["imputer"], c.model_["scaler"]
    assert np.allclose(imp.statistics_, np.nanmedian(Xtr.to_numpy(), axis=0))
    assert np.allclose(sc.mean_, np.nanmean(imp.transform(Xtr), axis=0))
    assert not np.allclose(sc.mean_, np.nanmean(tab.X.to_numpy(), axis=0))


# 8 ------------------------------------------------------------------------------------------
def test_missing_classes_block_without_inventing_auc(cls):
    tab, plan = cls
    y = tab.y.copy()
    y.iloc[plan["outer"][2].val_idx] = 0                                    # ventana externa 3 sin eventos
    bad = D.NestedTable(**{**tab.__dict__, "y": y})
    with pytest.raises(E.NotEvaluableRun) as e:
        E.run_nested(bad, plan, ["logreg"], trials=1, seed=1, primary_metric="roc_auc")
    assert any("Pliegue externo 3" in p for p in e.value.problems)
    assert len(plan["outer"]) == 5                                          # no se reduce el número de pliegues


# 9 ------------------------------------------------------------------------------------------
def test_regression_units_and_persistence_without_lookahead(obs, reg):
    tab, _ = reg
    assert tab.unit == "m³/s" and tab.target == "caudal_m3s"
    q = obs.set_index(["station_code", "date"])["caudal_m3s"]
    sample = tab.meta.sample(50, random_state=0)
    for i, r in sample.iterrows():
        assert tab.persistence[i] == pytest.approx(q[(r["station_code"], r["date"])])          # valor en la emisión
        assert tab.y[i] == pytest.approx(q[(r["station_code"], r["target_date"])])             # objetivo en t+h, m³/s
        assert r["target_date"] == r["date"] + pd.DateOffset(weeks=tab.horizon)
    p = {"n_estimators": 100, "num_leaves": 7, "learning_rate": 0.1, "min_child_samples": 5, "subsample": 1.0, "colsample_bytree": 1.0, "reg_lambda": 1.0}
    h = make("hibrido_persistencia_lgbm", "regresion", p, 0, persist_feature="q_t").fit(tab.X, tab.y)
    X2 = tab.X.head(30).copy()
    base = h.predict(X2)
    resid = h.model_.predict(X2)
    assert np.allclose(base, X2["q_t"].to_numpy() + resid)                  # ŷ = persistencia(t) + residuo


# 10 -----------------------------------------------------------------------------------------
def test_stacking_uses_chronological_purged_oof(cls):
    tab, plan = cls
    s = plan["outer"][1]
    meta = tab.meta.iloc[s.train_idx].reset_index(drop=True)
    p = {"rf_n_estimators": 100, "rf_max_depth": 4, "rf_min_samples_leaf": 5, "lgbm_num_leaves": 7, "lgbm_n_estimators": 100,
         "lgbm_learning_rate": 0.1, "lgbm_min_child_samples": 10, "lgbm_subsample": 1.0, "lgbm_colsample_bytree": 1.0, "meta_C": 1.0}
    st = make("stacking_rf_lgbm", "clasificacion", p, 0).fit(tab.X.iloc[s.train_idx], tab.y.iloc[s.train_idx], tab.meta.iloc[s.train_idx])
    inner = S.make_inner_splits(meta, 3, 0)
    assert st.oof_rows_ == sum(len(i.val_idx) for i in inner)               # metamodelo sólo con filas OOF
    for i in inner:
        assert meta.iloc[i.train_idx]["target_date"].max() < i.val_start   # OOF cronológicas y purgadas
    sc = st.score(tab.X.iloc[s.val_idx])
    assert sc.min() >= 0 and sc.max() <= 1
    with pytest.raises(M.NotEvaluableError):
        make("stacking_rf_lgbm", "clasificacion", p, 0).fit(tab.X.iloc[:40], tab.y.iloc[:40], tab.meta.iloc[:40])
    with pytest.raises(M.NotEvaluableError):
        make("stacking_rf_lgbm", "clasificacion", p, 0).fit(tab.X, tab.y, None)


# 11, 13 y 15 --------------------------------------------------------------------------------
def _args(tmp: Path, **kw) -> Namespace:
    base = dict(cmd="train-nested", source="caudal", dataset_id=0, task="regresion", target="caudal_m3s", horizon=2, model="ridge", outer_splits=5,
                inner_splits=3, trials=1, seed=3, primary_metric="rmse", threshold_rule="balanced_accuracy", recall_min=0.7, n_jobs=1,
                time_budget_min=None, run_id="11111111-2222-3333-4444-555555555555", out_dir=str(tmp))
    base.update(kw)
    return Namespace(**base)


def _events(d: Path) -> list[dict]:
    return [json.loads(x) for x in (d / "events.jsonl").read_text(encoding="utf-8").splitlines()]


def test_cli_jsonl_results_artifacts_and_synthetic_label(tmp_path, obs):
    from ml.nested.artifacts import load_signed
    from ml.nested.cli import train_nested
    a = _args(tmp_path)
    code = train_nested(a, obs=obs, sha="abc123", freq="W", synthetic=True, name="semilla")
    assert code == 0
    d = tmp_path / a.run_id
    ev = _events(d)                                                         # todas las líneas son JSON válido
    assert ev[0]["estado"] == "running" and ev[-1]["estado"] == "completed" and all(e["run_id"] == a.run_id for e in ev)
    res = json.loads((d / "results.json").read_text(encoding="utf-8"))
    assert res["run_id"] == a.run_id and res["datos"]["sha256"] == "abc123" and res["estado"] == "completado"
    assert any("SINTÉTICOS" in w for w in res["advertencias"]) and any("NO científico" in w for w in res["advertencias"])
    assert len(res["modelos"]["ridge"]["pliegues"]) == 5 and res["versiones"]["scikit-learn"]
    art = res["artefactos"]["ridge_externo1"]
    model = load_signed(d / art["archivo"])                                # firma válida → se carga
    assert hasattr(model, "predict")
    p = d / art["archivo"]
    p.write_bytes(p.read_bytes() + b"x")                                    # alteración → no se deserializa
    with pytest.raises(PermissionError):
        load_signed(p)


def test_cli_cancel_error_and_insufficient_states(tmp_path, obs):
    from ml.nested.cli import train_nested
    a = _args(tmp_path, run_id="22222222-2222-3333-4444-555555555555")
    (tmp_path / a.run_id).mkdir(parents=True)
    (tmp_path / a.run_id / "CANCELAR").write_text("1")
    assert train_nested(a, obs=obs, sha="x", freq="W", synthetic=True, name="s") == 3
    ev = _events(tmp_path / a.run_id)
    assert ev[-1]["estado"] == "cancelled"
    assert json.loads((tmp_path / a.run_id / "results.json").read_text(encoding="utf-8"))["estado"] == "cancelado"
    b = _args(tmp_path, run_id="33333333-2222-3333-4444-555555555555", model="modelo_inexistente")
    assert train_nested(b, obs=obs, sha="x", freq="W", synthetic=True, name="s") == 1
    assert _events(tmp_path / b.run_id)[-1]["estado"] == "failed"
    c = _args(tmp_path, run_id="44444444-2222-3333-4444-555555555555")
    short = obs[obs["date"] < "2014-06-01"]
    assert train_nested(c, obs=short, sha="x", freq="W", synthetic=True, name="s") == 2
    last = _events(tmp_path / c.run_id)[-1]
    assert last["estado"] == "failed" and last["no_evaluable"] is True
    d = _args(tmp_path, run_id="55555555-2222-3333-4444-555555555555", outer_splits=3)
    assert train_nested(d, obs=obs, sha="x", freq="W", synthetic=True, name="s") == 2   # nunca menos de 5 × 3


# 14 -----------------------------------------------------------------------------------------
def test_tables_figures_and_excel_have_captions(tmp_path, obs):
    from openpyxl import load_workbook

    from ml.nested import report as R
    from ml.nested.cli import train_nested
    from ml.viz import nested_figures as NF
    a = _args(tmp_path, run_id="66666666-2222-3333-4444-555555555555", task="clasificacion", target="riesgo_caudal_bajo", horizon=1,
              model="logreg", primary_metric="roc_auc")
    assert train_nested(a, obs=obs, sha="h", freq="W", synthetic=True, name="s") == 0
    res = json.loads((tmp_path / a.run_id / "results.json").read_text(encoding="utf-8"))
    figs = [NF.cv_diagram(res, "t"), NF.optuna_history(res, "logreg", "t", "maximize"), NF.roc_pr(res, "logreg", "t"), NF.confusion_grid(res, "t" and "logreg", "t"),
            NF.baselines(res, "logreg", "t", "clasificacion", "-"), NF.importance(res, "logreg", "t", "intrinseca", {}), NF.durations(res, "t")]
    for f in figs:
        assert f is not None and "Qué muestra" in f.interpretacion and "Limitaciones" in f.interpretacion
    assert len(R.fold_table(res, "logreg")) == 5
    wb = load_workbook(__import__("io").BytesIO(R.excel(res)))
    assert {"Configuracion", "Validacion_5x3", "Advertencias", "Versiones"} <= set(wb.sheetnames)
    assert wb["logreg_pliegues"]["A1"].value.startswith("Qué muestra")


def test_insufficient_series_raises_without_reducing_folds():
    meta = pd.DataFrame({"date": pd.date_range("2020-01-06", periods=30, freq="W-MON")})
    meta["target_date"] = meta["date"] + pd.DateOffset(weeks=1)
    with pytest.raises(S.InsufficientDataError):
        S.plan(meta, 1)
