"""Pruebas obligatorias de la Fase 7 (interfaz de optimización con Optuna). Las de estructura 5×3, purga, transformadores,
cinco resultados externos, datos insuficientes y RBAC de inicio están en tests/test_nested*.py y se reutilizan."""
from __future__ import annotations

import json
from argparse import Namespace
from pathlib import Path

import optuna
import pandas as pd
import pytest

from ml.nested import data as D
from ml.nested import engine as E
from ml.nested import spaces as SP
from ml.viz import optuna_figures as OF
from tests.conftest import H

API = "/api/v1"
CTX = {"modelo": "ridge", "tarea": "regresion", "objetivo": "caudal_m3s", "horizonte": "1 semana(s)", "metrica": "rmse", "direccion": "minimizar",
       "unidad": "m³/s", "sintetico": True}


@pytest.fixture(scope="module")
def reg():
    obs = D.synthetic_hydro(seed=7, years=8, stations=("QA", "QB"))
    return D.build("caudal", obs, "regresion", 1, is_synthetic=True), obs


# 2 y 7 -------------------------------------------------------------------------------------------
def test_spaces_valid_conditional_and_narrowing_only():
    for task, models in SP.SPACES.items():
        for m, sp in models.items():
            names = [p["name"] for p in sp]
            assert len(names) == len(set(names))
            for p in sp:
                if p["type"] != "cat":
                    assert p["low"] < p["high"]
                    if p.get("log"):
                        assert p["low"] > 0
                if p.get("cond"):
                    assert p["cond"][0] in names[: names.index(p["name"])]          # la condición se sugiere antes
    sp = SP.spec("regresion", "ridge", {"alpha": {"low": 0.01, "high": 10}})
    assert next(p for p in sp if p["name"] == "alpha")["low"] == 0.01
    with pytest.raises(ValueError):
        SP.spec("regresion", "ridge", {"alpha": {"low": 1e-6, "high": 10}})         # no se amplían los límites aprobados
    with pytest.raises(ValueError):
        SP.spec("regresion", "ridge", {"fit_intercept": {"choices": ["maybe"]}})
    with pytest.raises(ValueError):
        SP.spec("regresion", "ridge", {"gamma": {"low": 1, "high": 2}})
    assert SP.space_version("regresion", "ridge") != SP.space_version("regresion", "ridge", {"alpha": {"low": 0.01, "high": 10}})
    t = optuna.trial.FixedTrial({"C": 1.0, "kernel": "linear", "epsilon": 0.1})
    raw = SP.suggest_from(t, SP.spec("regresion", "svr"))
    assert "gamma_mode" not in raw and "gamma" not in SP.to_model_params(raw)        # condicional: sin gamma con kernel lineal
    g, why = SP.grid_space(SP.spec("regresion", "ridge"))
    assert g is None and "continuo" in why
    g2, _ = SP.grid_space(SP.spec("clasificacion", "logreg", {"C": {"low": 1.0, "high": 1.0001}})[1:])
    assert g2 == {"class_weight": ["none", "balanced"]}


# 3, 4, 8, 9, 10, 11 y 16 ---------------------------------------------------------------------
def test_storage_names_resume_states_events_and_outer_hidden(tmp_path, reg):
    (tab, plan), obs = reg
    from ml.nested.cli import train_nested
    store = tmp_path / "optuna.db"
    base = dict(cmd="train-nested", source="caudal", dataset_id=0, task="regresion", target="caudal_m3s", horizon=1, model="ridge", outer_splits=5,
                inner_splits=3, trials=3, seed=3, primary_metric="rmse", threshold_rule="balanced_accuracy", recall_min=0.7, n_jobs=1,
                time_budget_min=None, out_dir=str(tmp_path), sampler="tpe", pruner="median", pruner_min_trials=1, pruner_warmup=0,
                space_overrides=None, resume=False, optuna_storage=str(store))
    a = Namespace(**base, run_id="aaaaaaaa-1111-2222-3333-444444444444")
    assert train_nested(a, obs=obs, sha="abcdef1234567890", freq="W", synthetic=True, name="s") == 0
    res = json.loads((tmp_path / a.run_id / "results.json").read_text(encoding="utf-8"))
    folds = res["modelos"]["ridge"]["pliegues"]
    assert len(folds) == 5
    names = optuna.study.get_all_study_names(f"sqlite:///{store.as_posix()}")
    assert len(names) == 5 and len(set(names)) == 5
    for n in names:
        assert "abcdef12" in n and "ridge" in n and "rmse" in n and "inner3" in n and "seed3" in n
        assert "password" not in n.lower() and "postgres" not in n.lower()
    states = {t["estado"] for f in folds for t in f["ensayos"]}
    assert "COMPLETE" in states and states <= {"COMPLETE", "PRUNED", "FAIL"}
    assert all(f["conteo_estados"]["COMPLETE"] >= 1 for f in folds)
    ev = [json.loads(x) for x in (tmp_path / a.run_id / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    kinds = {e.get("event") for e in ev}
    assert {"trial_started", "inner_fold_finished", "trial_finished", "outer_fold_evaluated", "run_finished"} <= kinds
    assert all("metricas" not in e for e in ev if e.get("event") == "outer_fold_evaluated")    # estado, sin métricas externas
    inner_ev = [e for e in ev if e.get("event") == "inner_fold_finished"]
    assert all(1 <= e["inner_fold"] <= 3 for e in inner_ev)
    # reanudación: misma configuración → reutiliza; configuración distinta → rechazo
    b = Namespace(**{**base, "resume": True}, run_id="bbbbbbbb-1111-2222-3333-444444444444")
    assert train_nested(b, obs=obs, sha="abcdef1234567890", freq="W", synthetic=True, name="s") == 0
    c = Namespace(**{**base, "resume": True, "space_overrides": json.dumps({"alpha": {"low": 0.1, "high": 5}})},
                  run_id="cccccccc-1111-2222-3333-444444444444")
    assert train_nested(c, obs=obs, sha="abcdef1234567890", freq="W", synthetic=True, name="s") == 0          # otro espacio → otro estudio
    assert len(optuna.study.get_all_study_names(f"sqlite:///{store.as_posix()}")) == 10
    d = Namespace(**base, run_id="dddddddd-1111-2222-3333-444444444444")                                     # sin «resume» y estudio existente
    assert train_nested(d, obs=obs, sha="abcdef1234567890", freq="W", synthetic=True, name="s") == 1
    assert "ya existe" in json.loads((tmp_path / d.run_id / "results.json").read_text(encoding="utf-8"))["error"]
    st = optuna.load_study(study_name=names[0], storage=f"sqlite:///{store.as_posix()}")
    st.set_user_attr("config", {**st.user_attrs["config"], "dataset_sha256": "otro"})
    e2 = Namespace(**{**base, "resume": True}, run_id="eeeeeeee-1111-2222-3333-444444444444")
    assert train_nested(e2, obs=obs, sha="abcdef1234567890", freq="W", synthetic=True, name="s") == 1
    assert "no coincide" in json.loads((tmp_path / e2.run_id / "results.json").read_text(encoding="utf-8"))["error"]


def test_pruned_and_failed_trials_never_best(reg):
    (tab, plan), _ = reg
    calls = {"n": 0}
    from ml.nested.models import make

    def flaky(name, task, params, seed, n_jobs=1, pf=None):
        calls["n"] += 1
        if calls["n"] == 4:                                                 # el segundo trial falla en su primer pliegue interno
            raise ValueError("fallo simulado de ajuste")
        return make(name, task, params, seed, n_jobs, pf)
    res = E.run_nested(tab, {"outer": plan["outer"][:5], "inner": plan["inner"]}, ["ridge"], trials=3, seed=1, primary_metric="rmse",
                       permutation=False, model_factory=flaky, options={"sampler": "random", "pruner": "none"})
    f1 = res["modelos"]["ridge"]["pliegues"][0]
    st = [t["estado"] for t in f1["ensayos"]]
    assert "FAIL" in st and f1["conteo_estados"]["FAIL"] >= 1
    best = min((t for t in f1["ensayos"] if t["estado"] == "COMPLETE"), key=lambda t: t["valor"])
    assert f1["mejor_valor_interno"] == pytest.approx(best["valor"])


# 18 y 20 ---------------------------------------------------------------------------------------
def test_figures_handle_empty_single_and_failed_studies():
    empty = {"pliegue": 1, "ensayos": []}
    one = {"pliegue": 1, "ensayos": [{"ensayo": 1, "estado": "COMPLETE", "valor": 1.2, "duracion_s": 0.3, "parametros_crudos": {"alpha": 1.0}}]}
    failed = {"pliegue": 1, "ensayos": [{"ensayo": 1, "estado": "FAIL", "valor": None, "duracion_s": 0.1, "parametros_crudos": {"alpha": 1.0}}]}
    for fold in (empty, failed):
        f, why = OF.history(fold, CTX, False, "t")
        assert f is None and why
    f, _ = OF.history(one, CTX, False, "t")
    assert f is not None and "un solo trial" in f.interpretacion
    for fn in (OF.slices, OF.parallel, OF.contour):
        assert fn(one, CTX, "t")[0] is None
    assert OF.intermediate(one, CTX, "t")[0] is None and OF.importance(one, CTX, "t")[0] is None
    many = {"pliegue": 2, "ensayos": [{"ensayo": i, "estado": "COMPLETE", "valor": 1 + i / 10, "duracion_s": 0.2,
                                       "parametros_crudos": {"alpha": 10 ** (i - 2), "l1": i * 0.1}, "intermedios": {"0": 1.0, "1": 1.1}} for i in range(1, 6)],
            "importancia_hiperparametros": {"valores": {"alpha": 0.7, "l1": 0.3}, "n_trials": 5}}
    for fn in (OF.slices, OF.parallel, OF.contour, OF.intermediate, OF.importance, OF.states):
        fig, _ = fn(many, CTX, "t")
        assert fig is not None and "Valores INTERNOS" in fig.interpretacion and "Limitación" in fig.interpretacion and "SINTÉTICA" in fig.interpretacion


# 15 y 19 (API) ---------------------------------------------------------------------------------
def test_api_hides_outer_metrics_while_active_and_rbac(client, tokens, monkeypatch):
    from backend.services import nested as svc
    fake = [{"tipo": "externo_fin", "event": "outer_fold_evaluated", "modelo": "ridge", "externo": 1, "metricas": {"rmse": 1.0}, "parametros": {}, "duracion_s": 1},
            {"tipo": "progreso", "etapa": "optimizando", "progreso": 0.3}]
    monkeypatch.setattr(svc, "read_events", lambda run_id, limit=None: fake)
    active = svc.progress("x", active=True)
    assert active["pliegues_concluidos"] and all("metricas" not in e for e in active["pliegues_concluidos"])
    assert "ocultas" in active["nota_metricas_externas"]
    done = svc.progress("x", active=False)
    assert done["pliegues_concluidos"][0]["metricas"]["rmse"] == 1.0
    o = client.get(f"{API}/nested/options", headers=H(tokens["analista"])).json()
    assert o["validacion"]["externos"] == 5 and o["validacion"]["internos"] == 3 and o["validacion"]["bloqueado_modo_cientifico"] is True
    assert {"tpe", "random", "grid"} <= set(o["samplers"]) and {"none", "median"} <= set(o["pruners"])
    assert o["espacios"]["regresion"]["ridge"][0]["parametro"] == "alpha"
    body = {"source": "caudal", "dataset_id": 1, "task": "regresion", "horizon": 1, "target": "caudal_m3s", "models": ["ridge"], "primary_metric": "rmse",
            "trials": 2, "sampler": "grid"}
    assert client.post(f"{API}/nested/runs", json=body, headers=H(tokens["auditor"])).status_code == 403
    _ = (pd, Path)
