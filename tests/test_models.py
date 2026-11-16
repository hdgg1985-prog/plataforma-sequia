"""Entrenamiento e inferencia de los cinco modelos (versión reducida para pruebas)."""
from __future__ import annotations

import numpy as np
import pytest

from ml.algorithms.individual import INDIVIDUAL, build
from ml.data.schema import clean, coerce
from ml.data.synthetic import generate
from ml.evaluation.splits import temporal_holdout
from ml.explainability import xai
from ml.hybrid_models.hybrid import build_hybrid
from ml.inference.predictor import alert_level
from ml.preprocessing.features import FEATURES, modeling_table


@pytest.fixture(scope="module")
def data():
    obs, _ = clean(coerce(generate(start="1990-01-01", end="2012-12-01", seed=3)))
    tab, fb = modeling_table(obs, 1, "2009-01-01")
    tr, te = temporal_holdout(tab, "2009-01-01", 1)
    return tr, te


@pytest.mark.parametrize("task", ["regresion", "clasificacion"])
def test_five_models_train_and_predict(data, task):
    tr, te = data
    y = tr["y_spi3"].to_numpy() if task == "regresion" else tr["y_drought"].astype(int).to_numpy()
    fast = {"random_forest": {"n_estimators": 40, "max_depth": 6}, "xgboost": {"n_estimators": 40}, "svm": {}}
    bases = {n: build(n, task, fast[n]) for n in INDIVIDUAL}
    models = {n: b for n, b in bases.items()}
    models["stacking"] = build_hybrid("stacking", task, bases, {"meta_alpha": 1.0}, gap_rows=10)
    models["voting"] = build_hybrid("voting", task, bases, {"power": 1.0}, gap_rows=10)
    for name, m in models.items():
        m.fit(tr[FEATURES], y)
        out = m.predict(te[FEATURES]) if task == "regresion" else m.predict_proba(te[FEATURES])[:, 1]
        assert out.shape == (len(te),) and np.isfinite(out).all(), name
        if task == "clasificacion":
            assert ((out >= 0) & (out <= 1)).all()
    assert abs(sum(models["voting"].meta_weights.values()) - 1) < 1e-9
    if task == "regresion":
        rmse = np.sqrt(np.mean((models["stacking"].predict(te[FEATURES]) - te["y_spi3"]) ** 2))
        assert rmse < np.std(te["y_spi3"]) * 1.2  # mejor o similar a la climatología


def test_local_explanation_sums_to_prediction(data):
    tr, te = data
    m = build("xgboost", "regresion", {"n_estimators": 30}).fit(tr[FEATURES], tr["y_spi3"])
    row = te[FEATURES].iloc[[0]]
    loc = xai.local_shap(m, "regresion", row, tr[FEATURES])
    total = loc["valor_base"] + sum(c["contribucion"] for c in loc["contribuciones"])
    assert total == pytest.approx(float(m.predict(row)[0]), abs=1e-3)  # propiedad de eficiencia de SHAP
    txt = xai.explanation_text("regresion", float(m.predict(row)[0]), loc["contribuciones"], (-1, 1))
    assert "no implican causalidad" in txt


@pytest.mark.parametrize("hybrid", ["stacking", "voting"])
def test_global_explanations_work_for_hybrid_classifiers(data, hybrid):
    """Regresión: permutation_importance fallaba con los híbridos de clasificación."""
    tr, te = data
    y = tr["y_drought"].astype(int).to_numpy()
    bases = {"random_forest": build("random_forest", "clasificacion", {"n_estimators": 30, "max_depth": 5}),
             "xgboost": build("xgboost", "clasificacion", {"n_estimators": 30})}
    m = build_hybrid(hybrid, "clasificacion", bases, {}, gap_rows=10).fit(tr[FEATURES], y)
    imp = xai.permutation_global(m, "clasificacion", te[FEATURES].iloc[:200], te["y_drought"].astype(int).to_numpy()[:200])
    assert len(imp) == len(FEATURES)
    g = xai.global_shap(m, hybrid, "clasificacion", te[FEATURES], tr[FEATURES], max_rows=20)
    assert len(g["importancia"]) == len(FEATURES)
    loc = xai.local_lime(m, "clasificacion", te[FEATURES].iloc[[0]], tr[FEATURES])
    assert loc["reglas"]


def test_alert_levels():
    assert alert_level("regresion", -2.3) == "ALERTA EXTREMA"
    assert alert_level("regresion", -0.7) == "NORMAL"                 # sin categoría documentada por encima de −1 (McKee/OMM)
    assert alert_level("clasificacion", 0.9, 0.4) == "ALERTA UMBRAL"  # sólo score ≥ umbral registrado; sin niveles inventados
    assert alert_level("clasificacion", 0.1, 0.4) == "NORMAL"
    assert alert_level("clasificacion", 0.9, None) == "SIN UMBRAL"
