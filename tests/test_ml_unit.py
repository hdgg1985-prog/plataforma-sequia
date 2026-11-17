"""Pruebas unitarias del núcleo científico (sin base de datos)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml.data.schema import clean, coerce, validate
from ml.data.synthetic import generate
from ml.evaluation import metrics as M
from ml.evaluation.splits import RollingOriginSplit, temporal_holdout
from ml.evaluation.stats_tests import diebold_mariano, friedman_with_posthoc, holm, mcnemar
from ml.monitoring.drift import psi
from ml.preprocessing.features import FEATURES, modeling_table
from ml.preprocessing.spi import SPICalculator, spi_category


@pytest.fixture(scope="module")
def obs():
    df, _ = clean(coerce(generate(start="1981-01-01", end="2010-12-01", seed=1)))
    return df


def test_synthetic_reproducible():
    a, b = generate(seed=7), generate(seed=7)
    pd.testing.assert_frame_equal(a, b)
    assert not generate(seed=8).equals(a)


def test_validation_detects_errors():
    bad = pd.DataFrame({"station_code": ["TRU", "TRU", "XXX"], "date": ["2020-01-01", "2020-01-01", "fecha"], "precip_mm": [1, -5, 2]})
    rep = validate(coerce(bad), known_stations={"TRU"})
    assert not rep.ok
    assert rep.duplicates == 1
    assert any("fecha" in e for e in rep.errors)
    assert rep.out_of_range.get("precip_mm") == 1


def test_validation_missing_columns():
    rep = validate(pd.DataFrame({"x": [1]}))
    assert not rep.ok and "obligatorias" in rep.errors[0]


def test_clean_removes_duplicates_and_impossible_values():
    df = coerce(pd.DataFrame({"station_code": ["TRU"] * 3, "date": ["2020-01-01", "2020-01-01", "2020-03-01"], "precip_mm": [1, 2, -3],
                              "rh_pct": [50, 50, 150]}))
    out, log = clean(df)
    assert log["duplicados_eliminados"] == 1
    assert len(out) == 3  # se completa febrero
    assert out["precip_mm"].isna().sum() == 2 and out["rh_pct"].isna().sum() == 2


def test_spi_is_standard_normal(obs):
    spi = SPICalculator(scales=(3,)).fit(obs).transform(obs)["spi3"].dropna()
    assert abs(spi.mean()) < 0.1
    assert 0.85 < spi.std() < 1.15
    assert spi_category(-1.7) == "Sequía severa" and spi_category(0.2) == "Normal"


def test_features_are_causal(obs):
    tab, fb = modeling_table(obs, horizon=3, reference_end="2005-01-01")
    assert set(FEATURES) <= set(tab.columns)
    g = tab[tab["station_code"] == "HUA"].set_index("date")
    # el objetivo en t debe ser el SPI-3 actual de t+3
    t = g.index[20]
    assert np.isclose(g.loc[t, "y_spi3"], g.loc[t + pd.DateOffset(months=3), "spi3"])
    assert np.isclose(g.loc[t, "spi3_lag1"], g.loc[t - pd.DateOffset(months=1), "spi3"])


def test_target_from_other_rain_source(obs):
    """precip_obj_mm cambia sólo el objetivo; los predictores siguen con precip_mm (opción D: CHIRPS → PISCOp)."""
    base, _ = modeling_table(obs, horizon=1, reference_end="2005-01-01")
    same, _ = modeling_table(obs.assign(precip_obj_mm=obs["precip_mm"]), horizon=1, reference_end="2005-01-01")
    assert np.allclose(base["y_spi3"], same["y_spi3"]) and base[FEATURES].equals(same[FEATURES])
    rng = np.random.default_rng(0)
    other = obs.assign(precip_obj_mm=obs["precip_mm"] * rng.uniform(0.3, 1.7, len(obs)))
    tab, fb = modeling_table(other, horizon=1, reference_end="2005-01-01")
    m = base.merge(tab, on=["station_code", "date"], suffixes=("_a", "_b"))
    assert np.allclose(m["spi3_a"], m["spi3_b"])                     # predictor intacto
    assert not np.allclose(m["y_spi3_a"], m["y_spi3_b"])             # objetivo distinto
    assert fb.transform(obs, with_target=False).shape[0] > 0         # inferencia no necesita la otra fuente


def test_drought_probability_from_spi_forecast():
    """P(SPI-3 ≤ −1) derivada del pronóstico: 50 % justo en el umbral, monótona y con σ = q80 / 1,2816."""
    from scipy.stats import norm
    from ml.inference.predictor import drought_probability
    c = {"q80": 1.2815515655446004}                    # σ = 1
    assert np.isclose(drought_probability(-1.0, c), 0.5)
    assert np.isclose(drought_probability(0.0, c), norm.cdf(-1.0))
    p = [drought_probability(v, c) for v in (-2.0, -1.0, 0.0, 1.0)]
    assert all(a > b for a, b in zip(p, p[1:]))
    assert drought_probability(0.0, None) is None and drought_probability(0.0, {}) is None


def test_water_status_flow_vs_normal():
    """Caudal frente a lo normal del mismo mes: percentil, categoría, serie histórica y ríos que se secan."""
    from ml.data.cuencas import water_status
    dates = pd.date_range("1991-01-01", "2020-12-01", freq="MS")
    rng = np.random.default_rng(1)
    base = 100 + 80 * np.sin(2 * np.pi * (dates.month - 1) / 12)
    q = pd.DataFrame({"station_code": "A_CONDORCERRO", "date": dates, "caudal_m3s": base * rng.uniform(0.8, 1.2, len(dates))})
    low = pd.DataFrame({"station_code": ["A_CONDORCERRO"], "date": [pd.Timestamp("2021-01-01")], "caudal_m3s": [10.0]})
    dry = pd.DataFrame({"station_code": "A_HUACAPONGO", "date": dates, "caudal_m3s": np.where(dates.month.isin([8, 9]), 0.0, 3.0)})
    w = water_status(pd.concat([q, low, dry]), today=pd.Timestamp("2021-02-01"))
    r = {x["estacion"]: x for x in w["rios"]}
    assert r["A_CONDORCERRO"]["percentil"] < 10 and r["A_CONDORCERRO"]["categoria"] == "Muy bajo" and not r["A_CONDORCERRO"]["historica"]
    assert not r["A_HUACAPONGO"]["historica"]                              # último dato dic-2020: 2 meses de atraso
    old = {x["estacion"]: x for x in water_status(pd.concat([q, dry]), today=pd.Timestamp("2022-06-01"))["rios"]}
    assert old["A_HUACAPONGO"]["historica"] and old["A_HUACAPONGO"]["meses_de_atraso"] == 18
    w2 = water_status(dry[dry.date <= "2020-09-01"], today=pd.Timestamp("2020-10-01"))
    assert w2["rios"][0]["categoria"].startswith("Estiaje") and w2["rios"][0]["pct_de_lo_normal"] is None


def test_rolling_origin_has_gap_and_no_overlap(obs):
    tab, _ = modeling_table(obs, 2, "2005-01-01")
    cv = RollingOriginSplit(tab["date"], n_splits=4, gap=2)
    for tr, va in cv.split():
        assert tab["date"].iloc[tr].max() < tab["date"].iloc[va].min() - pd.DateOffset(months=1)
        assert len(set(tr) & set(va)) == 0


def test_holdout_no_target_leakage(obs):
    tab, _ = modeling_table(obs, 3, "2005-01-01")
    tr, te = temporal_holdout(tab, "2005-01-01", 3)
    assert tr["target_date"].max() < pd.Timestamp("2005-01-01") <= te["date"].min()


def test_regression_metrics_known_values():
    y = np.array([0.0, 1.0, -1.0, 2.0])
    m = M.regression_metrics(y, y + 0.5, y_persist=np.zeros(4))
    assert np.isclose(m["mae"], 0.5) and np.isclose(m["rmse"], 0.5) and np.isclose(m["sesgo"], 0.5)


def test_classification_metrics_known_values():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.6, 0.4, 0.9])
    m = M.classification_metrics(y, p, 0.5)
    assert (m["tp"], m["fp"], m["tn"], m["fn"]) == (1, 1, 1, 1)
    assert np.isclose(m["accuracy"], 0.5) and np.isclose(m["especificidad"], 0.5)
    assert np.isclose(m["auc_roc"], 0.75)


def test_holm_monotone():
    adj = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj["a"] == pytest.approx(0.03) and adj["c"] == pytest.approx(0.06) and adj["b"] == pytest.approx(0.06)


def test_dm_detects_better_forecast():
    rng = np.random.default_rng(0)
    e1, e2 = rng.normal(0, 1, 300), rng.normal(0, 2, 300)
    r = diebold_mariano(e1 ** 2, e2 ** 2, h=1)
    assert r["estadistico"] < 0 and r["p_valor"] < 0.01


def test_dm_newey_west_widens_p_with_autocorrelated_losses():
    """Con diferencias de pérdida autocorrelacionadas (AR(1) fuerte), la varianza Newey–West es mayor y el p-valor
    no es menor que el del DM clásico con h − 1 = 0 rezagos; sin argumento lags, el resultado no cambia."""
    rng = np.random.default_rng(1)
    d = np.zeros(240)
    for t in range(1, 240):
        d[t] = 0.8 * d[t - 1] + rng.normal(0, 1)
    d = d - 0.25
    clasico, nw = diebold_mariano(d, np.zeros_like(d), h=1), diebold_mariano(d, np.zeros_like(d), h=1, lags="auto")
    assert nw["p_valor"] >= clasico["p_valor"] and abs(nw["estadistico"]) < abs(clasico["estadistico"])
    assert diebold_mariano(d, np.zeros_like(d), h=1) == clasico


def test_mcnemar_and_friedman():
    y = np.array([1] * 50 + [0] * 50)
    a = y.copy()
    b = y.copy()
    b[:30] = 0
    assert mcnemar(y, a, b)["p_valor"] < 0.01
    fr = friedman_with_posthoc({"m1": [1, 1.1, 0.9, 1.0, 1.05], "m2": [2, 2.1, 1.9, 2.2, 2.0], "m3": [3, 3.1, 2.9, 3.0, 3.2]}, higher_better=False)
    assert fr["friedman"]["p_valor"] < 0.05 and fr["rangos_medios"]["m1"] == 1.0


def test_psi_stable_vs_shifted():
    rng = np.random.default_rng(1)
    ref = rng.normal(0, 1, 5000)
    q = np.quantile(ref, np.linspace(0, 1, 11)).tolist()
    assert psi(q, rng.normal(0, 1, 2000)) < 0.05
    assert psi(q, rng.normal(1.5, 1, 2000)) > 0.25
    # variable discreta (p. ej. altitud de 8 estaciones): misma mezcla → PSI ≈ 0 (antes daba un falso positivo)
    disc = rng.choice([34, 70, 150, 1270, 3180, 3300], 4000, p=[.1, .1, .1, .1, .3, .3])
    qd = np.quantile(disc, np.linspace(0, 1, 11)).tolist()
    same = rng.choice([34, 70, 150, 1270, 3180, 3300], 1000, p=[.1, .1, .1, .1, .3, .3])
    assert psi(qd, same.astype(float), disc.astype(float)) < 0.05


def test_best_threshold_in_unit_interval():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 200)
    p = np.clip(y * 0.6 + rng.normal(0.2, 0.2, 200), 0, 1)
    t = M.best_threshold(y, p)
    assert 0 < t < 1
