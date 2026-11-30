"""Pruebas del protocolo: ausencia de fuga, propiedades de la partición y de la validación cruzada, y corrección de
las métricas y pruebas estadísticas. Usan un panel sintético (no son resultados del estudio).

Ejecutar:  python -m pytest tests/test_protocolo_unit.py -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # raíz de plataforma_hidrica

from ml.protocolo import estadistica as E  # noqa: E402
from ml.protocolo import metricas as M  # noqa: E402
from ml.protocolo.espacios import espacios_desde_tabla, tabla_espacios  # noqa: E402
from ml.protocolo.flujo import predecir  # noqa: E402
from ml.protocolo.modelos import Hibrido, XGBParada, construir_base, pesos_votacion  # noqa: E402
from ml.protocolo.particion import ConfigParticion, particion_temporal  # noqa: E402
from ml.protocolo.validacion import ConfigCV, VentanaExpansiva  # noqa: E402


def panel(n_meses=360, n_puntos=4, h=1, semilla=0):
    rng = np.random.default_rng(semilla)
    fechas = pd.date_range("1985-01-01", periods=n_meses, freq="MS")
    filas = []
    for g in range(n_puntos):
        e = np.zeros(n_meses)
        for t in range(1, n_meses):
            e[t] = 0.7 * e[t - 1] + rng.normal(0, 0.7)
        for t in range(n_meses - h):
            filas.append({"station_code": f"P{g}", "date": fechas[t], "target_date": fechas[t + h],
                          "x1": e[t], "x2": rng.normal(), "x3": np.sin(2 * np.pi * fechas[t].month / 12),
                          "y_spi3": e[t + h], "persistencia_operativa": e[t]})
    return pd.DataFrame(filas).sort_values(["date", "station_code"]).reset_index(drop=True)


@pytest.mark.parametrize("modo", ["anclado", "proporcional"])
@pytest.mark.parametrize("h,emb", [(1, 0), (1, 2), (3, 2)])
def test_particion_sin_fuga(modo, h, emb):
    df = panel(h=h)
    cfg = ConfigParticion(modo=modo, inicio_prueba="2010-01-01", horizonte=h, embargo=emb)
    p = particion_temporal(df, cfg)
    tr, va, pr = df.iloc[p.entrenamiento], df.iloc[p.validacion], df.iloc[p.prueba]
    assert tr["target_date"].max() < va["date"].min() - pd.DateOffset(months=emb) + pd.DateOffset(days=1)
    assert va["target_date"].max() < pr["date"].min()
    # una fecha nunca se reparte entre subconjuntos
    assert not set(tr["date"]) & set(va["date"]) and not set(va["date"]) & set(pr["date"])
    if modo == "proporcional":
        assert abs(p.resumen["prueba"]["frac_fechas"] - 0.15) < 0.02
    else:
        assert pr["date"].min() == pd.Timestamp("2010-01-01")


def test_brecha_es_h_mas_embargo():
    df = panel(h=1)
    p = particion_temporal(df, ConfigParticion(modo="anclado", inicio_prueba="2010-01-01", horizonte=1, embargo=2))
    tr, va = df.iloc[p.entrenamiento], df.iloc[p.validacion]
    huecos = (va["date"].min().to_period("M") - tr["date"].max().to_period("M")).n - 1
    assert huecos == 3


def test_cv_expansiva():
    df = panel()
    v = VentanaExpansiva(df["date"].to_numpy(), df["target_date"].to_numpy(),
                         ConfigCV(n_pliegues=5, frac_inicial=0.4, horizonte=1, embargo=2))
    anterior = 0
    for tr, va in v.split():
        assert df["target_date"].iloc[tr].max() < df["date"].iloc[va].min() - pd.DateOffset(months=2) + pd.DateOffset(days=1)
        assert len(tr) > anterior
        anterior = len(tr)
    vals = [set(va) for _, va in v.split()]
    assert all(not (a & b) for i, a in enumerate(vals) for b in vals[i + 1:])


def test_metricas_basicas():
    y = np.array([0.0, 1.0, -1.0, 2.0])
    assert M.regresion(y, y)["rmse"] == 0
    assert M.habilidad(y, y, np.zeros(4)) == 1
    assert np.isclose(M.habilidad(y, np.zeros(4), np.zeros(4)), 0)
    c = M.contingencia(np.array([1, 1, 0, 0], bool), np.array([1, 0, 1, 0], bool))
    assert c["pod"] == 0.5 and c["far"] == 0.5 and c["pofd"] == 0.5


def test_sigma_y_conformal():
    rng = np.random.default_rng(1)
    e = rng.normal(0, 0.8, 20000)
    assert abs(M.sigma_residuos(e) - 0.8) < 0.02
    q = M.cuantil_conformal(np.abs(e[:2000]), 0.8)
    assert abs(M.cobertura(e[2000:], np.zeros(18000), q) - 0.8) < 0.03


def test_diebold_mariano_y_holm():
    rng = np.random.default_rng(2)
    idx = pd.date_range("2000-01-01", periods=120, freq="MS")
    a = pd.Series(rng.normal(1, 0.2, 120) ** 2, index=idx)
    b = pd.Series(rng.normal(1, 0.2, 120) ** 2 + 0.5, index=idx)
    r = E.diebold_mariano(a, b, h=1)
    assert r["dm"] < 0 and r["p"] < 0.001
    assert E.diebold_mariano(a, a, h=1)["p"] > 0.99 or np.isnan(E.diebold_mariano(a, a, h=1)["p"])
    adj = E.holm({"x": 0.01, "y": 0.04, "z": 0.03})
    assert adj["x"] == 0.03 and adj["z"] == 0.06 and adj["y"] == 0.06


def test_bootstrap_bloques_cubre_valor():
    df = panel(n_meses=200, n_puntos=3)
    lo, hi = E.bootstrap_bloques(df, lambda x: x["y_spi3"].mean(), n_rep=200)
    assert lo < df["y_spi3"].mean() < hi


def test_votacion_p0_promedio_simple():
    Z = np.array([[0.0, 1.0], [1.0, 3.0], [2.0, 0.0]])
    assert np.allclose(pesos_votacion(Z, np.array([0.0, 1.0, 2.0]), 0.0), [0.5, 0.5])


def test_xgb_parada_y_hibrido():
    df = panel(n_meses=240, n_puntos=3)
    X, y = df[["x1", "x2", "x3"]], df["y_spi3"].to_numpy()
    f, fo = df["date"].to_numpy(), df["target_date"].to_numpy()
    m = XGBParada(n_estimators_max=300, early_stopping_rounds=20).fit(X, y, fechas=f, fechas_objetivo=fo)
    assert 1 <= m.n_arboles_ <= 300
    bases = {b: construir_base(b, {}, horizonte=1, embargo=2) for b in ("random_forest", "svm")}
    hv = Hibrido("voting", bases, param=1.0).fit(X, y, f, fo)
    assert np.isclose(sum(hv.pesos_.values()), 1.0)
    hs = Hibrido("stacking", bases, param=1.0).fit(X, y, f, fo)
    assert all(v >= 0 for v in hs.pesos_.values())
    assert np.isfinite(hs.predict(X)).all()


def test_espacios_ida_y_vuelta():
    t = tabla_espacios()
    assert espacios_desde_tabla(t)["xgboost"]["learning_rate"]["dist"] == "log"
    t[0]["inicial"] = 999
    with pytest.raises(ValueError):
        espacios_desde_tabla(t)


def test_predecir_marca_fuera_de_rango():
    df = panel(n_meses=120, n_puntos=2)
    X, y = df[["x1", "x2", "x3"]], df["y_spi3"]
    mod = construir_base("random_forest", {}).fit(X, y)
    paq = {"modelo": mod, "predictores": ["x1", "x2", "x3"], "sigma": 0.8, "q_conformal": {"80": 1.0},
           "umbral_sequia": -1.0, "rango_entrenamiento": {"min": X.min().to_dict(), "max": X.max().to_dict()}}
    nuevo = df.head(3).copy()
    nuevo.loc[nuevo.index[0], "x1"] = 99
    out = predecir(paq, nuevo)
    assert out["fuera_de_rango"].tolist() == [True, False, False]
    assert out["prob_sequia"].between(0, 1).all()


def test_flujo_califica_contra_el_juez(tmp_path):
    """Con un juez idéntico al objetivo, la habilidad real coincide con la aparente; la adopción usa el juez."""
    from ml.protocolo.flujo import ConfigProtocolo, ejecutar
    df = panel(n_meses=300, n_puntos=3)
    df["y_juez"] = df["y_spi3"]
    df["persistencia_juez"] = df["persistencia_operativa"]
    c = ConfigProtocolo(predictores=["x1", "x2", "x3"], particion=ConfigParticion(inicio_prueba="2003-01-01"),
                        cv=ConfigCV(n_pliegues=3), modelos=["random_forest", "svm"],
                        ensayos={"random_forest": 2, "svm": 2}, cfg_optuna={"n_startup_trials": 1},
                        n_bootstrap=50, shap=False, sensibilidad_ruido=0, sensibilidad_sin={}, carpeta_fija=str(tmp_path))
    R = ejecutar(df, c)["resumen"]
    assert R["adopcion_base"] == "juez" and (tmp_path / "metricas_prueba_juez.csv").exists()
    for m in ("random_forest", "svm"):
        assert abs(R["metricas_prueba_juez"][m]["rmse"] - R["metricas_prueba"][m]["rmse"]) < 1e-9
        assert R["metricas_prueba_juez"][m]["ss_ic95"][0] <= R["metricas_prueba_juez"][m]["ss_climatologia"]
