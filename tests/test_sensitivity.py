"""Análisis de sensibilidad a la fuente de datos: pareo, referencia ANA, métricas, pruebas y concordancia (sintético)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ml.evaluation import sensitivity as S


def _stations():
    return [{"code": "P1", "name": "Uno", "latitude": -7.50, "longitude": -78.80, "region_type": "sierra"},
            {"code": "P2", "name": "Dos", "latitude": -8.80, "longitude": -77.00, "region_type": "sierra"}]


def test_pareo_respeta_distancia_maxima():
    g = pd.DataFrame({"codigo": ["G1", "G2"], "estacion": ["g1", "g2"], "lat": [-7.55, -6.0], "lon": [-78.85, -79.0], "meses_validos": [200, 300]})
    p = S.match_gauges(_stations(), g, max_km=25)
    assert p.loc[p["punto"] == "P1", "aceptado"].item() and p.loc[p["punto"] == "P1", "pluviometro"].item() == "G1"
    assert not p.loc[p["punto"] == "P2", "aceptado"].item()            # el más cercano está a > 25 km


def _run(scen_noise: float, seed: int, task: str = "regresion"):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2003-01-01", periods=60, freq="MS")
    truth = pd.Series(rng.normal(0, 1, len(dates)), index=dates)
    models = {}
    for m, extra in (("ridge", 0.0), ("random_forest", 0.3)):
        folds = []
        for k, idx in enumerate(np.array_split(np.arange(len(dates)), 5), start=1):
            rows = []
            for st in ("P1", "P2"):
                for i in idx:
                    t = dates[i]
                    y = truth.iloc[i]
                    pred = y + rng.normal(0, scen_noise + extra)
                    r = {"fecha": str((t - pd.DateOffset(months=1)).date()), "fecha_objetivo": str(t.date()), "estacion": st, "y": y,
                         "persistencia": y + rng.normal(0, 1.5), "climatologia": 0.0}
                    if task == "regresion":
                        r["prediccion"] = pred
                    else:
                        r["puntaje"] = 1 / (1 + np.exp(3 * (pred + 1)))
                        r["prediccion"] = int(r["puntaje"] >= 0.5)
                        r["y"] = int(y <= -1)
                    rows.append(r)
            imp = {c: float(v) for c, v in zip(["a", "b", "c", "d", "e", "f"], rng.random(6) + (np.arange(6)[::-1] if m == "ridge" else 0))}
            folds.append({"pliegue": k, "predicciones": rows, "umbral": 0.5 if task == "clasificacion" else None,
                          "importancia": {"permutacion": {"valores": imp}}})
        models[m] = {"estado": "completado", "pliegues": folds}
    return {"configuracion": {"task": task}, "modelos": models}, truth


def _ref(truth):
    return pd.DataFrame({"codigo": "G1", "date": truth.index, "spi3_ref": truth.to_numpy()})


def test_referencia_comun_y_pruebas_detectan_mejor_fuente():
    pairs = pd.DataFrame({"punto": ["P1", "P2"], "pluviometro": ["G1", "G1"], "aceptado": [True, False], "distancia_km": [10, 80]})
    ra, truth = _run(0.2, 1)
    rb, _ = _run(1.2, 2)
    # mismo «terreno»: el escenario B usa la misma verdad pero pronostica con más ruido
    for rec in rb["modelos"].values():
        for f in rec["pliegues"]:
            for r in f["predicciones"]:
                r["y"] = truth.loc[pd.Timestamp(r["fecha_objetivo"])]
    df = pd.concat([S.attach_reference(S.tidy_run(ra, "A"), pairs, _ref(truth)),
                    S.attach_reference(S.tidy_run(rb, "B"), pairs, _ref(truth))], ignore_index=True)
    assert df.loc[df["estacion"] == "P2", "y_ref"].isna().all()          # punto sin pareja: sin referencia
    sc = S.score_table(df, "regresion")
    a, b = (sc[(sc["escenario"] == e) & (sc["modelo"] == "ridge")].iloc[0] for e in "AB")
    assert a["ana_rmse"] < b["ana_rmse"] and a["ana_n"] == 60
    t = [r for r in S.compare_scenarios(df, "regresion", 1, ["A", "B"]) if r["modelo"] == "ridge"][0]
    assert t["p_holm"] < 0.05 and t["conclusion"] == "A pronostica mejor" and t["dif_media"] < 0


def test_orden_variables_y_eventos():
    ra, truth = _run(0.2, 3)
    rb, _ = _run(0.25, 4)
    pairs = pd.DataFrame({"punto": ["P1", "P2"], "pluviometro": ["G1", "G1"], "aceptado": [True, True], "distancia_km": [10, 20]})
    df = pd.concat([S.attach_reference(S.tidy_run(r, e), pairs, _ref(truth)) for e, r in (("A", ra), ("B", rb))], ignore_index=True)
    sc = S.score_table(df, "regresion")
    rk = S.rankings(sc, "regresion", "ana_rmse")
    assert rk["orden"]["A"][0] == "ridge" and set(rk["orden"]) == {"A", "B"}
    assert S.top_features(ra, "ridge", 2) == ["a", "b"]                  # importancia sesgada hacia a > b > …
    assert S.jaccard(["a", "b"], ["b", "c"]) == 1 / 3
    ev = S.drought_events(df, "regresion")
    assert set(ev["escenario"]) <= {"A", "B"} and ev["fraccion_detectada"].between(0, 1).all()
    assert ev["fecha_objetivo"].nunique() == int((truth <= -1).sum())


def _gauge_table(seed: int, noise: float):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("1981-01-01", "2024-12-01", freq="MS")
    obs = pd.Series(rng.gamma(2.0, 40.0, len(idx)), index=idx)
    src = (obs * np.exp(rng.normal(0, noise, len(idx)))).rename(None)
    oni = pd.Series(rng.normal(0, 1, len(idx)), index=idx)
    return S.gauge_features(src, oni, obs), obs


def test_tabla_en_el_mismo_punto_desplaza_objetivos():
    t, _ = _gauge_table(7, 0.1)
    assert set(S.GAUGE_FEATURES) <= set(t.columns)
    assert (t["fecha_objetivo"] == t["fecha"] + pd.DateOffset(months=1)).all()
    assert np.allclose(t["y"].iloc[10:20].to_numpy(), t["spi3"].iloc[11:21].to_numpy(), equal_nan=True)   # y = SPI-3 en t+1
    assert t["y"].corr(t["y_ref"]) > 0.8                                                                     # fuente casi igual a ANA


def test_bloques_sin_fuga_y_mejor_fuente_en_el_mismo_punto():
    good, _ = _gauge_table(1, 0.05)
    bad, _ = _gauge_table(1, 1.2)        # misma lluvia observada (misma semilla), fuente mucho más ruidosa
    tables = {"A": good.assign(estacion="G1"), "B": bad.assign(estacion="G1")}
    blocks = S.gauge_blocks(tables["A"]["fecha_objetivo"])
    assert len(blocks) == 5 and blocks[0][0] >= pd.Timestamp("2003-01-01") and all(a < b for (a, _), (b, _) in zip(blocks, blocks[1:]))
    df = pd.concat([S.run_gauge_scenario(tables[k], "regresion", k, blocks) for k in tables], ignore_index=True)
    assert set(df["pliegue"]) == {1, 2, 3, 4, 5} and df["fecha_objetivo"].min() >= blocks[0][0]
    sc = S.score_table(df, "regresion")
    a, b = (sc[(sc["escenario"] == e) & (sc["modelo"] == "ridge")].iloc[0] for e in "AB")
    assert a["ana_rmse"] < b["ana_rmse"]
    c = pd.concat([S.run_gauge_scenario(tables[k], "clasificacion", k, blocks) for k in tables], ignore_index=True)
    assert c["puntaje"].between(0, 1).all() and set(c["prediccion"].unique()) <= {0, 1}


def test_clasificacion_contra_ana():
    ra, truth = _run(0.2, 5, "clasificacion")
    pairs = pd.DataFrame({"punto": ["P1", "P2"], "pluviometro": ["G1", "G1"], "aceptado": [True, True], "distancia_km": [5, 5]})
    df = S.attach_reference(S.tidy_run(ra, "A"), pairs, _ref(truth))
    sc = S.score_table(df, "clasificacion")
    assert sc["ana_roc_auc"].min() > 0.8 and (sc["propio_roc_auc"] == sc["ana_roc_auc"]).all()   # misma verdad
