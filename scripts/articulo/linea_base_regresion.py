"""Línea base estadística simple: regresión lineal por mínimos cuadrados con los mismos predictores, la misma partición,
los mismos pliegues y el mismo juez que los cinco modelos de cada corrida del protocolo (28-11-2026). No reentrena ni
modifica los cinco modelos: lee de ``resultados_articulo/linea_base/sistema_<S>_h<h>/`` la tabla de modelado, la
configuración (corrida.json) y las predicciones guardadas, y compara la regresión con ellas.

Preprocesamiento idéntico al de la SVM del protocolo (winsorización 0,5–99,5 %, imputación por la mediana y escalado,
ajustados solo con la ventana de entrenamiento). La regresión no tiene hiperparámetros, de modo que no hay búsqueda.

Uso (desde la raíz del repositorio):

    python scripts/articulo/linea_base_regresion.py <carpeta_salida_nueva>

Produce linea_base_regresion.csv (RMSE de validación cruzada, de validación y de prueba, habilidad frente al SPI-3 de
PISCOp con IC95, y Diebold-Mariano frente a la climatología, la persistencia operativa y los cinco modelos, con Holm),
coeficientes_regresion_escalados.csv y las predicciones de la prueba de cada sistema y horizonte.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ml.protocolo import estadistica as E  # noqa: E402
from ml.protocolo.modelos import preprocesador  # noqa: E402
from ml.protocolo.particion import ConfigParticion, particion_temporal  # noqa: E402
from ml.protocolo.validacion import ConfigCV, VentanaExpansiva  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
OUT = Path(sys.argv[1])
if OUT.exists() and any(OUT.iterdir()):
    raise SystemExit(f"{OUT} ya existe y no está vacía: no se pisan salidas anteriores")
OUT.mkdir(parents=True, exist_ok=True)
BASE = ROOT / "resultados_articulo/linea_base"
RUNS = [("NASA", 1), ("B", 1), ("D", 1), ("NASA", 3), ("B", 3), ("D", 3)]
MODELOS = ["random_forest", "xgboost", "svm", "stacking", "voting"]


def regresion_lineal():
    return Pipeline([("pre", preprocesador(escalar=True)), ("ols", LinearRegression())])


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def ss(y, f):
    return float(1 - np.sum((f - y) ** 2) / np.sum(y ** 2))


def perd(df, col, obs, h):
    return df.assign(_l=(df[col] - df[obs]) ** 2).groupby("date")["_l"].mean()


filas, coefs = [], []
for sis, h in RUNS:
    R = BASE / f"sistema_{sis}_h{h}"
    cp = json.loads((R / "corrida.json").read_text(encoding="utf-8"))
    cfg = cp["config"]
    ganador = cp["ganador"]
    preds = cfg["predictores"]
    d = pd.read_csv(R / "tabla_modelado.csv")
    d["date"] = pd.to_datetime(d[cfg["col_fecha"]])
    d["target_date"] = pd.to_datetime(d[cfg["col_fecha_objetivo"]])
    d["y_spi3"] = pd.to_numeric(d[cfg["col_objetivo"]], errors="coerce")
    d["_grupo"] = d[cfg["col_grupo"]].astype(str)
    d = d.dropna(subset=["y_spi3"]).sort_values(["date", "_grupo"]).reset_index(drop=True)
    pc = ConfigParticion(**{k: v for k, v in cp["particion"].items() if k in ConfigParticion.__dataclass_fields__})
    part = particion_temporal(d, pc)
    tr, va, pr = (d.iloc[i].reset_index(drop=True) for i in (part.entrenamiento, part.validacion, part.prueba))
    # comprobación: mismas filas que las predicciones guardadas del protocolo
    pv = pd.read_csv(R / "predicciones_validacion.csv", parse_dates=["date"])
    pp = pd.read_csv(R / "predicciones_prueba.csv", parse_dates=["date"])
    for a, b, nom in ((va, pv, "validación"), (pr, pp, "prueba")):
        assert len(a) == len(b) and (a["date"].values == b["date"].values).all() and \
            np.allclose(a["y_spi3"], b["y_spi3"]), f"{sis} h{h}: {nom} no coincide"
    # validación cruzada con los mismos pliegues
    cc = ConfigCV(**{k: v for k, v in cp["cv"].items() if k in ConfigCV.__dataclass_fields__}, horizonte=pc.horizonte,
                  embargo=pc.embargo)
    pl = VentanaExpansiva(tr["date"].to_numpy(), tr["target_date"].to_numpy(), cc).pliegues_
    cv = [rmse(tr.y_spi3.iloc[v], regresion_lineal().fit(tr[preds].iloc[t], tr.y_spi3.iloc[t]).predict(tr[preds].iloc[v]))
          for t, v in pl]
    cv_prot = pd.read_csv(R / "cv_rmse_pliegues.csv", index_col=0)
    assert len(cv_prot) == len(pl)
    # validación (entrena con 1981–2008) y prueba (entrena con 1981–2014), como los demás modelos
    m_tr = regresion_lineal().fit(tr[preds], tr.y_spi3)
    pv["pred_lineal"] = m_tr.predict(va[preds])
    trva = pd.concat([tr, va], ignore_index=True)
    m_f = regresion_lineal().fit(trva[preds], trva.y_spi3)
    pp["pred_lineal"] = m_f.predict(pr[preds])
    pp.to_csv(OUT / f"predicciones_prueba_{sis}_h{h}.csv", index=False)
    coefs.append(pd.Series(m_f.named_steps["ols"].coef_, index=preds, name=f"{sis}_h{h}"))
    # calificación frente al juez (SPI-3 de PISCOp) en la prueba
    q = pp.dropna(subset=["y_juez"])
    Lc = q.assign(_l=q.y_juez ** 2).groupby("date")["_l"].mean()
    Lo = perd(q, "persistencia_operativa", "y_juez", h)
    Lg = perd(q, f"pred_{ganador}", "y_juez", h)
    for mod in ["lineal"] + MODELOS:
        col = f"pred_{mod}"
        L = perd(q, col, "y_juez", h)
        f = {"sistema": sis, "h": h, "modelo": mod, "ganador": mod == ganador,
             "rmse_cv": float(np.mean(cv)) if mod == "lineal" else float(cv_prot[mod].mean()),
             "rmse_validacion": rmse(pv.y_spi3, pv[col]),
             "rmse_prueba_objetivo": rmse(pp.y_spi3, pp[col]),
             "rmse_prueba_juez": rmse(q.y_juez, q[col]), "ss_juez": ss(q.y_juez.to_numpy(), q[col].to_numpy()),
             "p_dm_vs_clim": E.diebold_mariano(L.reset_index(drop=True), Lc.reset_index(drop=True), h)["p"],
             "p_dm_vs_pers_oper": E.diebold_mariano(L.reset_index(drop=True), Lo.reset_index(drop=True), h)["p"],
             "p_dm_vs_ganador": (E.diebold_mariano(L.reset_index(drop=True), Lg.reset_index(drop=True), h)["p"]
                                 if mod != ganador else np.nan),
             "fechas_prueba": int(len(L))}
        if mod == "lineal":
            ic = E.bootstrap_bloques(q, lambda x: ss(x.y_juez.to_numpy(), x[col].to_numpy()), 1000, 12, semilla=42)
            f["ss_juez_ic95"] = [round(float(v), 4) for v in ic]
            f["rmse_cv_pliegues"] = [round(v, 4) for v in cv]
            f["rmse_cv_de"] = float(np.std(cv, ddof=1))
            ic_r = E.bootstrap_bloques(q, lambda x: rmse(x.y_juez, x[col]), 1000, 12, semilla=42)
            f["rmse_prueba_juez_ic95"] = [round(float(v), 4) for v in ic_r]
            f["r_juez"] = float(np.corrcoef(q.y_juez, q[col])[0, 1])
            # lineal frente a cada uno de los cinco modelos, con Holm entre las cinco comparaciones
            pm = {m: E.diebold_mariano(L.reset_index(drop=True), perd(q, f"pred_{m}", "y_juez", h).reset_index(drop=True),
                                       h)["p"] for m in MODELOS}
            f["p_dm_vs_modelos"] = {m: round(v, 4) for m, v in pm.items()}
            f["p_holm_vs_modelos"] = {m: round(v, 4) for m, v in E.holm(pm).items()}
            # Holm frente a la climatología entre los seis modelos (cinco del protocolo + lineal)
            pc6 = {m: E.diebold_mariano(perd(q, f"pred_{m}", "y_juez", h).reset_index(drop=True),
                                        Lc.reset_index(drop=True), h)["p"] for m in ["lineal"] + MODELOS}
            f["p_holm_vs_clim_6"] = {m: round(v, 4) for m, v in E.holm(pc6).items()}
        filas.append(f)
    print(f"{sis} h{h}: ganador {ganador}; filas val/prueba {len(va)}/{len(pr)}; pliegues {len(pl)}")

T = pd.DataFrame(filas)
T.to_csv(OUT / "linea_base_regresion.csv", index=False)
pd.concat(coefs, axis=1).to_csv(OUT / "coeficientes_regresion_escalados.csv")
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 20)
print(T.drop(columns=["rmse_cv_pliegues", "p_dm_vs_modelos", "p_holm_vs_modelos", "p_holm_vs_clim_6"]).round(3).to_string())
for _, r in T[T.modelo == "lineal"].iterrows():
    print(r.sistema, r.h, "DE cv", round(r.rmse_cv_de, 3), "IC rmse", r.rmse_prueba_juez_ic95, "r", round(r.r_juez, 3))
    print("   p vs modelos", r.p_dm_vs_modelos, "\n   holm", r.p_holm_vs_modelos, "\n   holm clim 6", r.p_holm_vs_clim_6)
