"""¿Sirve derivar la probabilidad de sequía a 1 mes del pronóstico de SPI-3 (opción D) en lugar del clasificador?

P(sequía) = Φ((−1 − ŷ) / σ), con σ = desviación de los residuos fuera de muestra (OOF) de la validación cruzada del
modelo de regresión D (experimento 15); nada de la prueba interviene en σ. Se compara con el clasificador D
(experimento 19) y con la climatología en las mismas filas, contra la sequía observada por PISCOp (SPI-3 ≤ −1).
También se descompone el Brier en discriminación (AUC) y calibración, y se cuentan los episodios de sequía.

  .venv/Scripts/python.exe scripts/evaluacion_piscop/probabilidad_desde_regresion.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.stdout.reconfigure(encoding="utf-8")
import warnings; warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import average_precision_score, roc_auc_score

from ml.evaluation.stats_tests import diebold_mariano, holm

EXP = ROOT / "artifacts/experimentos"; OUT = ROOT / "artifacts/evaluacion_piscop/comparacion"
r15 = json.loads((EXP / "exp_0015/resultados.json").read_text(encoding="utf-8")); w15 = r15["seleccion"]["ganador"]
r19 = json.loads((EXP / "exp_0019/resultados.json").read_text(encoding="utf-8")); w19 = r19["seleccion"]["ganador"]
oof = pd.read_csv(EXP / "exp_0015/oof_predicciones.csv").dropna(subset=[w15])
sigma = float(np.std(oof["y"] - oof[w15]))
reg = pd.read_csv(EXP / "exp_0015/prueba_predicciones.csv", parse_dates=["date", "target_date"])
cls = pd.read_csv(EXP / "exp_0019/prueba_predicciones.csv", parse_dates=["date", "target_date"])
d = reg[["station_code", "date", "target_date", "y", w15]].rename(columns={"y": "spi_obs", w15: "spi_pred"}).merge(
    cls[["station_code", "date", w19]].rename(columns={w19: "p_clasif"}), on=["station_code", "date"])
d["ev"] = (d["spi_obs"] <= -1).astype(int)          # ambos experimentos tienen como objetivo el SPI-3 de PISCOp
d["p_regr"] = norm.cdf((-1 - d["spi_pred"]) / sigma)
pc = float((oof["y"] <= -1).mean())                 # climatología: frecuencia de sequía en el entrenamiento (OOF)
d["p_clim"] = pc
rows, losses = [], {}
for name, col in (("Clasificador D (SVM, exp. 19)", "p_clasif"), ("Probabilidad desde el SPI-3 D (exp. 15)", "p_regr"), ("Climatología", "p_clim")):
    p, y = d[col].to_numpy(), d["ev"].to_numpy()
    losses[name] = (p - y) ** 2
    bins = pd.qcut(p, 5, duplicates="drop") if p.std() > 0 else None
    rel = float(np.mean([(g[col].mean() - g["ev"].mean()) ** 2 for _, g in d.groupby(bins)])) if bins is not None else 0.0
    rows.append({"sistema": name, "brier": np.mean(losses[name]), "auc": roc_auc_score(y, p) if p.std() > 0 else 0.5,
                 "ap": average_precision_score(y, p), "prob_media": p.mean(), "frecuencia_real": y.mean(), "error_calibracion_quintiles": rel})
R = pd.DataFrame(rows)
dates = d["date"].to_numpy(); tests = {}
for a in ("Clasificador D (SVM, exp. 19)", "Probabilidad desde el SPI-3 D (exp. 15)"):
    r = diebold_mariano(pd.Series(losses[a]).groupby(dates).mean().to_numpy(), pd.Series(losses["Climatología"]).groupby(dates).mean().to_numpy(), h=1)
    tests[f"{a} vs climatología"] = r["p_valor"]
r = diebold_mariano(pd.Series(losses["Probabilidad desde el SPI-3 D (exp. 15)"]).groupby(dates).mean().to_numpy(),
                    pd.Series(losses["Clasificador D (SVM, exp. 19)"]).groupby(dates).mean().to_numpy(), h=1)
tests["Probabilidad desde el SPI-3 vs clasificador"] = r["p_valor"]
adj = holm(tests)
T = pd.DataFrame([{"comparacion": k, "p": v, "p_holm": adj[k]} for k, v in tests.items()])
# episodios: meses con sequía en algún punto y rachas consecutivas
mes = d.groupby("target_date")["ev"].sum()
racha = (mes > 0).astype(int); episodios = int(((racha.diff() == 1) | ((racha == 1) & (racha.index == racha.index.min()))).sum())
info = {"sigma_oof": round(sigma, 3), "filas": len(d), "fechas": int(d["date"].nunique()), "casos_sequia": int(d["ev"].sum()),
        "meses_con_sequia_en_algun_punto": int((mes > 0).sum()), "episodios_de_meses_consecutivos": episodios}
R.round(4).to_csv(OUT / "prob_sequia_desde_regresion.csv", index=False, encoding="utf-8")
T.round(4).to_csv(OUT / "prob_sequia_pruebas.csv", index=False, encoding="utf-8")
print(json.dumps(info, ensure_ascii=False)); print(R.round(4).to_string(index=False)); print(T.round(4).to_string(index=False))
