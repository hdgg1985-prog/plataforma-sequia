"""Complemento h = 1: cada sistema frente a la climatología (DM + Holm) y desglose costa / sierra, referencia SPI-3 PISCOp."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.stdout.reconfigure(encoding="utf-8")
import warnings; warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from backend.core.database import session_scope
from backend.services.datasets import load_observations
from ml.data.stations import STATION_BY_CODE
from ml.evaluation.stats_tests import diebold_mariano, holm
from ml.preprocessing.spi import SPICalculator

EXP = ROOT / "artifacts/experimentos"; OUT = ROOT / "artifacts/evaluacion_piscop/comparacion"
with session_scope() as db:
    po = load_observations(db, 7)[["station_code", "date", "precip_mm"]]
spi = SPICalculator(scales=(3,)).fit(po[po.date < "2015-01-01"]).transform(po)[["station_code", "date", "spi3"]]
ref = spi.rename(columns={"date": "target_date", "spi3": "y_ref"})
pc = float((spi[spi.date < "2015-01-01"]["spi3"] <= -1).mean())
SYS = {"regresion": {"NASA": 5, "B": 14, "D": 15}, "clasificacion": {"NASA": 8, "B": 18, "D": 19}}
rows, tests = [], []
for task, systems in SYS.items():
    for k, eid in systems.items():
        r = json.loads((EXP / f"exp_{eid:04d}/resultados.json").read_text(encoding="utf-8")); w = r["seleccion"]["ganador"]
        d = pd.read_csv(EXP / f"exp_{eid:04d}/prueba_predicciones.csv", parse_dates=["date", "target_date"]).merge(ref, on=["station_code", "target_date"])
        d = d.dropna(subset=["y_ref"]); p = d[w].to_numpy(float); y = d["y_ref"].to_numpy(); ev = (y <= -1).astype(int)
        loss = (p - y) ** 2 if task == "regresion" else (p - ev) ** 2
        clim = y ** 2 if task == "regresion" else (pc - ev) ** 2
        res = diebold_mariano(pd.Series(loss).groupby(d["date"].to_numpy()).mean().to_numpy(),
                              pd.Series(clim).groupby(d["date"].to_numpy()).mean().to_numpy(), h=1)
        tests.append({"tarea": task, "sistema": k, "mejora_vs_climatologia_%": round(100 * (1 - loss.mean() / clim.mean()), 1),
                      "p": res["p_valor"]})
        reg = d["station_code"].map(lambda c: STATION_BY_CODE[c]["region_type"])
        for zona in ("costa", "sierra"):
            m = (reg == zona).to_numpy()
            if task == "regresion":
                rows.append({"tarea": task, "sistema": k, "zona": zona, "rmse": np.sqrt(np.mean(loss[m])), "rmse_climatologia": np.sqrt(np.mean(clim[m])),
                             "r": np.corrcoef(p[m], y[m])[0, 1]})
            else:
                rows.append({"tarea": task, "sistema": k, "zona": zona, "brier": loss[m].mean(), "brier_climatologia": clim[m].mean(),
                             "auc": roc_auc_score(ev[m], p[m]) if 0 < ev[m].sum() < m.sum() else np.nan})
T = pd.DataFrame(tests); adj = holm(dict(T["p"].items())); T["p_holm"] = [adj[i] for i in T.index]
Z = pd.DataFrame(rows)
T.round(4).to_csv(OUT / "h1_vs_climatologia.csv", index=False, encoding="utf-8"); Z.round(3).to_csv(OUT / "h1_costa_sierra.csv", index=False, encoding="utf-8")
print(T.round(4).to_string(index=False)); print(); print(Z.round(3).to_string(index=False))
