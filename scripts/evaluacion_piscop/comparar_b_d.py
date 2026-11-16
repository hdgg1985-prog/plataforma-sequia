"""Compara producción (NASA POWER), opción B (CHIRPS) y opción D (CHIRPS → objetivo PISCOp) en la prueba 2015–2024.

Referencia común: SPI-3 de PISCOp v3.0 en el mes objetivo (gamma ajustada con datos < 2015, igual que el objetivo de D);
sequía = SPI-3 ≤ −1. PISCOp fue el producto que mejor siguió a los caudales observados (fase 1).
Se usa el modelo GANADOR de cada experimento (el que iría a producción) en las MISMAS filas (punto, fecha).
Pruebas: Diebold–Mariano (HAC + HLN) sobre la pérdida media por fecha (error² o Brier), corrección de Holm.

  .venv/Scripts/python.exe scripts/evaluacion_piscop/comparar_b_d.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")
import warnings; warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from backend.core.database import session_scope
from backend.services.datasets import load_observations
from ml.evaluation.stats_tests import diebold_mariano, holm
from ml.preprocessing.spi import SPICalculator

OUT = ROOT / "artifacts/evaluacion_piscop/comparacion"; OUT.mkdir(parents=True, exist_ok=True)
EXP = ROOT / "artifacts/experimentos"
PROD = {("regresion", 1): 5, ("regresion", 3): 7, ("clasificacion", 1): 8, ("clasificacion", 6): 13}
V_PISCOP, TEST_START = 7, "2015-01-01"
LAB = {"NASA": "Producción (NASA POWER)", "B": "B: CHIRPS", "D": "D: CHIRPS → PISCOp"}

with session_scope() as db:
    po = load_observations(db, V_PISCOP)[["station_code", "date", "precip_mm"]]
spi = SPICalculator(scales=(3,)).fit(po[po.date < pd.Timestamp(TEST_START)]).transform(po)[["station_code", "date", "spi3"]]
ref = spi.rename(columns={"date": "target_date", "spi3": "y_ref"})
pers = spi.rename(columns={"spi3": "pers_piscop"})          # persistencia de PISCOp (no disponible en operación; sólo referencia)

trained = json.loads((ROOT / "artifacts/evaluacion_piscop/entrenamiento.json").read_text(encoding="utf-8"))
runs = {(d["tarea"], d["horizonte"], d["opcion"]): d["experimento"] for d in trained if d["estado"] == "FINALIZADO"}


def load(eid):
    r = json.loads((EXP / f"exp_{eid:04d}/resultados.json").read_text(encoding="utf-8"))
    w = r["seleccion"]["ganador"]
    p = pd.read_csv(EXP / f"exp_{eid:04d}/prueba_predicciones.csv", parse_dates=["date", "target_date"])
    return w, r["modelos"][w].get("umbral"), r["modelos"][w]["prueba_metricas"], p[["station_code", "date", "target_date", "y", "spi3", w]].rename(columns={w: "pred"})


rows, tests, own = [], [], []
for (task, h), pe in PROD.items():
    systems = {"NASA": pe, "B": runs.get((task, h, "B")), "D": runs.get((task, h, "D"))}
    systems = {k: v for k, v in systems.items() if v}
    if len(systems) < 2:
        continue
    data, thr, winners = {}, {}, {}
    for k, eid in systems.items():
        w, t, met, p = load(eid)
        winners[k], thr[k] = w, t
        data[k] = p.merge(ref, on=["station_code", "target_date"], how="left")
        own.append({"tarea": task, "h": h, "sistema": LAB[k], "experimento": eid, "ganador": w,
                    **{m: round(float(v), 3) for m, v in met.items() if isinstance(v, (int, float)) and m in
                       ("rmse", "mae", "corr_pearson", "skill_vs_persistencia", "auc_roc", "average_precision", "brier", "pod_sequia", "far_sequia", "recall", "precision")}})
    keys = set.intersection(*[set(zip(d.station_code, d.date)) for d in data.values()])
    for k in data:
        d = data[k]; d = d[[x in keys for x in zip(d.station_code, d.date)]].dropna(subset=["y_ref"])
        data[k] = d.sort_values(["date", "station_code"]).reset_index(drop=True)
    base = data["NASA"].merge(pers, on=["station_code", "date"], how="left")
    yref = base["y_ref"].to_numpy(); ev = (yref <= -1).astype(int)
    losses = {}
    for k, d in data.items():
        p = d["pred"].to_numpy(float)
        if task == "regresion":
            err = p - yref; losses[k] = err ** 2
            rows.append({"tarea": task, "h": h, "sistema": LAB[k], "n": len(d), "rmse_vs_PISCOp": np.sqrt(np.mean(err ** 2)),
                         "mae_vs_PISCOp": np.mean(np.abs(err)), "r_vs_PISCOp": np.corrcoef(p, yref)[0, 1],
                         "skill_vs_persist_PISCOp": 1 - np.mean(err ** 2) / np.mean((base["pers_piscop"].to_numpy() - yref) ** 2),
                         "pod_sequia": np.mean((p <= -1)[ev == 1]), "far_sequia": np.mean((ev == 0)[p <= -1]) if (p <= -1).any() else np.nan})
        else:
            losses[k] = (p - ev) ** 2
            yhat = p >= thr[k]
            rows.append({"tarea": task, "h": h, "sistema": LAB[k], "n": len(d), "prevalencia_PISCOp": ev.mean(),
                         "auc_vs_PISCOp": roc_auc_score(ev, p), "ap_vs_PISCOp": average_precision_score(ev, p),
                         "brier_vs_PISCOp": np.mean((p - ev) ** 2), "umbral": thr[k],
                         "pod_sequia": yhat[ev == 1].mean(), "far_sequia": (ev[yhat] == 0).mean() if yhat.any() else np.nan})
    if task == "regresion":   # referencias ingenuas
        for nm, col in (("Persistencia PISCOp (referencia, no operativa)", "pers_piscop"),):
            p = base[col].to_numpy(float); err = p - yref
            rows.append({"tarea": task, "h": h, "sistema": nm, "n": len(base), "rmse_vs_PISCOp": np.sqrt(np.nanmean(err ** 2)),
                         "mae_vs_PISCOp": np.nanmean(np.abs(err)), "r_vs_PISCOp": pd.Series(p).corr(pd.Series(yref))})
    if task == "regresion":   # climatología: SPI = 0
        err = -yref
        rows.append({"tarea": task, "h": h, "sistema": "Climatología (SPI = 0)", "n": len(base), "rmse_vs_PISCOp": np.sqrt(np.mean(err ** 2)),
                     "mae_vs_PISCOp": np.mean(np.abs(err))})
    else:                     # climatología: prevalencia de sequía PISCOp en entrenamiento (< 2015)
        pc = float((spi[spi.date < pd.Timestamp(TEST_START)]["spi3"] <= -1).mean())
        rows.append({"tarea": task, "h": h, "sistema": "Climatología (prevalencia < 2015)", "n": len(base), "prevalencia_PISCOp": ev.mean(),
                     "auc_vs_PISCOp": 0.5, "ap_vs_PISCOp": ev.mean(), "brier_vs_PISCOp": np.mean((pc - ev) ** 2), "umbral": pc})
    dates = base["date"].to_numpy()
    for a, b in (("D", "NASA"), ("B", "NASA"), ("D", "B")):
        if a in losses and b in losses:
            la = pd.Series(losses[a]).groupby(dates).mean(); lb = pd.Series(losses[b]).groupby(dates).mean()
            r = diebold_mariano(la.to_numpy(), lb.to_numpy(), h=h)
            tests.append({"tarea": task, "h": h, "comparacion": f"{LAB[a]} vs {LAB[b]}", "dif_perdida_media": r.get("dif_media_perdida"),
                          "estadistico_DM": r["estadistico"], "p": r["p_valor"], "fechas": r["n"]})
T = pd.DataFrame(tests)
if len(T):
    adj = holm({i: p for i, p in T["p"].items()})
    T["p_holm"] = [adj[i] for i in T.index]
    T["gana"] = np.where(T.p_holm < 0.05, np.where(T.dif_perdida_media < 0, "primero", "segundo"), "sin diferencia significativa")
R, O = pd.DataFrame(rows), pd.DataFrame(own)
R.round(3).to_csv(OUT / "metricas_vs_PISCOp.csv", index=False, encoding="utf-8")
T.round(4).to_csv(OUT / "pruebas_DM_holm.csv", index=False, encoding="utf-8")
O.to_csv(OUT / "metricas_objetivo_propio.csv", index=False, encoding="utf-8")
pd.set_option("display.width", 250)
print("Contra la referencia común (SPI-3 de PISCOp en el mes objetivo):"); print(R.round(3).to_string(index=False))
print("\nDiebold–Mariano por fecha + Holm:"); print(T.round(4).to_string(index=False))
print("\nContra el objetivo propio de cada sistema (no comparable entre sistemas):"); print(O.to_string(index=False))
