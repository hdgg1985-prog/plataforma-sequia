"""Mejoras para los horizontes de 3 y 6 meses (pasos 1–3 del plan, 2026-11-16).

Pregunta: ¿se puede pronosticar con habilidad (mejor que la climatología) la lluvia de la TEMPORADA DE LLUVIAS
a 3 y 6 meses si (1) se agrega el índice de El Niño costero, (2) se entrena con todas las celdas PISCOp de la región
y (3) se pronostica la probabilidad de terciles (seco / normal / lluvioso) en lugar de un valor de SPI?

* Objetivo: tercil del SPI-3 de PISCOp v3.0 en el mes objetivo t+h (umbrales ±0,4307 = percentiles 33/67 de la
  normal estándar), sólo meses objetivo enero–abril (ventanas NDE, DEF, EFM, FMA: el núcleo de la temporada).
* Entradas operativas (causales, disponibles al cierre del mes t): lluvia CHIRPS de la celda (rezagos, sumas, SPI),
  ONI de la estación que TERMINA en t (centrada en t−1), Niño 1+2 ERSST v5 (anomalía en t, media móvil t−2..t tipo
  ICEN y tendencia), estacionalidad, latitud, longitud y lluvia media PISCOp 1981–2014 de la celda.
* Partición: entrenamiento con meses objetivo < 2015; validación interna (selección del modelo) con objetivos
  2009–2014; prueba independiente con meses de emisión 2015–2024. SPI ajustados sólo con 1981–2014.
* Evaluación: RPS y RPSS frente a la climatología (1/3, 1/3, 1/3); AUC de «seco» y «lluvioso»; Diebold–Mariano (HAC +
  HLN) sobre el RPS medio por fecha frente a la climatología, corrección de Holm; IC95 de RPSS por bootstrap de años.

  .venv/Scripts/python.exe scripts/mejora_h3h6/experimento_terciles.py
Sólo datos locales (PISCOp CSV, caché CHIRPS, índices ERSST/ONI en datasets/raw). Salidas en artifacts/mejora_h3h6/.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
import warnings; warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from ml.data.public_sources import SEASON_CENTER
from ml.data.stations import STATION_BY_CODE
from ml.evaluation.stats_tests import diebold_mariano, holm
from ml.preprocessing.spi import SPICalculator

RAW = ROOT / "datasets/raw"; OUT = ROOT / "artifacts/mejora_h3h6"; OUT.mkdir(parents=True, exist_ok=True)
PUNTOS = ["ASC", "BOL", "CAS", "CHE", "HUA", "TAY", "TRU", "VIR"]          # los 8 puntos de la plataforma
T1 = pd.Timestamp("2015-01-01")                                             # inicio de la prueba
FIT_END = "2014-12-01"
Q = 0.4307                                                                  # terciles de la normal estándar
RAINY = {1, 2, 3, 4}
SEED = 42
t0 = time.time()


def log(m):
    print(f"[{time.time() - t0:6.0f} s] {m}")


# ------------------------------------------------------------------ 1. celdas, lluvia PISCOp y CHIRPS
pis = pd.read_csv(ROOT / "datasets/PISCOp.csv", parse_dates=["month"]).dropna()
win = json.loads((RAW / "chirps/ventana.json").read_text(encoding="utf-8"))
a0, _, c0, _, e0, f0 = win["transform"]; H, W = win["shape"]
lat_c = f0 + (np.arange(H) + 0.5) * e0; lon_c = c0 + (np.arange(W) + 0.5) * a0
cells = pis[["grid_latitude", "grid_longitude"]].drop_duplicates()
cells = cells[(cells.grid_latitude - 0.05 >= lat_c.min() - 0.026) & (cells.grid_latitude + 0.05 <= lat_c.max() + 0.026)
              & (cells.grid_longitude - 0.05 >= lon_c.min() - 0.026) & (cells.grid_longitude + 0.05 <= lon_c.max() + 0.026)]
cells = cells.reset_index(drop=True)
cells["cell"] = [f"C{la:+.2f}{lo:+.2f}" for la, lo in zip(cells.grid_latitude, cells.grid_longitude)]
# celda de cada punto de la plataforma (la misma regla que la versión 7: la más cercana)
pt_cell = {}
for c in PUNTOS:
    s = STATION_BY_CODE[c]
    d = np.hypot(cells.grid_latitude - s["latitude"], (cells.grid_longitude - s["longitude"]) * np.cos(np.radians(s["latitude"])))
    pt_cell[cells.loc[d.idxmin(), "cell"]] = c
months = pd.date_range("1981-01-01", "2024-12-01", freq="MS")
stack = np.stack([np.load(RAW / f"chirps/chirps_{t.year}_{t.month:02d}.npy") for t in months])     # (meses, H, W)
rows = []
for r in cells.itertuples():
    ii = np.where(np.abs(lat_c - r.grid_latitude) < 0.05 + 1e-6)[0]; jj = np.where(np.abs(lon_c - r.grid_longitude) < 0.05 + 1e-6)[0]
    v = np.nanmean(stack[:, ii][:, :, jj].reshape(len(months), -1), axis=1)                        # media de los 2×2 píxeles
    rows.append(pd.DataFrame({"station_code": r.cell, "date": months, "precip_mm": v}))
ch = pd.concat(rows, ignore_index=True).dropna()
pis = pis.merge(cells[["grid_latitude", "grid_longitude", "cell"]], on=["grid_latitude", "grid_longitude"])
pp = pis.rename(columns={"cell": "station_code", "month": "date", "precipitation_mm_month": "precip_mm"})[["station_code", "date", "precip_mm"]]
log(f"{len(cells)} celdas PISCOp con CHIRPS; puntos de la plataforma → {pt_cell}")

# ------------------------------------------------------------------ 2. SPI (ajuste 1981–2014) y predictores
spi_ch = SPICalculator(scales=(1, 3, 6, 12)).fit(ch[ch.date <= FIT_END]).transform(ch)
spi_pi = SPICalculator(scales=(3,)).fit(pp[pp.date <= FIT_END]).transform(pp)[["station_code", "date", "spi3"]].rename(columns={"spi3": "spi3_piscop"})
clim = pp[pp.date <= FIT_END].groupby("station_code")["precip_mm"].mean().mul(12).pipe(np.log1p).rename("clim_log")
log("SPI calculados")

oni = []
for line in (RAW / "indices/oni.ascii.txt").read_text(encoding="utf-8").splitlines()[1:]:
    p = line.split()
    if len(p) == 4 and p[0] in SEASON_CENTER:
        oni.append({"date": pd.Timestamp(int(p[1]), SEASON_CENTER[p[0]], 1), "oni_centro": float(p[3])})
oni = pd.DataFrame(oni).sort_values("date")
oni["oni"] = oni["oni_centro"].shift(1)       # causal: en t se conoce la estación que TERMINA en t (centro t−1)
nino = []
for line in (RAW / "indices/ersst5.nino.mth.91-20.ascii").read_text(encoding="utf-8").splitlines()[1:]:
    p = line.split()
    if len(p) >= 10:
        nino.append({"date": pd.Timestamp(int(p[0]), int(p[1]), 1), "n12": float(p[3]), "n34": float(p[9])})
nino = pd.DataFrame(nino).sort_values("date")
nino["n12_3m"] = nino["n12"].rolling(3).mean()               # tipo ICEN, pero móvil hacia atrás (sin datos futuros)
nino["n12_d3"] = nino["n12"] - nino["n12"].shift(3)
idx = oni.merge(nino, on="date", how="outer").sort_values("date")
idx["oni_l3"] = idx["oni"].shift(3); idx["oni_d3"] = idx["oni"] - idx["oni_l3"]

df = spi_ch.sort_values(["station_code", "date"]).reset_index(drop=True)
g = df.groupby("station_code", group_keys=False)
df["p_log"] = np.log1p(df["precip_mm"].clip(lower=0))
df["p_log_l1"] = g["p_log"].shift(1); df["p_log_l2"] = g["p_log"].shift(2)
for k in (3, 6, 12):
    df[f"p_sum{k}"] = np.log1p(g["precip_mm"].apply(lambda s, k=k: s.rolling(k, min_periods=k).sum()))
df["spi3_l1"] = g["spi3"].shift(1); df["spi3_l2"] = g["spi3"].shift(2)
df = df.merge(idx[["date", "oni", "oni_centro", "oni_l3", "oni_d3", "n12", "n12_3m", "n12_d3", "n34"]], on="date", how="left")
df = df.merge(cells.rename(columns={"cell": "station_code", "grid_latitude": "lat", "grid_longitude": "lon"}), on="station_code")
df = df.merge(clim, left_on="station_code", right_index=True)
df["m_sin"] = np.sin(2 * np.pi * df.date.dt.month / 12); df["m_cos"] = np.cos(2 * np.pi * df.date.dt.month / 12)

BASE = ["p_log", "p_log_l1", "p_log_l2", "p_sum3", "p_sum6", "p_sum12", "spi1", "spi3", "spi6", "spi12", "spi3_l1", "spi3_l2",
        "oni", "oni_l3", "oni_d3", "m_sin", "m_cos", "tm_sin", "tm_cos", "lat", "lon", "clim_log"]
COSTERO = ["n12", "n12_3m", "n12_d3"]


def table(h: int) -> pd.DataFrame:
    t = df.copy()
    t["target_date"] = t["date"] + pd.DateOffset(months=h)
    t["tm_sin"] = np.sin(2 * np.pi * t.target_date.dt.month / 12); t["tm_cos"] = np.cos(2 * np.pi * t.target_date.dt.month / 12)
    t = t.merge(spi_pi.rename(columns={"date": "target_date"}), on=["station_code", "target_date"], how="left")
    t = t[t.target_date.dt.month.isin(RAINY)].dropna(subset=["spi3_piscop"])
    t["y"] = np.where(t.spi3_piscop <= -Q, 0, np.where(t.spi3_piscop > Q, 2, 1))
    return t


# ------------------------------------------------------------------ 3. modelos y métricas
def rps(P: np.ndarray, y: np.ndarray) -> np.ndarray:
    O = np.eye(3)[y]; return ((np.cumsum(P, 1)[:, :2] - np.cumsum(O, 1)[:, :2]) ** 2).sum(1) / 2


CLIM = np.full(3, 1 / 3)


def fit_models(tr: pd.DataFrame, feats: list[str]):
    """Selecciona entre regresión logística multinomial y XGBoost con los objetivos 2009–2014 (sin mirar la prueba)."""
    va = tr.target_date >= "2009-01-01"
    X, y = tr[feats].astype(float), tr["y"].to_numpy()
    med = X[~va].median()
    cands = {
        "logistica": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)),
        "xgboost": lambda: XGBClassifier(objective="multi:softprob", num_class=3, n_estimators=400, learning_rate=0.03, max_depth=3,
                                         min_child_weight=50 if len(tr) > 20000 else 5, subsample=0.8, colsample_bytree=0.8,
                                         reg_lambda=5.0, random_state=SEED, n_jobs=4, eval_metric="mlogloss"),
    }
    scores = {}
    for name, mk in cands.items():
        m = mk().fit(X[~va].fillna(med), y[~va])
        scores[name] = float(rps(m.predict_proba(X[va].fillna(med)), y[va]).mean())
    best = min(scores, key=scores.get)
    med_all = X.median()
    model = cands[best]().fit(X.fillna(med_all), y)
    return model, med_all, best, scores


def evaluate(te: pd.DataFrame, P: np.ndarray, h: int, label: str, where: str) -> tuple[dict, pd.Series]:
    y = te["y"].to_numpy(); r_m, r_c = rps(P, y), rps(np.tile(CLIM, (len(y), 1)), y)
    dates = te["date"].to_numpy()
    lm, lc = pd.Series(r_m).groupby(dates).mean(), pd.Series(r_c).groupby(dates).mean()
    dm = diebold_mariano(lm.to_numpy(), lc.to_numpy(), h=h)
    yrs = te["date"].dt.year.to_numpy(); uy = np.unique(yrs); rng = np.random.default_rng(SEED); bs = []
    for _ in range(1000):
        pick = rng.choice(uy, len(uy)); m = np.concatenate([np.where(yrs == u)[0] for u in pick])
        bs.append(1 - r_m[m].mean() / r_c[m].mean())
    enso = (te["oni"].abs() >= 0.5).to_numpy()
    out = {"configuracion": label, "evaluado_en": where, "h": h, "filas": len(te), "fechas": len(lm),
           "RPSS": 1 - r_m.mean() / r_c.mean(), "IC95_RPSS": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
           "AUC_seco": roc_auc_score(y == 0, P[:, 0]), "AUC_lluvioso": roc_auc_score(y == 2, P[:, 2]),
           "RPSS_ENSO_activo": 1 - r_m[enso].mean() / r_c[enso].mean() if enso.any() else np.nan,
           "RPSS_ENSO_neutro": 1 - r_m[~enso].mean() / r_c[~enso].mean() if (~enso).any() else np.nan,
           "p_DM_vs_clim": dm["p_valor"]}
    return out, pd.Series(r_m, index=te.index)


CONFIGS = [  # (nombre, entrenar con, predictores)
    ("C0 · 8 puntos · base", "puntos", BASE),
    ("C1 · 8 puntos · + Niño 1+2", "puntos", BASE + COSTERO),
    ("C2 · todas las celdas · base", "celdas", BASE),
    ("C3 · todas las celdas · + Niño 1+2", "celdas", BASE + COSTERO),
    ("C3* · igual que C3 con el ONI centrado (fuga de 1 mes, como la plataforma)", "celdas", [f if f != "oni" else "oni_centro" for f in BASE] + COSTERO),
]
res, sel, preds = [], {}, []
for h in (1, 3, 6):
    t = table(h)
    tr_all = t[t.target_date < T1]; te_all = t[(t.date >= T1) & (t.date <= "2024-12-01")]
    te_pts = te_all[te_all.station_code.isin(pt_cell)]
    log(f"h={h}: entrenamiento {len(tr_all)} filas ({tr_all.station_code.nunique()} celdas), prueba {len(te_all)} filas; "
        f"terciles en prueba (puntos) {np.bincount(te_pts.y, minlength=3).tolist()}")
    for name, who, feats in CONFIGS:
        if name.startswith("C3*") and h == 1:
            continue
        tr = tr_all[tr_all.station_code.isin(pt_cell)] if who == "puntos" else tr_all
        model, med, best, sc = fit_models(tr, feats)
        sel[f"{name} | h={h}"] = {"modelo": best, "RPS_validacion": sc}
        P = model.predict_proba(te_pts[feats].astype(float).fillna(med))
        o, _ = evaluate(te_pts, P, h, name, "8 puntos"); o["modelo"] = best; res.append(o)
        preds.append(te_pts[["station_code", "date", "target_date", "y", "oni"]].assign(h=h, configuracion=name, p_seco=P[:, 0], p_normal=P[:, 1], p_lluvioso=P[:, 2]))
        if who == "celdas":
            P2 = model.predict_proba(te_all[feats].astype(float).fillna(med))
            o2, _ = evaluate(te_all, P2, h, name, f"todas las celdas ({te_all.station_code.nunique()})"); o2["modelo"] = best; res.append(o2)
        log(f"   {name}: {best}, RPSS (8 puntos) = {o['RPSS']:+.3f}")

R = pd.DataFrame(res)
main = R[(R.evaluado_en == "8 puntos") & ~R.configuracion.str.startswith("C3*") & (R.h > 1)]
adj = holm(dict(main["p_DM_vs_clim"].items()))
R["p_holm"] = [adj.get(i, np.nan) for i in R.index]
R.round(4).to_csv(OUT / "resultados_terciles.csv", index=False, encoding="utf-8")
pd.concat(preds).to_csv(OUT / "predicciones_prueba_puntos.csv", index=False, encoding="utf-8")
json.dump({"seleccion_modelo_validacion": sel, "celdas": int(len(cells)), "puntos_celda": pt_cell,
           "nota": "Holm sobre las comparaciones con la climatología de h = 3 y 6 evaluadas en los 8 puntos (C0–C3)."},
          open(OUT / "resumen.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60)
cols = ["configuracion", "evaluado_en", "h", "modelo", "filas", "RPSS", "IC95_RPSS", "AUC_seco", "AUC_lluvioso",
        "RPSS_ENSO_activo", "RPSS_ENSO_neutro", "p_DM_vs_clim", "p_holm"]
print(R[cols].round(3).to_string(index=False))
log("listo")
