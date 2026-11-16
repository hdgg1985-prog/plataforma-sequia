"""Disponibilidad hídrica – Fase 2: pronóstico del caudal mensual a 1, 2 y 3 meses en las estaciones de ANA.

Diseño (fijado antes de ver resultados):
* Objetivo: log(1 + Q) en el mes t+h (Q en m³/s); se informa también en m³/s.
* Predictores causales (al cierre del mes t): caudal observado (t, t−1, t−2, media de 3 meses, anomalía estandarizada),
  lluvia media de cuenca CHIRPS (t, t−1, t−2, sumas 3/6/12 y anomalías), ONI de la estación que termina en t y su
  tendencia, Niño 1+2 (ERSST v5: anomalía en t y media móvil t−2..t), estacionalidad del mes de emisión y del objetivo,
  y para el Santa la anomalía de temperatura NASA POWER de la celda de Santiago de Chuco (deshielo).
* Sistema evaluado: VOTACIÓN (promedio) de Ridge, Random Forest, XGBoost y SVR-RBF, elegida de antemano para no
  seleccionar a posteriori; los modelos individuales se informan como referencia.
* Referencias: climatología (media de log Q del mes objetivo en el entrenamiento) y persistencia de la anomalía
  estandarizada (el río sigue «como va»: misma anomalía z del mes t trasladada al mes objetivo).
* Evaluación: pronósticos de origen móvil por año (entrenar con objetivos anteriores al año Y, pronosticar las
  emisiones del año Y), Y desde 2001; climatologías y escalas se calculan sólo con el entrenamiento de cada pliegue.
* Pruebas: Diebold–Mariano (HAC + HLN) sobre el error² de log Q por fecha, frente a cada referencia; Holm sobre todas
  las comparaciones. Regla: pasa a producción sólo si supera a AMBAS referencias con p de Holm < 0,05.
* Caudal bajo: Q(t+h) ≤ P20 del mes objetivo (entrenamiento); probabilidad derivada del pronóstico,
  Φ((log P20 − ŷ)/σ), con σ = RMSE en una validación interna (últimos 5 años del entrenamiento).

  .venv/Scripts/python.exe scripts/disponibilidad/fase2_experimentos.py
Salidas en artifacts/disponibilidad/fase2/ (datos derivados de ANA: uso interno).
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
import warnings; warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor

from backend.core.database import session_scope
from ml.data.cuencas import GAUGES, basin_rain, observed_flow, update_chirps
from ml.data.public_sources import SEASON_CENTER, power_payload_to_df
from ml.evaluation.stats_tests import diebold_mariano, holm

RAW = ROOT / "datasets/raw"; OUT = ROOT / "artifacts/disponibilidad/fase2"; OUT.mkdir(parents=True, exist_ok=True)
HORIZONS, FIRST_TEST, SEED, MIN_TRAIN_YEARS = (1, 2, 3), 2001, 42, 8
t0 = time.time()
log = lambda m: print(f"[{time.time() - t0:5.0f} s] {m}")

# ------------------------------------------------------------------ datos
with session_scope() as db:
    q, hmeta = observed_flow(db)
months = update_chirps(RAW, "1981-01-01", "2026-12-01", download=False)
rain = basin_rain(RAW, months)
log(f"caudal: {hmeta.name}; lluvia CHIRPS por cuenca {months[0].date()}–{months[-1].date()}")

oni = []
for line in (RAW / "indices/oni.ascii.txt").read_text(encoding="utf-8").splitlines()[1:]:
    p = line.split()
    if len(p) == 4 and p[0] in SEASON_CENTER:
        oni.append({"date": pd.Timestamp(int(p[1]), SEASON_CENTER[p[0]], 1), "oni_c": float(p[3])})
oni = pd.DataFrame(oni).sort_values("date"); oni["oni"] = oni["oni_c"].shift(1); oni["oni_d3"] = oni["oni"] - oni["oni"].shift(3)
nino = []
for line in (RAW / "indices/ersst5.nino.mth.91-20.ascii").read_text(encoding="utf-8").splitlines()[1:]:
    p = line.split()
    if len(p) >= 10:
        nino.append({"date": pd.Timestamp(int(p[0]), int(p[1]), 1), "n12": float(p[3])})
nino = pd.DataFrame(nino).sort_values("date"); nino["n12_3m"] = nino["n12"].rolling(3).mean()
tsch = power_payload_to_df(json.loads((RAW / "nasa_power/power_SCH.json").read_text(encoding="utf-8")), "SCH")[["date", "t2m_c"]]
tsch["t_anom"] = tsch["t2m_c"] - tsch.groupby(tsch.date.dt.month)["t2m_c"].transform("mean")

BASE = ["lq", "lq1", "lq2", "lq3m", "lr", "lr1", "lr2", "lr3", "lr6", "lr12", "oni", "oni_d3", "n12", "n12_3m",
        "m_sin", "m_cos", "tm_sin", "tm_cos"]
ANOM = ["zq", "zr3"]       # anomalías con climatología del pliegue


def panel(code: str) -> pd.DataFrame:
    g = q[q.station_code == code].set_index("date")["caudal_m3s"].asfreq("MS")
    d = pd.DataFrame({"q": g}).join(rain[rain.station_code == code].set_index("date")["lluvia_cuenca_mm"].rename("r"), how="outer")
    d = d.asfreq("MS")
    d["lq"] = np.log1p(d["q"]); d["lq1"] = d["lq"].shift(1); d["lq2"] = d["lq"].shift(2)
    d["lq3m"] = np.log1p(d["q"].rolling(3, min_periods=3).mean())
    d["lr"] = np.log1p(d["r"]); d["lr1"] = d["lr"].shift(1); d["lr2"] = d["lr"].shift(2)
    for k in (3, 6, 12):
        d[f"lr{k}"] = np.log1p(d["r"].rolling(k, min_periods=k).sum())
    d = d.reset_index().rename(columns={"index": "date"})
    d = d.merge(oni[["date", "oni", "oni_d3"]], on="date", how="left").merge(nino[["date", "n12", "n12_3m"]], on="date", how="left")
    if code == "A_CONDORCERRO":
        d = d.merge(tsch[["date", "t_anom"]], on="date", how="left")
    d["m_sin"] = np.sin(2 * np.pi * d.date.dt.month / 12); d["m_cos"] = np.cos(2 * np.pi * d.date.dt.month / 12)
    return d


def with_target(d: pd.DataFrame, h: int) -> pd.DataFrame:
    t = d.copy()
    t["target_date"] = t["date"] + pd.DateOffset(months=h)
    t = t.merge(d[["date", "lq", "q"]].rename(columns={"date": "target_date", "lq": "y", "q": "q_obs"}), on="target_date", how="left")
    t["tm"] = t.target_date.dt.month
    t["tm_sin"] = np.sin(2 * np.pi * t.tm / 12); t["tm_cos"] = np.cos(2 * np.pi * t.tm / 12)
    return t.dropna(subset=["y", "lq"])


def fold_features(tr: pd.DataFrame, te: pd.DataFrame, full: pd.DataFrame):
    """Anomalías y referencias con la climatología del ENTRENAMIENTO del pliegue (sin mirar la prueba)."""
    hist = full[full.date < tr.target_date.max() + pd.DateOffset(months=1)]
    hist = hist[hist.date <= tr.target_date.max()]
    cq = hist.dropna(subset=["lq"]).groupby(hist.date.dt.month)["lq"].agg(["mean", "std"])
    cr = hist.dropna(subset=["lr3"]).groupby(hist.date.dt.month)["lr3"].agg(["mean", "std"])
    p20 = hist.dropna(subset=["q"]).groupby(hist.date.dt.month)["q"].quantile(0.2)
    out = []
    for df in (tr, te):
        df = df.copy(); m = df.date.dt.month
        df["zq"] = (df["lq"] - m.map(cq["mean"])) / m.map(cq["std"])
        df["zr3"] = (df["lr3"] - m.map(cr["mean"])) / m.map(cr["std"])
        df["clim"] = df.tm.map(cq["mean"])
        df["pers"] = df.tm.map(cq["mean"]) + df["zq"] * df.tm.map(cq["std"])
        df["log_p20"] = np.log1p(df.tm.map(p20))
        out.append(df)
    return out


def models():
    return {"ridge": make_pipeline(StandardScaler(), Ridge(alpha=3.0)),
            "rf": RandomForestRegressor(n_estimators=400, min_samples_leaf=5, max_features=0.5, random_state=SEED, n_jobs=4),
            "xgb": XGBRegressor(n_estimators=400, learning_rate=0.03, max_depth=3, subsample=0.8, colsample_bytree=0.8,
                                min_child_weight=3, reg_lambda=3.0, random_state=SEED, n_jobs=4),
            "svr": make_pipeline(StandardScaler(), SVR(C=3.0, epsilon=0.05, gamma="scale"))}


def fit_predict(tr, te, feats):
    X, Xt = tr[feats].astype(float), te[feats].astype(float)
    med = X.median(); X, Xt = X.fillna(med), Xt.fillna(med)
    preds = {n: m.fit(X, tr["y"]).predict(Xt) for n, m in models().items()}
    preds["votacion"] = np.mean(list(preds.values()), axis=0)
    return preds


rows_pred = []
for code, (_, name, sistema) in GAUGES.items():
    full = panel(code)
    feats = BASE + ANOM + (["t_anom"] if code == "A_CONDORCERRO" else [])
    for h in HORIZONS:
        t = with_target(full, h)
        first_year = t.target_date.dt.year.min()
        for Y in range(max(FIRST_TEST, first_year + MIN_TRAIN_YEARS), int(t.date.dt.year.max()) + 1):
            tr = t[t.target_date < pd.Timestamp(Y, 1, 1)]; te = t[t.date.dt.year == Y]
            if len(te) == 0 or tr.target_date.dt.year.nunique() < MIN_TRAIN_YEARS:
                continue
            tr_, te_ = fold_features(tr, te, full)
            # validación interna (últimos 5 años del entrenamiento) para σ del caudal bajo
            inner_cut = pd.Timestamp(Y - 5, 1, 1)
            itr, iva = tr_[tr_.target_date < inner_cut], tr_[tr_.date >= inner_cut]
            sigma = np.nan
            if itr.target_date.dt.year.nunique() >= MIN_TRAIN_YEARS - 2 and len(iva) > 12:
                a, b = fold_features(itr, iva, full)
                sigma = float(np.sqrt(np.mean((fit_predict(a, b, feats)["votacion"] - b["y"]) ** 2)))
            P = fit_predict(tr_, te_, feats)
            rec = te_[["date", "target_date", "tm", "y", "q_obs", "clim", "pers", "log_p20"]].assign(estacion=code, rio=name, h=h, anio_prueba=Y, sigma=sigma)
            for n, v in P.items():
                rec[n] = v
            rows_pred.append(rec)
    log(f"{name}: listo")

D = pd.concat(rows_pred, ignore_index=True).dropna(subset=["clim", "pers"])
D.to_csv(OUT / "predicciones_origen_movil.csv", index=False, encoding="utf-8")


# ------------------------------------------------------------------ métricas y pruebas
def nse(o, s):
    return 1 - np.sum((s - o) ** 2) / np.sum((o - o.mean()) ** 2)


def kge(o, s):
    r = np.corrcoef(o, s)[0, 1]; return 1 - np.sqrt((r - 1) ** 2 + (s.std() / o.std() - 1) ** 2 + (s.mean() / o.mean() - 1) ** 2)


res, tests = [], {}
for (code, h), g in D.groupby(["estacion", "h"]):
    o = g["q_obs"].to_numpy(); y = g["y"].to_numpy(); ev = (g["y"] <= g["log_p20"]).to_numpy()
    seco = g["tm"].isin([6, 7, 8, 9, 10, 11]).to_numpy()
    row = {"estacion": code, "rio": g["rio"].iloc[0], "h": h, "n": len(g), "anios_prueba": int(g.anio_prueba.nunique()),
           "desde": str(g.date.min().date()), "hasta": str(g.date.max().date())}
    for n in ("clim", "pers", "ridge", "rf", "xgb", "svr", "votacion"):
        s_log = g[n].to_numpy(); s = np.expm1(s_log)
        row[f"rmse_log_{n}"] = float(np.sqrt(np.mean((s_log - y) ** 2)))
        if n in ("clim", "pers", "votacion"):
            row[f"NSE_{n}"] = float(nse(o, s)); row[f"KGE_{n}"] = float(kge(o, s))
    v, c, p = (g["votacion"] - g["y"]) ** 2, (g["clim"] - g["y"]) ** 2, (g["pers"] - g["y"]) ** 2
    row["skill_vs_clim"] = float(1 - v.mean() / c.mean()); row["skill_vs_pers"] = float(1 - v.mean() / p.mean())
    row["skill_vs_clim_seco"] = float(1 - v[seco].mean() / c[seco].mean()); row["skill_vs_clim_lluvioso"] = float(1 - v[~seco].mean() / c[~seco].mean())
    sig = g["sigma"].fillna(g["sigma"].median()).to_numpy()
    pb = norm.cdf((g["log_p20"].to_numpy() - g["votacion"].to_numpy()) / sig)
    row["caudal_bajo_casos"] = int(ev.sum()); row["brier_bajo"] = float(np.mean((pb - ev) ** 2)); row["brier_bajo_clim"] = float(np.mean((0.2 - ev) ** 2))
    row["auc_bajo"] = float(roc_auc_score(ev, pb)) if 0 < ev.sum() < len(ev) else np.nan
    dates = g["date"].to_numpy()
    for ref, l in (("clim", c), ("pers", p)):
        r = diebold_mariano(pd.Series(v.to_numpy()).groupby(dates).mean().to_numpy(), pd.Series(l.to_numpy()).groupby(dates).mean().to_numpy(), h=h)
        row[f"p_DM_vs_{ref}"] = r["p_valor"]; tests[(code, h, ref)] = r["p_valor"]
    res.append(row)
R = pd.DataFrame(res)
adj = holm({f"{k[0]}|{k[1]}|{k[2]}": v for k, v in tests.items()})
for ref in ("clim", "pers"):
    R[f"p_holm_vs_{ref}"] = [adj[f"{a}|{b}|{ref}"] for a, b in zip(R.estacion, R.h)]
R["pasa_regla"] = (R.skill_vs_clim > 0) & (R.skill_vs_pers > 0) & (R.p_holm_vs_clim < 0.05) & (R.p_holm_vs_pers < 0.05)
R.round(4).to_csv(OUT / "resultados.csv", index=False, encoding="utf-8")
json.dump({"serie_caudal": hmeta.name, "lluvia": f"CHIRPS {months[0].date()}–{months[-1].date()}", "regla": "superar a climatología y persistencia con p Holm < 0,05",
           "pasan": R[R.pasa_regla][["estacion", "h"]].to_dict("records")}, open(OUT / "resumen.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
pd.set_option("display.width", 260)
cols = ["rio", "h", "n", "anios_prueba", "rmse_log_clim", "rmse_log_pers", "rmse_log_votacion", "NSE_clim", "NSE_pers", "NSE_votacion", "KGE_votacion",
        "skill_vs_clim", "skill_vs_pers", "skill_vs_clim_seco", "skill_vs_clim_lluvioso", "p_holm_vs_clim", "p_holm_vs_pers",
        "caudal_bajo_casos", "brier_bajo", "brier_bajo_clim", "auc_bajo", "pasa_regla"]
print(R[cols].round(3).to_string(index=False))
print("\nRMSE log por modelo:"); print(R[["rio", "h"] + [c for c in R if c.startswith("rmse_log_")]].round(3).to_string(index=False))
log("listo")
