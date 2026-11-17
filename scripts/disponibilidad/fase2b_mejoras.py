"""Disponibilidad hídrica – Fase 2b: intento de mejora del pronóstico de caudal, con confirmación separada.

DISEÑO FIJADO ANTES DE CORRER (para no ajustar a los datos de prueba):
* Desarrollo: pliegues anuales de origen móvil 2001–2015 → sólo aquí se elige la configuración.
* Confirmación: pliegues 2016–2026, evaluados UNA vez con la configuración elegida. (Advertencia: la fase 2 ya
  mostró el desempeño agregado del sistema original en 2001–2026; las configuraciones nuevas no se han visto.)
* Configuraciones candidatas:
    M0  sistema de la fase 2 (votación sobre log Q).
    M1  objetivo = anomalía estandarizada del log Q en el mes objetivo (la estacionalidad la aporta la climatología),
        predictores también en anomalías + interacción anomalía × estiaje (recesión del caudal base).
    M1c M1 contraído hacia la climatología: ẑ·w, con w ∈ [0, 1] estimado en una validación interna (últimos 5 años
        del entrenamiento); reduce la varianza cuando la señal es débil.
    M2  M1c regional: un solo modelo con los 4 ríos (en anomalías) más indicadores de río.
* Elección: mayor habilidad media frente a la climatología a 1 mes en Santa y Jequetepeque (los ríos operativos)
  durante el desarrollo.
* Hipótesis de confirmación (8 pruebas, Holm): Santa y Jequetepeque × {todos los meses, estiaje jun–nov} × frente a
  {climatología, persistencia}, a 1 mes. Pasa si supera a AMBAS referencias con p de Holm < 0,05.

  .venv/Scripts/python.exe scripts/disponibilidad/fase2b_mejoras.py
Salidas en artifacts/disponibilidad/fase2b/ (datos derivados de ANA: uso interno).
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
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor

from backend.core.database import session_scope
from ml.data.cuencas import GAUGES, basin_rain, observed_flow, update_chirps
from ml.data.public_sources import SEASON_CENTER, power_payload_to_df
from ml.evaluation.stats_tests import diebold_mariano, holm

RAW = ROOT / "datasets/raw"; OUT = ROOT / "artifacts/disponibilidad/fase2b"; OUT.mkdir(parents=True, exist_ok=True)
HORIZONS, SEED, MIN_TRAIN_YEARS = (1, 2, 3), 42, 8
DEV, CONF = range(2001, 2016), range(2016, 2027)
OPERATIVOS = ["A_CONDORCERRO", "A_YONANGORE"]
DRY = {6, 7, 8, 9, 10, 11}
t0 = time.time()
log = lambda m: print(f"[{time.time() - t0:5.0f} s] {m}")

with session_scope() as db:
    q, hmeta = observed_flow(db)
months = update_chirps(RAW, "1981-01-01", "2026-12-01", download=False)
rain = basin_rain(RAW, months)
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


def panel(code):
    g = q[q.station_code == code].set_index("date")["caudal_m3s"].asfreq("MS")
    d = pd.DataFrame({"q": g}).join(rain[rain.station_code == code].set_index("date")["lluvia_cuenca_mm"].rename("r"), how="outer").asfreq("MS")
    d["lq"] = np.log1p(d["q"]); d["lr1"] = np.log1p(d["r"])
    for k in (3, 6, 12):
        d[f"lr{k}"] = np.log1p(d["r"].rolling(k, min_periods=k).sum())
    d = d.reset_index().rename(columns={"index": "date"})
    d = d.merge(oni[["date", "oni", "oni_d3"]], on="date", how="left").merge(nino[["date", "n12", "n12_3m"]], on="date", how="left")
    d = d.merge(tsch[["date", "t_anom"]], on="date", how="left")
    if code != "A_CONDORCERRO":
        d["t_anom"] = 0.0
    d["estacion"] = code
    return d


PANELS = {c: panel(c) for c in GAUGES}


def table(code, h):
    d = PANELS[code]
    t = d.copy(); t["target_date"] = t["date"] + pd.DateOffset(months=h)
    t = t.merge(d[["date", "lq", "q"]].rename(columns={"date": "target_date", "lq": "y", "q": "q_obs"}), on="target_date", how="left")
    t["tm"] = t.target_date.dt.month; t["m"] = t.date.dt.month
    t["tm_sin"] = np.sin(2 * np.pi * t.tm / 12); t["tm_cos"] = np.cos(2 * np.pi * t.tm / 12)
    t["dry_t"] = t.tm.isin(DRY).astype(float)
    return t.dropna(subset=["y", "lq"])


def clim_of(code, last_target):
    """Climatologías (media y desviación por mes calendario) con datos hasta el último objetivo de entrenamiento."""
    d = PANELS[code]; h = d[d.date <= last_target]
    out = {}
    for col in ("lq", "lr1", "lr3", "lr6", "lr12"):
        s = h.dropna(subset=[col]); out[col] = s.groupby(s.date.dt.month)[col].agg(["mean", "std"])
    return out


def add_anoms(df, C):
    df = df.copy()
    z = lambda col, mcol: (df[col] - df[mcol].map(C[col]["mean"])) / df[mcol].map(C[col]["std"])
    df["zq"] = z("lq", "m")
    d = PANELS[df["estacion"].iloc[0]].set_index("date")["lq"]
    for k in (1, 2):
        prev = df["date"] - pd.DateOffset(months=k)
        lqk = prev.map(d); mk = prev.dt.month
        df[f"zq{k}"] = (lqk.to_numpy() - mk.map(C["lq"]["mean"]).to_numpy()) / mk.map(C["lq"]["std"]).to_numpy()
    for col in ("lr1", "lr3", "lr6", "lr12"):
        df["z" + col] = z(col, "m")
    df["zq_dry"] = df["zq"] * df["dry_t"]
    df["mu_t"] = df["tm"].map(C["lq"]["mean"]); df["sd_t"] = df["tm"].map(C["lq"]["std"])
    df["zy"] = (df["y"] - df["mu_t"]) / df["sd_t"]
    df["clim"] = df["mu_t"]; df["pers"] = df["mu_t"] + df["zq"] * df["sd_t"]
    return df


F0 = ["lq", "lr1", "lr3", "lr6", "lr12", "oni", "oni_d3", "n12", "n12_3m", "t_anom", "tm_sin", "tm_cos"]
F1 = ["zq", "zq1", "zq2", "zq_dry", "zlr1", "zlr3", "zlr6", "zlr12", "oni", "oni_d3", "n12", "n12_3m", "t_anom", "tm_sin", "tm_cos", "dry_t"]


def models():
    return [make_pipeline(StandardScaler(), Ridge(alpha=3.0)),
            RandomForestRegressor(n_estimators=300, min_samples_leaf=5, max_features=0.5, random_state=SEED, n_jobs=4),
            XGBRegressor(n_estimators=300, learning_rate=0.03, max_depth=3, subsample=0.8, colsample_bytree=0.8, min_child_weight=3,
                         reg_lambda=3.0, random_state=SEED, n_jobs=4),
            make_pipeline(StandardScaler(), SVR(C=3.0, epsilon=0.05, gamma="scale"))]


def vote(tr, te, feats, ycol):
    X, Xt = tr[feats].astype(float), te[feats].astype(float); med = X.median()
    return np.mean([m.fit(X.fillna(med), tr[ycol]).predict(Xt.fillna(med)) for m in models()], axis=0)


def shrink_w(tr, feats, Y, extra=None):
    """Peso w ∈ [0, 1] de contracción hacia la climatología (ẑ·w) en los últimos 5 años del entrenamiento."""
    cut = pd.Timestamp(Y - 5, 1, 1)
    a, b = tr[tr.target_date < cut], tr[tr.date >= cut]
    if extra is not None:
        a = pd.concat([a, extra[extra.target_date < cut]])
    if a.target_date.dt.year.nunique() < MIN_TRAIN_YEARS - 2 or len(b) < 12:
        return 1.0
    zh = vote(a, b, feats, "zy"); zz = b["zy"].to_numpy()
    return float(np.clip(np.dot(zh, zz) / max(np.dot(zh, zh), 1e-9), 0, 1))


recs = []
for h in HORIZONS:
    T = {c: table(c, h) for c in GAUGES}
    for Y in list(DEV) + list(CONF):
        fold = {}
        for c, t in T.items():
            tr = t[t.target_date < pd.Timestamp(Y, 1, 1)]; te = t[t.date.dt.year == Y]
            if len(te) == 0 or tr.target_date.dt.year.nunique() < MIN_TRAIN_YEARS:
                continue
            C = clim_of(c, tr.target_date.max())
            fold[c] = (add_anoms(tr, C).dropna(subset=["zy", "zq"]), add_anoms(te, C).dropna(subset=["zy", "zq", "clim"]))
        if not fold:
            continue
        pooled = pd.concat([a for a, _ in fold.values()])
        for c in GAUGES:                         # todos los indicadores, aunque un río no tenga datos en este pliegue
            pooled[f"r_{c}"] = (pooled["estacion"] == c).astype(float)
        RF = [f"r_{c}" for c in GAUGES]
        for c, (tr, te) in fold.items():
            if te.empty:
                continue
            p0 = vote(tr, te, F0, "y")
            z1 = vote(tr, te, F1, "zy")
            w = shrink_w(tr, F1, Y)
            te2 = te.copy()
            for cc in GAUGES:
                te2[f"r_{cc}"] = float(cc == c)
            others = pooled[pooled.estacion != c]
            trp = pooled[pooled.estacion == c]
            z2 = vote(pooled, te2, F1 + RF, "zy")
            w2 = shrink_w(trp.assign(**{f"r_{cc}": float(cc == c) for cc in GAUGES}), F1 + RF, Y, extra=others)
            rec = te[["estacion", "date", "target_date", "tm", "y", "q_obs", "clim", "pers", "mu_t", "sd_t"]].copy()
            rec["h"], rec["anio"], rec["w_M1c"], rec["w_M2"] = h, Y, w, w2
            rec["M0"] = p0; rec["M1"] = te["mu_t"] + z1 * te["sd_t"]; rec["M1c"] = te["mu_t"] + w * z1 * te["sd_t"]
            rec["M2"] = te["mu_t"] + w2 * z2 * te["sd_t"]
            recs.append(rec)
    log(f"h={h} listo")

D = pd.concat(recs, ignore_index=True)
D["periodo"] = np.where(D.anio <= max(DEV), "desarrollo", "confirmacion")
D.to_csv(OUT / "predicciones.csv", index=False, encoding="utf-8")
CFG = ["M0", "M1", "M1c", "M2"]


def skill(g, col, ref):
    return float(1 - ((g[col] - g["y"]) ** 2).mean() / ((g[ref] - g["y"]) ** 2).mean())


rows = []
for (per, c, h), g in D.groupby(["periodo", "estacion", "h"]):
    for subset, gg in (("todos", g), ("estiaje", g[g.tm.isin(DRY)])):
        r = {"periodo": per, "rio": GAUGES[c][1], "estacion": c, "h": h, "meses": subset, "n": len(gg)}
        for k in CFG:
            r[f"{k}_vs_clim"] = skill(gg, k, "clim"); r[f"{k}_vs_pers"] = skill(gg, k, "pers")
        rows.append(r)
S = pd.DataFrame(rows)
dev = S[(S.periodo == "desarrollo") & (S.h == 1) & (S.meses == "todos") & S.estacion.isin(OPERATIVOS)]
choice = max(CFG, key=lambda k: dev[f"{k}_vs_clim"].mean())
log(f"configuración elegida en desarrollo: {choice} ({ {k: round(dev[f'{k}_vs_clim'].mean(), 3) for k in CFG} })")

tests = {}
conf = D[(D.periodo == "confirmacion") & (D.h == 1) & D.estacion.isin(OPERATIVOS)]
for c in OPERATIVOS:
    for subset in ("todos", "estiaje"):
        g = conf[conf.estacion == c]
        if subset == "estiaje":
            g = g[g.tm.isin(DRY)]
        lm = ((g[choice] - g["y"]) ** 2).groupby(g["date"]).mean()
        for ref in ("clim", "pers"):
            lr = ((g[ref] - g["y"]) ** 2).groupby(g["date"]).mean()
            r = diebold_mariano(lm.to_numpy(), lr.to_numpy(), h=1)
            tests[f"{GAUGES[c][1]} | {subset} | vs {ref}"] = (r["p_valor"], float(1 - lm.mean() / lr.mean()), len(lm))
adj = holm({k: v[0] for k, v in tests.items()})
T = pd.DataFrame([{"hipotesis": k, "habilidad": v[1], "fechas": v[2], "p": v[0], "p_holm": adj[k]} for k, v in tests.items()])
passes = []
for c in OPERATIVOS:
    for subset in ("todos", "estiaje"):
        a, b = f"{GAUGES[c][1]} | {subset} | vs clim", f"{GAUGES[c][1]} | {subset} | vs pers"
        ok = tests[a][1] > 0 and tests[b][1] > 0 and adj[a] < 0.05 and adj[b] < 0.05
        passes.append({"rio": GAUGES[c][1], "meses": subset, "pasa": bool(ok)})
S.round(4).to_csv(OUT / "habilidad.csv", index=False, encoding="utf-8")
T.round(4).to_csv(OUT / "confirmacion_pruebas.csv", index=False, encoding="utf-8")
json.dump({"eleccion": choice, "desarrollo_h1_media_vs_clim": {k: round(dev[f'{k}_vs_clim'].mean(), 4) for k in CFG}, "resultado": passes},
          open(OUT / "resumen.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
pd.set_option("display.width", 250)
print("\nHabilidad (1 − MSE/MSE_ref, log Q) – desarrollo y confirmación:")
print(S[S.estacion.isin(OPERATIVOS + ["A_SALINAR", "A_HUACAPONGO"])].round(3).to_string(index=False))
print(f"\nConfirmación 2016–2026 de {choice} (a 1 mes):"); print(T.round(4).to_string(index=False))
print(pd.DataFrame(passes).to_string(index=False))
log("listo")
