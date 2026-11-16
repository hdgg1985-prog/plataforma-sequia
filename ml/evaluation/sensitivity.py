"""Análisis de sensibilidad a la fuente de datos (pasos 3–5), sobre ejecuciones anidadas 5×3 ya guardadas.

Cada escenario entrena con la MISMA configuración (modelos, pliegues, ensayos, semilla, horizonte, puntos) y sólo
cambia el dataset. Como cada fuente calcula su propio SPI-3, el error de un escenario contra su propio objetivo no es
comparable entre escenarios: todos los pronósticos se evalúan además contra una REFERENCIA COMÚN, el SPI-3 observado
en el pluviómetro de ANA más cercano a cada punto (ajuste gamma propio de cada pluviómetro sobre su registro).

Funciones puras (sin base de datos ni red) para poder probarlas con datos sintéticos.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

from ml.evaluation.nested_eval import block_bootstrap_ci, diebold_mariano, holm
from ml.preprocessing.spi import SPICalculator

DROUGHT = -1.0


# --------------------------------------------------------------------------- paso 3: referencia común
def haversine_km(lat1, lon1, lat2, lon2) -> float:
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return float(6371.0 * 2 * np.arcsin(np.sqrt(a)))


def match_gauges(stations: list[dict], gauges: pd.DataFrame, max_km: float = 25.0, max_dz: float | None = None) -> pd.DataFrame:
    """Pluviómetro más cercano a cada punto. ``gauges``: codigo, estacion, lat, lon, meses_validos [, altitud].
    Sólo se aceptan pluviómetros a ≤ ``max_km``; los puntos sin pareja quedan fuera de la referencia."""
    rows = []
    for s in stations:
        if gauges.empty:
            break
        d = gauges.apply(lambda g: haversine_km(s["latitude"], s["longitude"], g["lat"], g["lon"]), axis=1)
        g = gauges.loc[d.idxmin()]
        ok = d.min() <= max_km
        rows.append({"punto": s["code"], "punto_nombre": s["name"], "region": s.get("region_type"), "pluviometro": g["codigo"],
                     "pluviometro_nombre": g["estacion"], "distancia_km": round(float(d.min()), 1),
                     "meses_validos": int(g["meses_validos"]), "aceptado": bool(ok)})
    return pd.DataFrame(rows)


def reference_spi(monthly: pd.DataFrame) -> pd.DataFrame:
    """``monthly``: codigo, date, precip_mm (lluvia mensual observada, NaN = mes incompleto) → codigo, date, spi3_ref.
    Gamma por pluviómetro y mes calendario sobre todo su registro (no interviene en el entrenamiento de ningún modelo)."""
    d = monthly.rename(columns={"codigo": "station_code"})[["station_code", "date", "precip_mm"]].copy()
    d = d.sort_values(["station_code", "date"])
    out = SPICalculator(scales=(3,)).fit(d).transform(d)
    return out.rename(columns={"station_code": "codigo", "spi3": "spi3_ref"})[["codigo", "date", "spi3_ref"]]


def attach_reference(preds: pd.DataFrame, pairs: pd.DataFrame, ref: pd.DataFrame) -> pd.DataFrame:
    """Añade ``y_ref`` (SPI-3 de ANA en la fecha objetivo) a las predicciones (estacion, fecha_objetivo)."""
    p = pairs[pairs["aceptado"]][["punto", "pluviometro"]]
    m = preds.merge(p, left_on="estacion", right_on="punto", how="left")
    r = ref.rename(columns={"codigo": "pluviometro", "date": "fecha_objetivo", "spi3_ref": "y_ref"})
    m = m.merge(r, on=["pluviometro", "fecha_objetivo"], how="left")
    return m.drop(columns=["punto"])


# --------------------------------------------------------------------------- predicciones
def tidy_run(res: dict, scenario: str) -> pd.DataFrame:
    """Una fila por (modelo, pliegue, estación, fecha) de outer_val."""
    rows = []
    task = res["configuracion"]["task"]
    for m, rec in res["modelos"].items():
        if rec.get("estado") != "completado":
            continue
        for f in rec["pliegues"]:
            p = pd.DataFrame(f["predicciones"])
            p["modelo"], p["pliegue"], p["escenario"] = m, f["pliegue"], scenario
            if task == "clasificacion":
                p["umbral"] = f["umbral"]
            rows.append(p)
    df = pd.concat(rows, ignore_index=True)
    for c in ("fecha", "fecha_objetivo"):
        df[c] = pd.to_datetime(df[c])
    return df


def _reg(y, p) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    k = np.isfinite(y) & np.isfinite(p)
    y, p = y[k], p[k]
    if len(y) < 10:
        return {"n": int(len(y))}
    e = p - y
    yb, pb = y <= DROUGHT, p <= DROUGHT
    hits, miss, fa = int((yb & pb).sum()), int((yb & ~pb).sum()), int((~yb & pb).sum())
    return {"n": int(len(y)), "rmse": float(np.sqrt(np.mean(e ** 2))), "mae": float(np.mean(np.abs(e))), "sesgo": float(e.mean()),
            "r": float(np.corrcoef(y, p)[0, 1]) if y.std() > 0 and p.std() > 0 else None,
            "pod": hits / (hits + miss) if hits + miss else None, "far": fa / (hits + fa) if hits + fa else None,
            "meses_sequia": hits + miss}


def _cls(y, score, pred) -> dict:
    y, s, pr = np.asarray(y), np.asarray(score, float), np.asarray(pred)
    k = ~pd.isna(y) & np.isfinite(s)
    y, s, pr = y[k].astype(int), s[k], pr[k].astype(int)
    if len(y) < 10:
        return {"n": int(len(y))}
    hits, miss, fa = int(((y == 1) & (pr == 1)).sum()), int(((y == 1) & (pr == 0)).sum()), int(((y == 0) & (pr == 1)).sum())
    return {"n": int(len(y)), "roc_auc": float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else None,
            "pod": hits / (hits + miss) if hits + miss else None, "far": fa / (hits + fa) if hits + fa else None,
            "meses_sequia": hits + miss}


def score_table(df: pd.DataFrame, task: str) -> pd.DataFrame:
    """Métricas por escenario y modelo: contra el objetivo PROPIO de cada fuente y contra la referencia ANA común."""
    rows = []
    for (sc, m), g in df.groupby(["escenario", "modelo"], sort=False):
        if task == "regresion":
            own, ref = _reg(g["y"], g["prediccion"]), _reg(g["y_ref"], g["prediccion"])
            ref_pers = _reg(g["y_ref"], g["persistencia"])
        else:
            yref = (g["y_ref"] <= DROUGHT).astype(float).where(g["y_ref"].notna())
            own, ref = _cls(g["y"], g["puntaje"], g["prediccion"]), _cls(yref, g["puntaje"], g["prediccion"])
            ref_pers = {}
        row = {"escenario": sc, "modelo": m, **{f"propio_{k}": v for k, v in own.items()}, **{f"ana_{k}": v for k, v in ref.items()}}
        if task == "regresion" and ref.get("rmse") and ref_pers.get("rmse"):
            row["ana_skill_vs_persistencia"] = 1 - ref["rmse"] / ref_pers["rmse"]
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- paso 4: pruebas entre escenarios
def _loss(g: pd.DataFrame, task: str) -> pd.Series:
    if task == "regresion":
        loss = (g["prediccion"] - g["y_ref"]) ** 2
    else:   # Brier contra el evento observado por ANA; los puntajes no probabilísticos se acotan a [0, 1]
        yref = (g["y_ref"] <= DROUGHT).astype(float)
        loss = (g["puntaje"].clip(0, 1) - yref) ** 2
    return loss.groupby(g["fecha"]).mean()


def compare_scenarios(df: pd.DataFrame, task: str, horizon: int, scenarios: list[str]) -> list[dict]:
    """Para cada modelo y par de escenarios: DM (HAC + HLN) y bootstrap de bloques sobre la diferencia de pérdida
    contra la referencia ANA, en las MISMAS filas (estación, fecha objetivo) presentes en ambos escenarios."""
    d = df[df["y_ref"].notna()]
    out = []
    for m in d["modelo"].unique():
        dm_ = d[d["modelo"] == m]
        for a, b in combinations(scenarios, 2):
            ga, gb = dm_[dm_["escenario"] == a], dm_[dm_["escenario"] == b]
            keys = ["estacion", "fecha_objetivo"]
            common = ga[keys].merge(gb[keys], on=keys)
            ga, gb = ga.merge(common, on=keys), gb.merge(common, on=keys)
            if len(ga) < 20:
                out.append({"modelo": m, "par": f"{a} vs {b}", "estado": "no evaluable", "n_filas": int(len(ga))})
                continue
            la, lb = _loss(ga, task), _loss(gb, task)
            dm = diebold_mariano(la, lb, horizon)
            bs = block_bootstrap_ci(la - lb, horizon)
            out.append({"modelo": m, "par": f"{a} vs {b}", "estado": dm.get("estado"), "n_filas": int(len(ga)), "n_fechas": dm.get("n_fechas"),
                        "perdida_media_a": float(la.mean()), "perdida_media_b": float(lb.mean()),
                        "dif_media": bs.get("media"), "ic95": bs.get("ic95"), "dm_estadistico": dm.get("estadistico"), "p": dm.get("p")})
    adj = holm({f"{r['modelo']}|{r['par']}": r["p"] for r in out if r.get("p") is not None})
    for r in out:
        r["p_holm"] = adj.get(f"{r['modelo']}|{r['par']}")
        if r.get("p_holm") is not None:
            better = r["par"].split(" vs ")[0] if r["dif_media"] < 0 else r["par"].split(" vs ")[1]
            r["conclusion"] = f"{better} pronostica mejor" if r["p_holm"] < 0.05 else "sin diferencia significativa"
    return out


# --------------------------------------------------------------------------- paso 5: ¿cambian las conclusiones?
def rankings(scores: pd.DataFrame, task: str, column: str) -> dict:
    """Orden de los modelos en cada escenario según ``column`` y concordancia (τ de Kendall) entre escenarios."""
    lower = task == "regresion" and column.endswith(("rmse", "mae"))
    ranks = {}
    for sc, g in scores.groupby("escenario", sort=False):
        g = g.dropna(subset=[column]).sort_values(column, ascending=lower)
        ranks[sc] = g["modelo"].tolist()
    taus = []
    for a, b in combinations(ranks, 2):
        common = [m for m in ranks[a] if m in ranks[b]]
        if len(common) >= 3:
            ra = [ranks[a].index(m) for m in common]
            rb = [ranks[b].index(m) for m in common]
            t, p = stats.kendalltau(ra, rb)
            taus.append({"par": f"{a} vs {b}", "tau": float(t), "p": float(p), "mismo_ganador": ranks[a][0] == ranks[b][0]})
    return {"criterio": column, "orden": ranks, "concordancia": taus}


def top_features(res: dict, model: str, k: int = 5) -> list[str]:
    """Variables con mayor importancia por permutación (media de los 5 pliegues externos) de un modelo."""
    vals = [f["importancia"]["permutacion"]["valores"] for f in res["modelos"][model]["pliegues"]
            if f.get("importancia", {}).get("permutacion")]
    if not vals:
        return []
    return pd.DataFrame(vals).mean().sort_values(ascending=False).head(k).index.tolist()


def jaccard(a: list, b: list) -> float:
    return len(set(a) & set(b)) / max(1, len(set(a) | set(b)))


def gauge_features(precip: pd.Series, oni: pd.Series, ref_precip: pd.Series) -> pd.DataFrame:
    """Tabla mensual de UN pluviómetro con la lluvia de UNA fuente en sus coordenadas exactas (versión corta del
    análisis, en los mismos puntos que la referencia). Variables: SPI-1/SPI-3 de la fuente y sus rezagos, log de la
    lluvia y sus rezagos, ONI y su cambio a 3 meses, mes (seno/coseno). Objetivos a t+1: SPI-3 propio de la fuente
    (``y``) y SPI-3 observado por ANA en el mismo punto (``y_ref``). Cada SPI se ajusta sobre su propia serie."""
    idx = precip.index
    spi = SPICalculator(scales=(1, 3)).fit(pd.DataFrame({"station_code": "X", "date": idx, "precip_mm": precip.to_numpy()}))
    s = spi.transform(pd.DataFrame({"station_code": "X", "date": idx, "precip_mm": precip.to_numpy()})).set_index("date")
    ref = reference_spi(pd.DataFrame({"codigo": "X", "date": ref_precip.index, "precip_mm": ref_precip.to_numpy()})).set_index("date")["spi3_ref"]
    o = oni.reindex(idx)
    lp = np.log1p(precip.clip(lower=0))
    f = pd.DataFrame({"spi3": s["spi3"], "spi3_lag1": s["spi3"].shift(1), "spi3_lag2": s["spi3"].shift(2), "spi1": s["spi1"],
                      "p_log": lp, "p_log_lag1": lp.shift(1), "p_log_lag2": lp.shift(2), "oni": o, "oni_delta3": o - o.shift(3),
                      "mes_sin": np.sin(2 * np.pi * idx.month / 12), "mes_cos": np.cos(2 * np.pi * idx.month / 12)}, index=idx)
    f["y"] = s["spi3"].shift(-1)
    f["y_ref"] = ref.reindex(idx).shift(-1)
    f["fecha_objetivo"] = idx + pd.DateOffset(months=1)
    return f.rename_axis("fecha").reset_index()


GAUGE_FEATURES = ["spi3", "spi3_lag1", "spi3_lag2", "spi1", "p_log", "p_log_lag1", "p_log_lag2", "oni", "oni_delta3", "mes_sin", "mes_cos"]


def gauge_models(task: str, seed: int = 42) -> dict:
    """Hiperparámetros FIJOS, idénticos para todas las fuentes (sin Optuna): se compara la fuente, no el ajuste."""
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from xgboost import XGBClassifier, XGBRegressor
    xgb = dict(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=seed, n_jobs=2)
    if task == "regresion":
        return {"ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)), "xgboost": XGBRegressor(**xgb)}
    return {"logreg": make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000)),
            "xgboost": XGBClassifier(**xgb, eval_metric="logloss")}


def gauge_blocks(dates: pd.Series, start: str = "2003-01-01", end: str = "2024-12-01", k: int = 5) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Bloques externos contiguos por fecha objetivo (mismos 5 bloques para todas las fuentes)."""
    u = np.sort(dates[(dates >= start) & (dates <= end)].unique())
    return [(pd.Timestamp(b[0]), pd.Timestamp(b[-1])) for b in np.array_split(u, k)]


def run_gauge_scenario(table: pd.DataFrame, task: str, scenario: str, blocks: list, seed: int = 42) -> pd.DataFrame:
    """Ventana creciente: para cada bloque se entrena con TODAS las fechas objetivo anteriores al bloque (todas las
    estaciones juntas) y se pronostica el bloque. Devuelve predicciones con el formato de ``tidy_run`` más ``y_ref``."""
    d = table.dropna(subset=GAUGE_FEATURES).copy()
    out = []
    for name, model in gauge_models(task, seed).items():
        for k, (b0, b1) in enumerate(blocks, start=1):
            tr = d[(d["fecha_objetivo"] < b0) & d["y"].notna()]
            te = d[(d["fecha_objetivo"] >= b0) & (d["fecha_objetivo"] <= b1)].copy()
            if len(tr) < 50 or te.empty:
                continue
            X, Xt = tr[GAUGE_FEATURES].to_numpy(), te[GAUGE_FEATURES].to_numpy()
            if task == "regresion":
                model.fit(X, tr["y"].to_numpy())
                te["prediccion"] = model.predict(Xt)
            else:
                yb = (tr["y"] <= DROUGHT).astype(int).to_numpy()
                if name == "xgboost":
                    model.set_params(scale_pos_weight=max(1.0, (yb == 0).sum() / max(1, yb.sum())))
                model.fit(X, yb)
                te["puntaje"] = model.predict_proba(Xt)[:, 1]
                te["prediccion"] = (te["puntaje"] >= 0.5).astype(int)
                te["y"] = (te["y"] <= DROUGHT).astype(float).where(te["y"].notna())
                te["umbral"] = 0.5
            te["persistencia"], te["climatologia"] = te["spi3"], 0.0
            te["modelo"], te["pliegue"], te["escenario"] = name, k, scenario
            out.append(te.drop(columns=GAUGE_FEATURES))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def drought_events(df: pd.DataFrame, task: str, min_points: int = 2, share: float = 0.5) -> pd.DataFrame:
    """Meses objetivo con sequía observada por ANA en ≥ ``share`` de los puntos con referencia (mínimo ``min_points``)
    y, por escenario y modelo, la fracción de esos puntos en que el pronóstico también indicó sequía."""
    d = df[df["y_ref"].notna()].copy()
    d["obs"] = d["y_ref"] <= DROUGHT
    d["pron"] = (d["prediccion"] <= DROUGHT) if task == "regresion" else d["prediccion"].astype(int) == 1
    ref = d.drop_duplicates(["estacion", "fecha_objetivo"]).groupby("fecha_objetivo").agg(n=("obs", "size"), frac=("obs", "mean"))
    ev = ref[(ref["n"] >= min_points) & (ref["frac"] >= share)].index
    e = d[d["fecha_objetivo"].isin(ev) & d["obs"]]
    if e.empty:
        return pd.DataFrame(columns=["escenario", "modelo", "fecha_objetivo", "detectado"])
    g = e.groupby(["escenario", "modelo", "fecha_objetivo"])["pron"].mean().rename("fraccion_detectada").reset_index()
    return g
