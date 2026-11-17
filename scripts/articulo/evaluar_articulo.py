"""Resultados del artículo (v2): todos los sistemas calificados contra una MISMA referencia, el SPI-3 de PISCOp v3.0.

Lee los experimentos reentrenados sin fuga del ONI (scripts/articulo/entrenar_oni_sin_fuga.py) y los resultados ya
guardados de la evaluación de fuentes (fase 0, 1 y 1b), del experimento de terciles (3–6 meses) y de caudales (fase 2b).

Referencia: SPI-3 de PISCOp en el mes objetivo, gamma ajustada con meses < 2015 (igual que el objetivo de D).
Pruebas: Diebold–Mariano sobre la pérdida media por fecha, en dos versiones (DM clásico con h − 1 rezagos y
Newey–West con L = max(h − 1, ⌊T^1/3⌋)); corrección de Holm por familia; IC95 por bootstrap de bloques de 12 meses.

  .venv/Scripts/python.exe scripts/articulo/evaluar_articulo.py
Salida: artifacts/articulo/resultados_articulo.json y CSV auxiliares para las figuras.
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

from backend.core.database import session_scope
from backend.services.datasets import load_observations
from ml.data.stations import STATION_BY_CODE
from ml.evaluation.stats_tests import block_bootstrap_ci, diebold_mariano, holm
from ml.preprocessing.spi import SPICalculator

A = ROOT / "artifacts"
RUN = A / "articulo/oni_sin_fuga"
OUT = A / "articulo"; OUT.mkdir(parents=True, exist_ok=True)
TEST_START, NBOOT = "2015-01-01", 1000
SIS = {"NASA": "NASA POWER → NASA POWER", "B": "CHIRPS → CHIRPS", "D": "CHIRPS → PISCOp"}
LAB = {"random_forest": "Bosque aleatorio", "xgboost": "XGBoost", "svm": "SVM", "stacking": "Apilamiento", "voting": "Votación ponderada"}
R = {"nota": "Generado por scripts/articulo/evaluar_articulo.py; referencia común = SPI-3 de PISCOp v3.0 (gamma < 2015)."}


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else round(float(o), 5)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def dm_both(la, lb, dates, h):
    a = pd.Series(la).groupby(dates).mean(); b = pd.Series(lb).groupby(dates).mean()
    c = diebold_mariano(a.to_numpy(), b.to_numpy(), h=h)
    nw = diebold_mariano(a.to_numpy(), b.to_numpy(), h=h, lags="auto")
    return {"dif_media": c.get("dif_media_perdida"), "dm_clasico": c["estadistico"], "p_clasico": c["p_valor"],
            "dm_nw": nw["estadistico"], "p_nw": nw["p_valor"], "fechas": c["n"]}


def add_holm(tests):
    for key in ("p_clasico", "p_nw"):
        adj = holm({i: t[key] for i, t in enumerate(tests)})
        for i, t in enumerate(tests):
            t[key + "_holm"] = adj[i]
    return tests


def skill_ci(df, col, ref="y_ref"):
    """IC95 de la habilidad MSE frente a la climatología (SPI = 0) por bootstrap de bloques de 12 meses."""
    f = lambda s: 1 - np.mean((s[col] - s[ref]) ** 2) / np.mean(s[ref] ** 2)
    return list(block_bootstrap_ci(f, df, n_boot=NBOOT))


def load_run(sis, h):
    r = json.loads((RUN / f"{sis}_h{h}/resultados.json").read_text(encoding="utf-8"))
    p = pd.read_csv(RUN / f"{sis}_h{h}/prueba_predicciones.csv", parse_dates=["date", "target_date"])
    return r, p


# ------------------------------------------------------------------ referencia común: SPI-3 de PISCOp
with session_scope() as db:
    po = load_observations(db, 7)[["station_code", "date", "precip_mm"]]
spi = SPICalculator(scales=(3,)).fit(po[po.date < pd.Timestamp(TEST_START)]).transform(po)[["station_code", "date", "spi3"]]
ref = spi.rename(columns={"date": "target_date", "spi3": "y_ref"})
pers_piscop = spi.rename(columns={"spi3": "pers_piscop"})
prev_clim = float((spi[spi.date < pd.Timestamp(TEST_START)]["spi3"] <= -1).mean())
R["prevalencia_sequia_PISCOp_entrenamiento"] = prev_clim

# ------------------------------------------------------------------ 1. sistemas NASA, B y D frente a PISCOp (h = 1 y 3)
R["sistemas"], R["pruebas_sistemas"] = {}, {}
for h in (1, 3):
    runs = {s: load_run(s, h) for s in SIS}
    data = {}
    for s, (r, p) in runs.items():
        w = r["seleccion"]["ganador"]
        d = p[["station_code", "date", "target_date", "y", "spi3", w]].rename(columns={w: "pred", "y": "y_propio", "spi3": "pers_propia"})
        data[s] = d.merge(ref, on=["station_code", "target_date"], how="inner")
    keys = set.intersection(*[set(zip(d.station_code, d.date)) for d in data.values()])
    for s in data:
        d = data[s]
        data[s] = d[[k in keys for k in zip(d.station_code, d.date)]].sort_values(["date", "station_code"]).reset_index(drop=True)
    base = data["D"].merge(pers_piscop, on=["station_code", "date"], how="left")
    y = base["y_ref"].to_numpy(); dates = base["date"].to_numpy(); ev = (y <= -1).astype(int)
    rows, losses = {}, {"clim": y ** 2}
    for s, d in data.items():
        r, _ = runs[s]; w = r["seleccion"]["ganador"]; pr = d["pred"].to_numpy(float)
        err = pr - y; losses[s] = err ** 2
        own = d["y_propio"].to_numpy(float)
        rows[s] = {"sistema": SIS[s], "ganador": w, "n": len(d), "fechas": int(d["date"].nunique()),
                   "cv_rmse": r["modelos"][w]["cv_media"], "cv_rmse_de": r["modelos"][w]["cv_desv"],
                   # aparente: contra su propio objetivo
                   "propio_rmse": float(np.sqrt(np.mean((pr - own) ** 2))), "propio_r": float(np.corrcoef(pr, own)[0, 1]),
                   "propio_r2": r["modelos"][w]["prueba_metricas"]["r2"],
                   "propio_skill_mse_clim": float(1 - np.mean((pr - own) ** 2) / np.mean(own ** 2)),
                   "propio_skill_rmse_pers": r["modelos"][w]["prueba_metricas"]["skill_vs_persistencia"],
                   # real: contra PISCOp
                   "rmse": float(np.sqrt(np.mean(err ** 2))), "mae": float(np.mean(np.abs(err))), "sesgo": float(np.mean(err)),
                   "r": float(np.corrcoef(pr, y)[0, 1]), "skill_mse_clim": float(1 - np.mean(err ** 2) / np.mean(y ** 2)),
                   "skill_mse_clim_ic95": skill_ci(pd.DataFrame({"date": dates, "p": pr, "y_ref": y}), "p"),
                   "pod_sequia": float(np.mean((pr <= -1)[ev == 1])), "far_sequia": float(np.mean((ev == 0)[pr <= -1])) if (pr <= -1).any() else None,
                   "cobertura_conformal_80_propio": r["intervalos_conformales"]["cobertura_prueba_80"],
                   "cobertura_conformal_95_propio": r["intervalos_conformales"]["cobertura_prueba_95"]}
    # referencias
    op = base["pers_propia"].to_numpy(float)                    # SPI-3 de CHIRPS en t (operativa para D)
    nasa_p = data["NASA"]["pers_propia"].to_numpy(float)          # SPI-3 de NASA POWER en t
    pp = base["pers_piscop"].to_numpy(float)                      # SPI-3 de PISCOp en t (NO operativa)
    refs = {}
    for nm, pr in (("clim", np.zeros_like(y)), ("pers_chirps", op), ("pers_nasa", nasa_p), ("pers_piscop", pp)):
        err = pr - y; losses[nm] = err ** 2
        refs[nm] = {"rmse": float(np.sqrt(np.mean(err ** 2))), "mae": float(np.mean(np.abs(err))),
                    "r": float(np.corrcoef(pr, y)[0, 1]) if np.std(pr) > 0 else None,
                    "skill_mse_clim": float(1 - np.mean(err ** 2) / np.mean(y ** 2))}
    refs["prevalencia_sequia_prueba"] = float(ev.mean()); refs["casos_sequia"] = int(ev.sum())
    tests = []
    for a, b in (("D", "clim"), ("B", "clim"), ("NASA", "clim"), ("D", "NASA"), ("D", "B"), ("B", "NASA"), ("D", "pers_chirps"), ("D", "pers_piscop"), ("pers_piscop", "clim")):
        tests.append({"comparacion": f"{a} vs {b}", **dm_both(losses[a], losses[b], dates, h)})
    R["sistemas"][f"h{h}"] = {"sistemas": rows, "referencias": refs}
    R["pruebas_sistemas"][f"h{h}"] = add_holm(tests)
    # análisis secundario estratificado (costa hiperárida / sierra), definido por el tipo de punto del catálogo
    zona = base["station_code"].map(lambda c: STATION_BY_CODE[c]["region_type"]).to_numpy()
    zs, zt = {}, []
    for s in list(SIS) + ["pers_piscop"]:
        for z in ("costa", "sierra"):
            m = zona == z
            pr = (base["pers_piscop"].to_numpy(float) if s == "pers_piscop" else data[s]["pred"].to_numpy(float))[m]
            yy = y[m]; dd = dates[m]
            zs[f"{s}|{z}"] = {"rmse": float(np.sqrt(np.mean((pr - yy) ** 2))), "rmse_clim": float(np.sqrt(np.mean(yy ** 2))),
                              "skill_mse_clim": float(1 - np.mean((pr - yy) ** 2) / np.mean(yy ** 2)), "r": float(np.corrcoef(pr, yy)[0, 1]),
                              "skill_mse_clim_ic95": skill_ci(pd.DataFrame({"date": dd, "p": pr, "y_ref": yy}), "p"),
                              "casos_sequia": int((yy <= -1).sum()), "n": int(m.sum())}
            if s != "pers_piscop":
                zt.append({"comparacion": f"{s} vs clim | {z}", **dm_both((pr - yy) ** 2, yy ** 2, dd, h)})
    R["sistemas"][f"h{h}"]["por_zona"] = zs
    R["pruebas_sistemas"][f"h{h}_por_zona"] = add_holm(zt)
    if h == 1:
        ts = base[["station_code", "date", "target_date", "y_ref", "pers_piscop"]].copy()
        for s in data:
            ts[f"pred_{s}"] = data[s]["pred"].to_numpy()
        ts["pers_chirps"] = op
        ts.to_csv(OUT / "serie_prueba_h1.csv", index=False, encoding="utf-8")

# ------------------------------------------------------------------ 2. modelos dentro de D (h = 1): individuales e híbridos
rD, pD = load_run("D", 1)
dD = pD.merge(ref, on=["station_code", "target_date"], how="inner").sort_values(["date", "station_code"]).reset_index(drop=True)
y = dD["y_ref"].to_numpy(); dates = dD["date"].to_numpy()
mods, L = {}, {"clim": y ** 2}
for m in LAB:
    pr = dD[m].to_numpy(float); err = pr - y; L[m] = err ** 2
    mm = rD["modelos"][m]
    mods[m] = {"modelo": LAB[m], "cv_rmse": mm["cv_media"], "cv_rmse_de": mm["cv_desv"], "rmse_prueba": float(np.sqrt(np.mean(err ** 2))),
               "rmse_prueba_ic95": mm["prueba_ic95"].get("rmse"), "r": float(np.corrcoef(pr, y)[0, 1]),
               "skill_mse_clim": float(1 - np.mean(err ** 2) / np.mean(y ** 2)), "entrenamiento_rmse": rD["sobreajuste"][m]["entrenamiento"],
               "tiempo_entrenamiento_s": mm["train_time_s"], "puntaje_seleccion": next(c["puntaje"] for c in rD["seleccion"]["criterios"] if c["modelo"] == m)}
win = rD["seleccion"]["ganador"]
pairs = [(a, b) for i, a in enumerate(LAB) for b in list(LAB)[i + 1:]]
tm = add_holm([{"comparacion": f"{a} vs {b}", **dm_both(L[a], L[b], dates, 1)} for a, b in pairs])
tc = add_holm([{"comparacion": f"{m} vs clim", **dm_both(L[m], L["clim"], dates, 1)} for m in LAB])
R["modelos_D_h1"] = {"ganador": win, "modelos": mods, "pruebas_pares": tm, "pruebas_vs_climatologia": tc,
                     "pesos_votacion": rD["modelos"]["voting"].get("pesos_combinacion"), "exponente_votacion": rD["modelos"]["voting"]["tuning"]["best_params"],
                     "pesos_apilamiento": rD["modelos"]["stacking"].get("pesos_combinacion"),
                     "seleccion_criterios": rD["seleccion"]["criterios"], "pesos_seleccion": rD["seleccion"]["pesos"],
                     "friedman": rD["pruebas_estadisticas"]["friedman"], "datos": rD["datos"],
                     "conformal": rD["intervalos_conformales"], "loso": rD["transferencia_loso"],
                     "shap": rD["explicabilidad"]["shap_global"]["importancia"][:12], "shap_metodo": rD["explicabilidad"]["shap_global"]["metodo"],
                     "estabilidad_shap": rD["explicabilidad"]["estabilidad_shap"], "robustez": rD["robustez"],
                     "errores_por_estacion": rD["errores"]["por_estacion"], "errores_por_mes": rD["errores"]["por_mes_objetivo"]}
# sensibilidad de la selección a los pesos: ranking por RMSE de CV solo
R["modelos_D_h1"]["ranking_cv_rmse"] = sorted(LAB, key=lambda m: rD["modelos"][m]["cv_media"])

# costa / sierra
zona = dD["station_code"].map(lambda c: STATION_BY_CODE[c]["region_type"]).to_numpy()
R["costa_sierra_D_h1"] = {z: {"rmse": float(np.sqrt(np.mean(L[win][zona == z]))), "rmse_clim": float(np.sqrt(np.mean(L["clim"][zona == z]))),
                             "skill_mse_clim": float(1 - L[win][zona == z].mean() / L["clim"][zona == z].mean()),
                             "r": float(np.corrcoef(dD[win].to_numpy()[zona == z], y[zona == z])[0, 1])} for z in ("costa", "sierra")}

# ------------------------------------------------------------------ 3. probabilidad de sequía derivada del SPI-3 (D, h = 1)
q80 = rD["intervalos_conformales"]["q80"]; sigma = q80 / 1.2816
pw = norm.cdf((-1 - dD[win].to_numpy(float)) / sigma); ev = (y <= -1).astype(int)
bs, bs_c = np.mean((pw - ev) ** 2), np.mean((prev_clim - ev) ** 2)
bins = pd.qcut(pw, 8, duplicates="drop")
rel = pd.DataFrame({"p": pw, "o": ev, "b": bins}).groupby("b", observed=True).agg(p_media=("p", "mean"), frecuencia=("o", "mean"), n=("o", "size")).reset_index(drop=True)
rel.to_csv(OUT / "confiabilidad_prob_D_h1.csv", index=False, encoding="utf-8")
from sklearn.metrics import roc_curve
fpr, tpr, _ = roc_curve(ev, pw)
pd.DataFrame({"fpr": fpr, "tpr": tpr}).to_csv(OUT / "roc_prob_D_h1.csv", index=False, encoding="utf-8")
R["probabilidad_D_h1"] = {"sigma": sigma, "q80": q80, "brier": bs, "brier_clim": bs_c, "bss": 1 - bs / bs_c,
                          "bss_ic95": list(block_bootstrap_ci(lambda s: 1 - np.mean((s.p - s.o) ** 2) / np.mean((prev_clim - s.o) ** 2),
                                                              pd.DataFrame({"date": dates, "p": pw, "o": ev}), n_boot=NBOOT)),
                          "auc": roc_auc_score(ev, pw), "ap": average_precision_score(ev, pw), "prevalencia": float(ev.mean()),
                          "prob_media": float(pw.mean()), "casos": int(ev.sum()),
                          "dm_vs_clim": dm_both((pw - ev) ** 2, (prev_clim - ev) ** 2, dates, 1)}

# ------------------------------------------------------------------ 4. efecto de la fuga del ONI (D h1: exp. 15 vs sin fuga)
r15 = json.loads((A / "experimentos/exp_0015/resultados.json").read_text(encoding="utf-8")); w15 = r15["seleccion"]["ganador"]
p15 = pd.read_csv(A / "experimentos/exp_0015/prueba_predicciones.csv", parse_dates=["date", "target_date"]).merge(ref, on=["station_code", "target_date"])
m = p15.merge(dD[["station_code", "date", win]], on=["station_code", "date"], suffixes=("_fuga", ""))
lf, ln = (m[w15 + ("_fuga" if w15 == win else "")] - m["y_ref"]) ** 2, (m[win] - m["y_ref"]) ** 2
R["fuga_oni"] = {"ganador_con_fuga": w15, "ganador_sin_fuga": win, "rmse_con_fuga": float(np.sqrt(lf.mean())), "rmse_sin_fuga": float(np.sqrt(ln.mean())),
                 "skill_con_fuga": float(1 - lf.mean() / np.mean(m["y_ref"] ** 2)), "skill_sin_fuga": float(1 - ln.mean() / np.mean(m["y_ref"] ** 2)),
                 "dm_sin_vs_con": dm_both(ln.to_numpy(), lf.to_numpy(), m["date"].to_numpy(), 1)}

# ------------------------------------------------------------------ 5. fuentes de lluvia: pluviómetros (fase 0) y caudales (fase 1)
f0 = pd.read_csv(A / "evaluacion_piscop/fase0/lluvia_por_pluviometro_con_pisco.csv")
comunes = set.intersection(*[set(f0[f0.fuente == s].codigo) for s in f0.fuente.unique()])
g = f0[f0.codigo.isin(comunes)].groupby("fuente")
R["pluviometros"] = {"n_pluviometros": len(comunes), "fuentes": {s: {"r": float(d.r.median()), "kge": float(d.kge.median()), "pbias": float(d.pbias_pct.median()),
                                                                    "spi_r": float(d.spi_r.median()), "pod": float(d.pod.median()), "far": float(d.far.median())}
                                                                for s, d in g}}
circ = json.loads((A / "evaluacion_piscop/fase1b/circularidad_resumen.json").read_text(encoding="utf-8"))
cpp = pd.read_csv(A / "evaluacion_piscop/fase1b/circularidad_por_pluviometro.csv")
R["circularidad"] = {**circ, "por_pluviometro_columnas": list(cpp.columns), "n": len(cpp)}
R["circularidad_tabla"] = cpp.to_dict(orient="records")
f1 = pd.read_csv(A / "evaluacion_piscop/fase1/caudal_vs_spi3.csv")
R["caudales_vs_fuentes"] = f1.to_dict(orient="records")
R["caudales_vs_fuentes_pruebas"] = pd.read_csv(A / "evaluacion_piscop/fase1/pruebas_bootstrap_holm.csv").to_dict(orient="records")
R["caudales_resumen"] = json.loads((A / "evaluacion_piscop/fase1/resumen_fase1.json").read_text(encoding="utf-8"))
esc = A / "evaluacion_piscop/fase1/escalas_spi_vs_ssi1.csv"
if esc.exists():
    R["escalas_spi_vs_ssi1"] = pd.read_csv(esc).to_dict(orient="records")
R["relleno"] = pd.read_csv(A / "evaluacion_piscop/relleno/relleno_resumen.csv").to_dict(orient="records")

# ------------------------------------------------------------------ 6. 3–6 meses: terciles (RPSS) y caudales (fase 2b)
R["terciles"] = pd.read_csv(A / "mejora_h3h6/resultados_terciles.csv").to_dict(orient="records")
R["caudal_pronostico"] = {"habilidad": pd.read_csv(A / "disponibilidad/fase2b/habilidad.csv").to_dict(orient="records"),
                          "confirmacion": pd.read_csv(A / "disponibilidad/fase2b/confirmacion_pruebas.csv").to_dict(orient="records"),
                          "resumen": json.loads((A / "disponibilidad/fase2b/resumen.json").read_text(encoding="utf-8")),
                          "calidad": pd.read_csv(A / "disponibilidad/fase1/calidad_caudales.csv").to_dict(orient="records"),
                          "fase2": pd.read_csv(A / "disponibilidad/fase2/resultados.csv").to_dict(orient="records")}

# recalcula las 8 hipótesis de confirmación del caudal con DM clásico y Newey–West (misma definición que fase 2b)
P2 = pd.read_csv(A / "disponibilidad/fase2b/predicciones.csv", parse_dates=["date", "target_date"])
eleg = R["caudal_pronostico"]["resumen"]["eleccion"]
conf = P2[(P2.periodo == "confirmacion") & (P2.h == 1)]
hip = []
for est, rio in (("A_CONDORCERRO", "Santa (Condorcerro)"), ("A_YONANGORE", "Jequetepeque (Yonán)")):
    for sub in ("todos", "estiaje"):
        g = conf[conf.estacion == est]
        g = g[g.tm.isin(range(6, 12))] if sub == "estiaje" else g
        lm = (g[eleg] - g.y) ** 2
        for refn in ("clim", "pers"):
            lr = (g[refn] - g.y) ** 2
            hip.append({"rio": rio, "meses": sub, "referencia": refn, "n": len(g), "habilidad": float(1 - lm.mean() / lr.mean()),
                        **dm_both(lm.to_numpy(), lr.to_numpy(), g.date.to_numpy(), 1)})
R["caudal_pronostico"]["confirmacion_nw"] = add_holm(hip)

(OUT / "resultados_articulo.json").write_text(json.dumps(jsonable(R), ensure_ascii=False, indent=1), encoding="utf-8")

# ------------------------------------------------------------------ resumen en consola
pd.set_option("display.width", 220)
for h in ("h1", "h3"):
    print(f"\n== {h}: contra el SPI-3 de PISCOp ==")
    print(pd.DataFrame(R["sistemas"][h]["sistemas"]).T[["ganador", "propio_r2", "propio_skill_mse_clim", "rmse", "r", "skill_mse_clim", "skill_mse_clim_ic95", "pod_sequia"]].to_string())
    print(pd.DataFrame(R["sistemas"][h]["referencias"]).to_string())
    print(pd.DataFrame(R["pruebas_sistemas"][h])[["comparacion", "dif_media", "p_clasico_holm", "p_nw_holm"]].round(4).to_string(index=False))
print("\n== modelos D h1 ==")
print(pd.DataFrame(R["modelos_D_h1"]["modelos"]).T[["cv_rmse", "rmse_prueba", "skill_mse_clim", "puntaje_seleccion"]].to_string())
print(pd.DataFrame(R["modelos_D_h1"]["pruebas_pares"])[["comparacion", "dif_media", "p_nw", "p_nw_holm"]].round(4).to_string(index=False))
print(pd.DataFrame(R["modelos_D_h1"]["pruebas_vs_climatologia"])[["comparacion", "p_nw_holm"]].round(4).to_string(index=False))
print("\nprobabilidad:", {k: v for k, v in R["probabilidad_D_h1"].items() if k != "dm_vs_clim"}, R["probabilidad_D_h1"]["dm_vs_clim"])
print("fuga ONI:", R["fuga_oni"])
print("costa/sierra:", R["costa_sierra_D_h1"])
print("pluviómetros:", R["pluviometros"])
