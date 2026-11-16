"""Análisis de sensibilidad – versión corta EN LOS MISMOS PUNTOS que la referencia ANA.

  python scripts/sensibilidad_pluviometros.py

A diferencia de scripts/sensibilidad.py (puntos de la plataforma, pluviómetro a 13–47 km), aquí cada fuente se
extrae en las coordenadas EXACTAS de cada pluviómetro de ANA, de modo que fuente y referencia coinciden en el punto.
  * Pluviómetros: ≥ 120 meses válidos en 1981–2024 y dentro de la ventana CHIRPS (las tres fuentes disponibles).
  * Fuentes: A = CHIRPS 0,05° (caché local) · B = NASA POWER · C = ERA5 (Open-Meteo); sólo lluvia + ONI, iguales
    variables para las tres. Las series de NASA POWER y ERA5 se leen de la caché de scripts/validar_fuentes.py.
  * Modelos con hiperparámetros FIJOS (sin Optuna): regresión Ridge y XGBoost; clasificación regresión logística y
    XGBoost. 5 bloques externos 2003–2024 con ventana creciente.
  * Referencia: SPI-3 de ANA en el mismo punto. Pruebas: Diebold–Mariano HAC + HLN, bootstrap de bloques y Holm.
Salidas en artifacts/sensibilidad_pluviometros/. No modifica la base de datos, el dataset activo ni los releases.
"""
from __future__ import annotations

import calendar
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ml.evaluation import sensitivity as S  # noqa: E402

OUT = ROOT / "artifacts" / "sensibilidad_pluviometros"
RAW = ROOT / "datasets" / "raw"
SOURCES = {"A": "CHIRPS (0,05°)", "B": "NASA POWER", "C": "ERA5"}
TASKS = {"regresion": "ana_rmse", "clasificacion": "ana_roc_auc"}
PERIOD = pd.date_range("1981-01-01", "2024-12-01", freq="MS")
SEED, HORIZON = 42, 1


def nasa_cached(code: str) -> pd.Series | None:
    """Lluvia mensual NASA POWER (mm) desde la caché JSON, sin red."""
    f = RAW / "validacion" / "nasa" / f"power_{code}.json"
    if not f.exists():
        return None
    p = json.loads(f.read_text(encoding="utf-8"))
    fill = p.get("header", {}).get("fill_value", -999.0)
    vals = {}
    for k, v in p["properties"]["parameter"]["PRECTOTCORR"].items():
        if k.endswith("13"):
            continue
        t = pd.Timestamp(int(k[:4]), int(k[4:]), 1)
        vals[t] = np.nan if v == fill else v * calendar.monthrange(t.year, t.month)[1]
    return pd.Series(vals).sort_index()


def era5_cached(code: str) -> pd.Series | None:
    f = RAW / "validacion" / "era5" / f"era5p_{code}.json"
    if not f.exists():
        return None
    p = json.loads(f.read_text(encoding="utf-8"))
    d = pd.Series(p["daily"]["precipitation_sum"], index=pd.to_datetime(p["daily"]["time"]), dtype=float)
    g = d.groupby(d.index.to_period("M").to_timestamp())
    return g.sum(min_count=1).where(g.count() == g.size())


def gauges():
    """Pluviómetros de ANA con ≥ 120 meses y las tres fuentes disponibles; mismo código que validar_fuentes.py."""
    from ml.data.ana import catalog, monthly
    from scripts.validar_fuentes import chirps_at, slug
    cat, series = catalog(RAW / "ana")
    cat = cat[cat["duplicado_de"].isna() & cat["error"].isna() & (cat["tipo_variable"] == "precipitacion")]
    out = []
    for _, m in cat.dropna(subset=["latitud"]).iterrows():
        obs = monthly(series[m["archivo"]], "precipitacion").set_index("date")["valor"].reindex(PERIOD)
        if obs.notna().sum() < 120:
            continue
        code = slug(m["estacion"]) + ("_" + m["archivo"].split("(")[-1].rstrip(").xlsx") if "(" in m["archivo"] else "")
        src = {"A": chirps_at(m["latitud"], m["longitud"]), "B": nasa_cached(code), "C": era5_cached(code)}
        if any(v is None for v in src.values()) or any(g["estacion"] == m["estacion"] for g in out):
            continue
        out.append({"codigo": code, "estacion": m["estacion"], "lat": float(m["latitud"]), "lon": float(m["longitud"]),
                    "meses_validos": int(obs.notna().sum()), "obs": obs, "src": {k: v.reindex(PERIOD) for k, v in src.items()}})
    return out


def oni_series() -> pd.Series:
    from ml.data.public_sources import parse_oni
    o = parse_oni((RAW / "indices" / "oni.ascii.txt").read_text(encoding="utf-8"))
    return o.set_index("date")["oni"]


def main() -> int:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    G, oni = gauges(), oni_series()
    print("Pluviómetros con las tres fuentes:", [g["estacion"] for g in G], flush=True)
    tables = {k: pd.concat([S.gauge_features(g["src"][k], oni, g["obs"]).assign(estacion=g["codigo"]) for g in G], ignore_index=True)
              for k in SOURCES}
    blocks = S.gauge_blocks(tables["B"]["fecha_objetivo"])
    meta_g = [{k: g[k] for k in ("codigo", "estacion", "lat", "lon", "meses_validos")} for g in G]
    pd.DataFrame(meta_g).to_csv(OUT / "pluviometros.csv", index=False, encoding="utf-8")
    summary = {"descripcion": "Fuente y referencia ANA en el MISMO punto (coordenadas exactas de cada pluviómetro)",
               "fuentes": SOURCES, "pluviometros": meta_g, "bloques": [[str(a.date()), str(b.date())] for a, b in blocks],
               "configuracion": {"modelos": "hiperparámetros fijos, sin Optuna", "variables": S.GAUGE_FEATURES, "horizonte": HORIZON,
                                 "semilla": SEED, "umbral_sequia": S.DROUGHT, "validacion": "5 bloques externos, ventana creciente"},
               "tareas": {}}
    for task, crit in TASKS.items():
        df = pd.concat([S.run_gauge_scenario(tables[k], task, k, blocks, SEED) for k in SOURCES], ignore_index=True)
        df.to_csv(OUT / f"predicciones_{task}.csv", index=False, encoding="utf-8", date_format="%Y-%m-%d")
        scores = S.score_table(df, task)
        scores.to_csv(OUT / f"metricas_{task}.csv", index=False, encoding="utf-8")
        tests = S.compare_scenarios(df, task, HORIZON, list(SOURCES))
        pd.DataFrame(tests).to_csv(OUT / f"pruebas_{task}.csv", index=False, encoding="utf-8")
        ev = S.drought_events(df, task)
        ev.to_csv(OUT / f"eventos_sequia_{task}.csv", index=False, encoding="utf-8", date_format="%Y-%m-%d")
        ev_sum = ev.groupby(["escenario", "modelo"])["fraccion_detectada"].mean().round(3).reset_index().to_dict("records") if not ev.empty else []
        # métricas por pluviómetro (mejor modelo no lineal, xgboost) para ver si el resultado depende de pocos puntos
        per = S.score_table(df[df["modelo"] == "xgboost"].assign(modelo=df["estacion"]), task)
        cover = df[df["y_ref"].notna()].drop_duplicates(["estacion", "fecha_objetivo"])
        summary["tareas"][task] = {
            "filas_con_referencia_ana": int(len(cover)),
            "periodo_con_referencia": [str(cover["fecha_objetivo"].min().date()), str(cover["fecha_objetivo"].max().date())],
            "metricas": scores.replace({np.nan: None}).to_dict("records"),
            "pruebas_entre_escenarios": tests, "orden_contra_ana": S.rankings(scores, task, crit),
            "meses_evento_sequia_ana": int(ev["fecha_objetivo"].nunique()) if not ev.empty else 0, "deteccion_eventos": ev_sum,
            "por_pluviometro_xgboost": per.rename(columns={"modelo": "pluviometro"}).replace({np.nan: None}).to_dict("records")}
        cols = ["escenario", "modelo"] + [c for c in scores.columns if c.startswith("ana_")]
        print(f"\n=== {task} ===\n" + scores[cols].round(3).to_string(index=False))
        print(pd.DataFrame(tests)[["modelo", "par", "n_fechas", "dif_media", "p_holm", "conclusion"]].to_string(index=False))
        print("Detección de sequías:", ev_sum)
    summary["duracion_min"] = round((time.time() - t0) / 60, 1)
    (OUT / "resumen.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print("\nResumen:", OUT / "resumen.json", f"({summary['duracion_min']} min)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
