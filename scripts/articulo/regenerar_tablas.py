"""Regenera las tablas a 1 mes del artículo a partir de ``resultados_articulo/``.

Uso (desde la raíz del repositorio):

    python scripts/articulo/regenerar_tablas.py            # escribe en resultados_articulo/tablas/
    python scripts/articulo/regenerar_tablas.py --salida otra_carpeta

Solo lee los archivos guardados de las tres corridas a 1 mes (sistemas NASA, B y D); no reentrena
modelos ni necesita los registros de la ANA. Produce:

- ``tabla1_h1.csv``: bloque a 1 mes de la Tabla 1 (habilidad aparente y real, IC95 y p de Holm).
- ``tablaI7_metricas_D_h1.csv``: Tabla I.7 (métricas complementarias de los cinco modelos del sistema D).
- ``tablaI9_configuracion.csv``: Tabla I.9 (entradas, objetivo, juez, modelo elegido y pesos de los híbridos).
- ``verificacion_entradas_B_D.txt``: comprobación de que B y D usan los mismos 33 predictores.

Las p de Holm se toman de ``diebold_mariano_juez.csv`` (Diebold-Mariano con la corrección de Harvey et al.
y varianza de Newey-West sobre la pérdida mensual promediada entre puntos, Holm entre los cinco modelos de
cada sistema y, para las referencias, entre las referencias).
"""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]
RES = RAIZ / "resultados_articulo"
SISTEMAS = {
    "NASA": {"entrada": "NASA POWER", "objetivo": "SPI-3 de NASA POWER", "etiqueta": "NASA POWER → NASA POWER"},
    "B": {"entrada": "CHIRPS", "objetivo": "SPI-3 de CHIRPS", "etiqueta": "CHIRPS → CHIRPS"},
    "D": {"entrada": "CHIRPS", "objetivo": "SPI-3 de PISCOp", "etiqueta": "CHIRPS → PISCOp"},
}
NOMBRES = {"random_forest": "Bosque aleatorio", "xgboost": "XGBoost", "svm": "SVM",
           "stacking": "Apilamiento", "voting": "Votación"}
MODELOS = list(NOMBRES)
PREDICTORES = ["p_log", "p_log_lag1", "p_log_lag2", "p_sum3_log", "p_sum6_log", "p_sum12_log", "spi1", "spi3",
               "spi6", "spi12", "spi3_lag1", "spi3_lag2", "spi3_delta", "t2m_c", "t2m_anom", "dtr_c", "rh_pct",
               "rh_anom", "wind_ms", "radiation_mj", "evap_flux_mj", "oni", "oni_lag1", "oni_lag3", "oni_delta3",
               "month_sin", "month_cos", "tmonth_sin", "tmonth_cos", "latitude", "longitude", "elevation_m",
               "is_sierra"]


def cargar(s: str) -> dict:
    c = RES / f"sistema_{s}_h1"
    return {
        "pred": pd.read_csv(c / "predicciones_prueba.csv"),
        "met": pd.read_csv(c / "metricas_prueba_juez.csv", index_col=0),
        "dm": pd.read_csv(c / "diebold_mariano_juez.csv"),
        "sel": json.load(open(c / "seleccion_e_hibridos.json", encoding="utf8")),
        "cfg": json.load(open(c / "config.json", encoding="utf8")),
    }


def p_holm(dm: pd.DataFrame, a: str, b: str = "climatologia") -> float:
    x = dm[(dm["a"] == a) & (dm["b"] == b)]
    return float(x["p_holm"].iloc[0]) if len(x) else np.nan


def ic(txt) -> tuple[float, float]:
    if isinstance(txt, str):
        lo, hi = ast.literal_eval(txt)
        return float(lo), float(hi)
    return (np.nan, np.nan)


def habilidad_propia(pred: pd.DataFrame, modelo: str) -> tuple[float, float]:
    """R² y SS del modelo contra el SPI-3 de su propio producto de entrenamiento (columna y_spi3)."""
    d = pred.dropna(subset=["y_spi3"])
    e = d[f"pred_{modelo}"] - d["y_spi3"]
    ecm = float((e ** 2).mean())
    r2 = 1 - ecm / float(((d["y_spi3"] - d["y_spi3"].mean()) ** 2).mean())
    ss = 1 - ecm / float((d["y_spi3"] ** 2).mean())
    return r2, ss


def fmt_p(x):
    if x is None or np.isnan(x):
        return ""
    return "< 0,001" if x < 0.001 else fmt(x)


def fmt(x, n=3):
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{n}f}".replace(".", ",")


def tabla1(datos: dict) -> pd.DataFrame:
    filas = []
    for s, info in SISTEMAS.items():
        d = datos[s]
        m = d["sel"]["modelo_elegido"]
        r2p, ssp = habilidad_propia(d["pred"], m)
        lo, hi = ic(d["met"].loc[m, "ss_ic95"])
        filas.append({"Sistema o referencia": info["etiqueta"], "Modelo elegido": NOMBRES[m],
                      "R² propio": fmt(r2p, 2), "SS propio": fmt(ssp, 2),
                      "RMSE (SPI)": fmt(d["met"].loc[m, "rmse"]), "r": fmt(d["met"].loc[m, "r_pearson"], 2),
                      "SS [IC95]": f"{fmt(d['met'].loc[m, 'ss_climatologia'])} [{fmt(lo, 2)}; {fmt(hi, 2)}]",
                      "p de Holm": fmt_p(p_holm(d["dm"], m)), "n pares": int(d["met"].loc[m, "n"])})
    for s, nombre in [("B", "Persistencia de CHIRPS"), ("NASA", "Persistencia de NASA POWER")]:
        d = datos[s]
        filas.append({"Sistema o referencia": nombre, "RMSE (SPI)": fmt(d["met"].loc["persistencia_operativa", "rmse"]),
                      "r": fmt(d["met"].loc["persistencia_operativa", "r_pearson"], 2),
                      "SS [IC95]": fmt(d["met"].loc["persistencia_operativa", "ss_climatologia"]),
                      "p de Holm": fmt_p(p_holm(d["dm"], "persistencia_operativa")),
                      "n pares": int(d["met"].loc["persistencia_operativa", "n"])})
    d = datos["D"]
    filas.append({"Sistema o referencia": "Persistencia de PISCOp", "RMSE (SPI)": fmt(d["met"].loc["persistencia_juez", "rmse"]),
                  "r": fmt(d["met"].loc["persistencia_juez", "r_pearson"], 2),
                  "SS [IC95]": fmt(d["met"].loc["persistencia_juez", "ss_climatologia"]),
                  "p de Holm": fmt_p(p_holm(d["dm"], "persistencia_juez")), "n pares": int(d["met"].loc["persistencia_juez", "n"])})
    filas.append({"Sistema o referencia": "Climatología", "RMSE (SPI)": fmt(d["met"].loc["climatologia", "rmse"]),
                  "SS [IC95]": fmt(0.0), "n pares": int(d["met"].loc["climatologia", "n"])})
    return pd.DataFrame(filas)


def tabla_i7(datos: dict) -> pd.DataFrame:
    met = datos["D"]["met"]
    filas = []
    for m in MODELOS:
        r = met.loc[m]
        lo80, lo95 = r["cobertura_80"] * 100, r["cobertura_95"] * 100
        filas.append({"Modelo": NOMBRES[m], "MAE": fmt(r["mae"]),
                      "POD": f"{fmt(r['det_pod'])} ({int(r['det_aciertos'])}/{int(r['det_aciertos'] + r['det_omisiones'])})",
                      "Brier": fmt(r["brier"], 4), "BSS": fmt(r["bss"]), "AUC": fmt(r["auc"]),
                      "Cobertura 80 % / 95 % (%)": f"{fmt(lo80, 1)} / {fmt(lo95, 1)}"})
    return pd.DataFrame(filas)


def tabla_i9(datos: dict) -> pd.DataFrame:
    filas = []
    for s, info in SISTEMAS.items():
        d = datos[s]
        sel, cfg = d["sel"], d["cfg"]
        pa, pv = sel["pesos_apilamiento"], sel["pesos_votacion"]
        motivo = "menor RMSE de validación" if not sel["notas_seleccion"] else "regla de parsimonia"
        filas.append({"Sistema": s, "Lluvia de entrada": info["entrada"],
                      "Otras entradas": "Meteorología de NASA POWER, ONI, estacionalidad y geografía",
                      "Versión de entrada": cfg.get("version_entrada"), "Objetivo de entrenamiento": info["objetivo"],
                      "Juez": f"SPI-3 de PISCOp (versión {cfg.get('version_juez')})",
                      "Modelo elegido": f"{NOMBRES[sel['modelo_elegido']]} ({motivo})",
                      "Pesos apilamiento (BA/XGB/SVM)": " / ".join(fmt(pa[k], 2) for k in ("random_forest", "xgboost", "svm")),
                      "Pesos votación (BA/XGB/SVM)": " / ".join(fmt(pv[k], 2) for k in ("random_forest", "xgboost", "svm")),
                      "alpha del apilamiento": fmt(sel["mejores_parametros"]["stacking"]["alpha"], 2),
                      "p de la votación": fmt(sel["mejores_parametros"]["voting"]["p"], 1)})
    return pd.DataFrame(filas)


def verificar_entradas(datos: dict) -> str:
    b, d = datos["B"]["pred"], datos["D"]["pred"]
    m = b.merge(d, on=["station_code", "date"], suffixes=("_b", "_d"))
    distintos = [c for c in PREDICTORES if not np.allclose(m[c + "_b"], m[c + "_d"], equal_nan=True)]
    obj_igual = np.allclose(m["y_spi3_b"], m["y_spi3_d"], equal_nan=True)
    juez_igual = np.allclose(m["y_juez_b"], m["y_juez_d"], equal_nan=True)
    return (f"Pares punto-mes comunes a B y D: {len(m)}\n"
            f"Predictores comparados: {len(PREDICTORES)}; distintos: {distintos or 'ninguno'}\n"
            f"Objetivo de entrenamiento igual: {obj_igual} (B usa el SPI-3 de CHIRPS y D el de PISCOp)\n"
            f"Juez igual: {juez_igual}\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--salida", type=Path, default=RES / "tablas")
    a = ap.parse_args()
    a.salida.mkdir(parents=True, exist_ok=True)
    datos = {s: cargar(s) for s in SISTEMAS}
    t1, t7, t9 = tabla1(datos), tabla_i7(datos), tabla_i9(datos)
    t1.to_csv(a.salida / "tabla1_h1.csv", index=False)
    t7.to_csv(a.salida / "tablaI7_metricas_D_h1.csv", index=False)
    t9.to_csv(a.salida / "tablaI9_configuracion.csv", index=False)
    ver = verificar_entradas(datos)
    (a.salida / "verificacion_entradas_B_D.txt").write_text(ver, encoding="utf8")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print("Tabla 1 (1 mes)\n", t1.to_string(index=False), "\n")
        print("Tabla I.7\n", t7.to_string(index=False), "\n")
        print("Tabla I.9\n", t9.to_string(index=False), "\n")
    print(ver)
    print(f"Tablas escritas en {a.salida}")


if __name__ == "__main__":
    main()
