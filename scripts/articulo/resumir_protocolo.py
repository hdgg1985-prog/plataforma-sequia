"""Reúne las seis ejecuciones del protocolo 70/15/15 (sistemas D, B y NASA a 1 y 3 meses) en las tablas del artículo.

Salida (carpeta indicada, por defecto articulo/resultados_protocolo_<fecha>):
    tabla1_habilidad_aparente_real.csv   equivalente a la Tabla 1 (modelo elegido de cada sistema + referencias)
    tablaI4_sistema_D_h1.csv             equivalente a la Tabla I.4 (cinco modelos del sistema D a 1 mes)
    tablaI2_hiperparametros.csv          mejores hiperparámetros de cada modelo y ejecución
    pares_comunes.csv                    SS y Diebold-Mariano en los pares comunes a los tres sistemas (compromiso del acta)
    resumen_protocolo.json               todo lo anterior + probabilidad de sequía, cobertura, SHAP, sensibilidad, estabilidad
Uso: .venv/Scripts/python.exe scripts/articulo/resumir_protocolo.py [carpeta_salida]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from backend.core.config import _load_dotenv  # noqa: E402

_load_dotenv(ROOT / ".env")
from sqlalchemy import select  # noqa: E402

from backend.core.database import session_scope  # noqa: E402
from backend.models.entities import ProtocolRun  # noqa: E402
from ml.protocolo import estadistica as E  # noqa: E402
from ml.protocolo import metricas as M  # noqa: E402

ETQ = {"random_forest": "Bosque aleatorio", "xgboost": "XGBoost", "svm": "SVM", "stacking": "Apilamiento",
       "voting": "Votación"}


def cargar_ejecuciones() -> dict:
    out = {}
    with session_scope() as db:
        for r in db.execute(select(ProtocolRun).where(ProtocolRun.status == "completed", ProtocolRun.is_smoke.is_(False))
                            .order_by(ProtocolRun.id)).scalars():
            et = (r.config or {}).get("etiqueta", "")
            if not et.startswith("sistema_"):
                continue
            d = Path(r.run_dir) / "resultados"
            out[et] = {"run_id": r.run_id, "dir": d, "R": json.loads((d / "resumen.json").read_text(encoding="utf-8")),
                       "h": r.horizon, "sistema": et.split("_")[1]}
    return out


def p_holm(dm: pd.DataFrame, a: str, b: str, familia_inicia: str) -> float:
    x = dm[(dm["a"] == a) & (dm["b"] == b) & dm["familia"].str.startswith(familia_inicia)]
    return float(x["p_holm"].iloc[0]) if len(x) else np.nan


def main(salida: Path):
    salida.mkdir(parents=True, exist_ok=True)
    ej = cargar_ejecuciones()
    faltan = [f"sistema_{s}_h{h}" for s in ("NASA", "B", "D") for h in (1, 3) if f"sistema_{s}_h{h}" not in ej]
    if faltan:
        raise SystemExit(f"Faltan ejecuciones completadas: {faltan}")
    filas_t1, filas_i2, resumen = [], [], {"ejecuciones": {}}
    for h in (1, 3):
        for s in ("NASA", "B", "D"):
            e = ej[f"sistema_{s}_h{h}"]
            R, d = e["R"], e["dir"]
            g = R["ganador"]
            dmj = pd.read_csv(d / "diebold_mariano_juez.csv")
            propio, real = R["metricas_prueba"][g], R["metricas_prueba_juez"][g]
            filas_t1.append({"horizonte": h, "fila": f"Sistema {s}", "modelo_elegido": ETQ[g],
                             "r2_propio": propio["r2"], "ss_propio": propio["ss_climatologia"],
                             "rmse_juez": real["rmse"], "r_juez": real["r_pearson"], "ss_juez": real["ss_climatologia"],
                             "ss_juez_ic95_lo": real["ss_ic95"][0], "ss_juez_ic95_hi": real["ss_ic95"][1],
                             "p_holm_vs_climatologia": p_holm(dmj, g, "climatologia", "frente a"),
                             "p_holm_vs_persistencia_operativa": p_holm(dmj, g, "persistencia_operativa", "frente a"),
                             "adoptable": R["adopcion"][g]["cumple_regla"], "n_pares": R.get("n_pares_juez")})
            for ref, nombre in (("persistencia_operativa", f"Persistencia de {'CHIRPS' if s in ('B', 'D') else 'NASA POWER'}"),):
                if s in ("NASA", "B"):     # la persistencia de CHIRPS se informa una vez (desde B), la de NASA desde NASA
                    m = R["metricas_prueba_juez"][ref]
                    filas_t1.append({"horizonte": h, "fila": nombre, "rmse_juez": m["rmse"], "r_juez": m["r_pearson"],
                                     "ss_juez": m["ss_climatologia"],
                                     "p_holm_vs_climatologia": p_holm(dmj, ref, "climatologia", "referencias"),
                                     "n_pares": m["n"]})
            if s == "D":
                for ref, nombre in (("persistencia_juez", "Persistencia de PISCOp"), ("climatologia", "Climatología")):
                    m = R["metricas_prueba_juez"][ref]
                    filas_t1.append({"horizonte": h, "fila": nombre, "rmse_juez": m["rmse"], "r_juez": m.get("r_pearson"),
                                     "ss_juez": m["ss_climatologia"],
                                     "p_holm_vs_climatologia": p_holm(dmj, ref, "climatologia", "referencias")
                                     if ref != "climatologia" else np.nan, "n_pares": m["n"]})
            for m_, info in R["modelos"].items():
                for k, v in (info.get("mejores_params") or {}).items():
                    filas_i2.append({"sistema": s, "horizonte": h, "modelo": ETQ[m_], "hiperparametro": k, "valor": v})
            resumen["ejecuciones"][f"{s}_h{h}"] = {
                "run_id": e["run_id"], "ganador": g, "notas_seleccion": R.get("notas_seleccion"),
                "friedman_cv": R.get("friedman_cv"), "duracion_min": R.get("duracion_min"),
                "n_arboles": {m_: R["modelos"][m_].get("n_arboles") for m_ in R["modelos"]},
                "pesos_hibridos": {m_: R["modelos"][m_].get("pesos") for m_ in ("stacking", "voting")},
                "calibracion": R["calibracion"][g]}
    t1 = pd.DataFrame(filas_t1)
    t1.to_csv(salida / "tabla1_habilidad_aparente_real.csv", index=False)
    pd.DataFrame(filas_i2).to_csv(salida / "tablaI2_hiperparametros.csv", index=False)

    # Tabla I.4: los cinco modelos del sistema D a 1 mes
    e = ej["sistema_D_h1"]
    R, d = e["R"], e["dir"]
    cv = pd.read_csv(d / "cv_rmse_pliegues.csv", index_col=0)
    sel = pd.read_csv(d / "seleccion.csv").set_index("modelo")
    dmj = pd.read_csv(d / "diebold_mariano_juez.csv")
    filas = []
    for m_ in R["modelos"]:
        pj = R["metricas_prueba_juez"][m_]
        filas.append({"modelo": ETQ[m_] + (" (elegido)" if m_ == R["ganador"] else ""),
                      "rmse_cv_media": cv[m_].mean(), "rmse_cv_de": cv[m_].std(ddof=1),
                      "rmse_validacion": sel.loc[m_, "rmse_validacion"],
                      "rmse_prueba": pj["rmse"], "rmse_prueba_ic95_lo": pj["rmse_ic95"][0], "rmse_prueba_ic95_hi": pj["rmse_ic95"][1],
                      "r": pj["r_pearson"], "ss": pj["ss_climatologia"],
                      "p_holm_vs_climatologia": p_holm(dmj, m_, "climatologia", "frente a")})
    pd.DataFrame(filas).to_csv(salida / "tablaI4_sistema_D_h1.csv", index=False)
    # comparaciones entre modelos del sistema D a 1 mes (contra el juez = objetivo en D)
    dmo = pd.read_csv(d / "diebold_mariano.csv")
    entre = dmo[dmo["familia"] == "entre modelos"]
    g = R["ganador"]
    pj = R["metricas_prueba_juez"][g]
    resumen["sistema_D_h1"] = {
        "ganador": g, "p_holm_min_entre_modelos": float(entre["p_holm"].min()) if len(entre) else None,
        "probabilidad_sequia": {k: pj.get(k) for k in ("brier", "bss", "auc", "prevalencia_sequia")},
        "deteccion_determinista": {k: pj.get(k) for k in ("det_pod", "det_far", "det_pofd")},
        "cobertura_conformal": {k: pj.get(k) for k in ("cobertura_80", "cobertura_95")},
        "sigma": R["calibracion"][g]["sigma"], "shap": R.get("shap"), "sensibilidad": R.get("sensibilidad"),
        "estabilidad": pd.read_csv(d / "estabilidad.csv").to_dict(orient="records")}

    # pares comunes a los tres sistemas (compromiso del acta)
    filas_pc = []
    for h in (1, 3):
        preds = {}
        for s in ("NASA", "B", "D"):
            e = ej[f"sistema_{s}_h{h}"]
            p = pd.read_csv(e["dir"] / "predicciones_prueba.csv", parse_dates=["date", "target_date"])
            g = e["R"]["ganador"]
            preds[s] = p[["_grupo", "date", "y_juez", f"pred_{g}", "persistencia_operativa", "persistencia_juez"]].rename(
                columns={f"pred_{g}": f"pred_{s}", "persistencia_operativa": f"pers_{s}", "y_juez": f"juez_{s}",
                         "persistencia_juez": f"pjuez_{s}"})
        c = preds["NASA"].merge(preds["B"], on=["_grupo", "date"]).merge(preds["D"], on=["_grupo", "date"])
        c = c.dropna(subset=["juez_D", "pred_NASA", "pred_B", "pred_D"]).reset_index(drop=True)
        c["y_spi3"] = c["juez_D"]
        perd = {k: E.perdida_por_fecha(c.dropna(subset=[col]), col) for k, col in
                (("NASA", "pred_NASA"), ("B", "pred_B"), ("D", "pred_D"), ("pers_CHIRPS", "pers_B"),
                 ("pers_NASA", "pers_NASA"), ("pers_PISCOp", "pjuez_D"))}
        c["_clim"] = 0.0
        perd["climatologia"] = E.perdida_por_fecha(c, "_clim")
        for k, col in (("NASA", "pred_NASA"), ("B", "pred_B"), ("D", "pred_D"), ("pers_CHIRPS", "pers_B"),
                       ("pers_NASA", "pers_NASA"), ("pers_PISCOp", "pjuez_D")):
            cc = c.dropna(subset=[col])
            filas_pc.append({"horizonte": h, "pronostico": k, "n_pares": len(cc),
                             "ss_juez": M.habilidad(cc["y_spi3"], cc[col], np.zeros(len(cc))),
                             "rmse_juez": float(np.sqrt(np.mean((cc[col] - cc["y_spi3"]) ** 2)))})
        pv = {f"D vs {b}": E.diebold_mariano(perd["D"], perd[b], h)["p"] for b in ("NASA", "B", "pers_CHIRPS")}
        pv.update({f"{a} vs climatologia": E.diebold_mariano(perd[a], perd["climatologia"], h)["p"]
                   for a in ("NASA", "B", "D", "pers_PISCOp")})
        adj = E.holm(pv)
        for k, v in pv.items():
            a, b = k.split(" vs ")
            r = E.diebold_mariano(perd[a], perd[b], h)
            filas_pc.append({"horizonte": h, "pronostico": f"DM {k}", "n_pares": r["T"], "dm": r["dm"], "p": v,
                             "p_holm": adj[k]})
    pd.DataFrame(filas_pc).to_csv(salida / "pares_comunes.csv", index=False)
    resumen["tabla1"] = t1.to_dict(orient="records")
    resumen["pares_comunes"] = filas_pc
    (salida / "resumen_protocolo.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False, default=str),
                                                   encoding="utf-8")
    pd.set_option("display.width", 220)
    print(t1.round(3).to_string(index=False))
    print()
    print(pd.read_csv(salida / "tablaI4_sistema_D_h1.csv").round(3).to_string(index=False))
    print()
    print(pd.DataFrame(filas_pc).round(3).to_string(index=False))
    print()
    print(json.dumps(resumen["sistema_D_h1"] | {"estabilidad": None}, indent=1, ensure_ascii=False, default=str)[:3000])
    print(json.dumps({k: {kk: v[kk] for kk in ("ganador", "notas_seleccion", "friedman_cv", "pesos_hibridos")}
                      for k, v in resumen["ejecuciones"].items()}, indent=1, ensure_ascii=False, default=str)[:3000])


if __name__ == "__main__":
    destino = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT.parent / "articulo" / "resultados_protocolo_2026-11-28"
    main(destino)
