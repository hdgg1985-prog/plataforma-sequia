"""Tablas (con pie interpretativo) y reporte Excel de una ejecución anidada."""
from __future__ import annotations

import io

import pandas as pd

ADVERTENCIA_INFERENCIA = ("La unidad estadística es el pliegue externo (5 observaciones por modelo). Los pliegues cronológicos están "
                          "relacionados en el tiempo: el intervalo t de Student entre pliegues es descriptivo y cualquier contraste es "
                          "exploratorio. Las predicciones individuales o semanas no son réplicas independientes.")
ADVERTENCIA_NESTED = ("La CV anidada estima la generalización del PROCEDIMIENTO de entrenamiento y selección a periodos futuros de "
                      "estaciones ya observadas; no garantiza el desempeño futuro ni la transferencia a cuencas no vistas.")


def caption(que: str, unidad: str, incluye: str, interpretacion: str, limitacion: str, relevancia: str) -> str:
    return (f"Qué muestra: {que} Unidad: {unidad}. Incluye: {incluye}. Interpretación admisible: {interpretacion} "
            f"Limitaciones: {limitacion} Relación con la vigilancia hídrica: {relevancia}")


def config_table(res: dict) -> pd.DataFrame:
    c, d = res.get("configuracion", {}), res.get("datos", {})
    rows = [("run_id", res.get("run_id")), ("Fuente", d.get("fuente")), ("Dataset", d.get("nombre")), ("Dataset ID", d.get("dataset_id")),
            ("SHA-256 del dataset", d.get("sha256")), ("Datos sintéticos", "SÍ – sólo prueba de flujo" if d.get("sintetico") else "no"),
            ("Frecuencia", d.get("frecuencia")), ("Tarea", c.get("task")), ("Objetivo", d.get("objetivo_etiqueta")), ("Unidad", d.get("unidad")),
            ("Horizonte", f"{c.get('horizon')} {d.get('periodo', '')}"), ("Modelos", c.get("model")), ("Métrica primaria (Optuna)", c.get("primary_metric")),
            ("Criterio de umbral", c.get("threshold_rule") if c.get("task") == "clasificacion" else "no aplica"),
            ("Ensayos por modelo y pliegue externo", c.get("trials")), ("Semilla", c.get("seed")),
            ("Validación", "Anidada temporal 5 externos × 3 internos, origen móvil expansivo, purga ≥ horizonte"),
            ("Referencia sin fuga (SPI/umbrales) hasta", d.get("referencia_sin_fuga_hasta")), ("Filas de modelado", d.get("filas")),
            ("Periodo", f"{d.get('desde')} – {d.get('hasta')}"), ("Estaciones", ", ".join(d.get("estaciones", []))),
            ("Estado", res.get("estado")), ("Inicio", res.get("inicio")), ("Fin", res.get("fin")), ("Duración (s)", res.get("duracion_s"))]
    return pd.DataFrame(rows, columns=["Elemento", "Valor"]).astype(str)


def fold_table(res: dict, model: str) -> pd.DataFrame:
    rec = res["modelos"][model]
    task = res["configuracion"]["task"]
    rows = []
    for f in rec["pliegues"]:
        m = f["metricas"]
        r = {"Pliegue": f["pliegue"], "Entrenamiento": f"{f['entrenamiento_desde']} – {f['entrenamiento_hasta']}",
             "Validación": f"{f['validacion_desde']} – {f['validacion_hasta']}", "Filas entren.": f["filas_entrenamiento"],
             "Filas valid.": f["filas_validacion"], f"Mejor {f['metrica_interna']} interno": round(f["mejor_valor_interno"], 4)}
        if task == "clasificacion":
            r.update({"ROC-AUC": m["roc_auc"], "PR-AUC": m["pr_auc"], "Precisión": m["precision"], "Recall": m["recall"], "F1": m["f1"],
                      "Exactitud balanceada": m["balanced_accuracy"], "Especificidad": m["specificity"],
                      "Brier": m["brier"] if m["brier"] is not None else "no aplica", "Umbral": f["umbral"], "Prevalencia": m["prevalencia"],
                      "AUC persistencia": f["referencias"]["persistencia"]["roc_auc"]})
        else:
            r.update({"MAE": m["mae"], "RMSE": m["rmse"], "Sesgo": m["sesgo"], "R²": m["r2"],
                      "RMSE persistencia": f["referencias"]["persistencia"]["rmse"], "RMSE climatología": f["referencias"]["climatologia"]["rmse"],
                      "Skill vs persistencia": f["referencias"]["persistencia"]["skill_rmse"]})
        rows.append(r)
    df = pd.DataFrame(rows)
    return df.round(4) if len(df) else df


def summary_table(res: dict, model: str) -> pd.DataFrame:
    rows = []
    for k, a in res["modelos"][model].get("resumen", {}).items():
        if isinstance(a, dict) and a:
            ic = a.get("ic95_t")
            rows.append({"Métrica": k, "Media": a["media"], "Desv. estándar": a.get("desv_estandar"), "Mediana": a["mediana"],
                         "Mínimo": a["minimo"], "Máximo": a["maximo"], "IC95 t entre pliegues": f"[{ic[0]:.4f}; {ic[1]:.4f}]" if ic else "—",
                         "Pliegues": a["n_pliegues"]})
    df = pd.DataFrame(rows)
    return df.round(4) if len(df) else df


def params_table(res: dict, model: str) -> pd.DataFrame:
    rows = [{"Pliegue": f["pliegue"], **{k: (round(v, 6) if isinstance(v, float) else v) for k, v in f["mejores_parametros"].items()}}
            for f in res["modelos"][model]["pliegues"]]
    return pd.DataFrame(rows).astype(str)


def trials_table(res: dict, model: str) -> pd.DataFrame:
    rows = []
    for f in res["modelos"][model]["pliegues"]:
        for t in f["ensayos"]:
            vi = list(t.get("valores_internos") or []) + [None, None, None]         # podados/fallidos: pliegues no evaluados
            rows.append({"Pliegue externo": f["pliegue"], "Ensayo": t["ensayo"], "Estado": t.get("estado", "COMPLETE"),
                         "Valor interno (media 3 pliegues)": t.get("valor"),
                         "Interno 1": vi[0], "Interno 2": vi[1], "Interno 3": vi[2], "Parámetros": str(t.get("parametros"))})
    return pd.DataFrame(rows)


def splits_table(res: dict) -> pd.DataFrame:
    rows = []
    for o in res.get("pliegues_externos", []):
        rows.append({"Nivel": "externo", "Pliegue": o["pliegue"], "Interno": "—", "Entrenamiento": f"{o['entrenamiento_desde']} – {o['entrenamiento_hasta']}",
                     "Objetivo de entrenamiento hasta": o["objetivo_entrenamiento_hasta"], "Validación": f"{o['validacion_desde']} – {o['validacion_hasta']}",
                     "Filas entren.": o["filas_entrenamiento"], "Filas valid.": o["filas_validacion"]})
        for i in res.get("pliegues_internos", {}).get(str(o["pliegue"]), []):
            rows.append({"Nivel": "interno", "Pliegue": o["pliegue"], "Interno": i["pliegue"],
                         "Entrenamiento": f"{i['entrenamiento_desde']} – {i['entrenamiento_hasta']}", "Objetivo de entrenamiento hasta": i["objetivo_entrenamiento_hasta"],
                         "Validación": f"{i['validacion_desde']} – {i['validacion_hasta']}", "Filas entren.": i["filas_entrenamiento"],
                         "Filas valid.": i["filas_validacion"]})
    return pd.DataFrame(rows)


def excel(res: dict) -> bytes:
    buf = io.BytesIO()
    d = res.get("datos", {})
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        def put(df: pd.DataFrame, sheet: str, cap: str):
            df.to_excel(xw, sheet_name=sheet[:31], index=False, startrow=2)
            ws = xw.sheets[sheet[:31]]
            ws.cell(row=1, column=1, value=cap)
        put(config_table(res), "Configuracion", caption("configuración completa de la ejecución.", "—", "todos los parámetros registrados",
                                                       "identifica de forma reproducible dataset, semilla y diseño.", "—", "trazabilidad de la evaluación."))
        put(splits_table(res), "Validacion_5x3", caption("fronteras temporales de los 5 pliegues externos y los 3 internos de cada uno.", "fechas de emisión",
                                                         "todas las ventanas", "ninguna fecha objetivo de entrenamiento alcanza la validación (purga).",
                                                         "las ventanas recientes pueden tener régimen climático distinto.", "evaluación honesta de pronósticos futuros."))
        for m, rec in res.get("modelos", {}).items():
            tag = m[:18]
            if rec["pliegues"]:
                put(fold_table(res, m), f"{tag}_pliegues", caption(f"métricas de {rec['etiqueta']} en cada pliegue externo (una fila por pliegue).",
                                                                   d.get("unidad", ""), f"{len(rec['pliegues'])} pliegues externos",
                                                                   "desempeño en periodos futuros no usados para ajustar hiperparámetros ni umbrales.",
                                                                   ADVERTENCIA_INFERENCIA, "estimación del error esperable al pronosticar."))
                put(summary_table(res, m), f"{tag}_resumen", caption("resumen entre pliegues externos.", d.get("unidad", ""), "pliegues completados",
                                                                     "tendencia central y dispersión del desempeño.", ADVERTENCIA_INFERENCIA, ADVERTENCIA_NESTED))
                put(params_table(res, m), f"{tag}_hiperparam", caption("mejores hiperparámetros internos de cada pliegue externo.", "—", "5 pliegues",
                                                                       "estabilidad de la configuración elegida.", "no implica que un valor sea causalmente mejor.",
                                                                       "robustez del procedimiento."))
                put(trials_table(res, m), f"{tag}_optuna", caption("historial de ensayos de Optuna por pliegue externo.", "métrica interna",
                                                                   "todos los ensayos", "evaluados sólo en los 3 pliegues internos.", "pocos ensayos exploran poco el espacio.",
                                                                   "transparencia de la búsqueda."))
            else:
                put(pd.DataFrame([{"Estado": rec["estado"], "Motivo": rec.get("motivo")}]), f"{tag}_estado", "Modelo sin pliegues evaluados.")
        warn = list(res.get("advertencias", [])) + [ADVERTENCIA_INFERENCIA, ADVERTENCIA_NESTED] + list(d.get("notas", []))
        put(pd.DataFrame({"Advertencia": warn}), "Advertencias", "Advertencias metodológicas de la ejecución.")
        put(pd.DataFrame(list(res.get("versiones", {}).items()), columns=["Paquete", "Versión"]), "Versiones", "Versiones de Python y paquetes.")
    return buf.getvalue()
