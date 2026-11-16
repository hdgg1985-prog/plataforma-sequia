"""Tablas y figuras de la Fase 3 (mismas en la interfaz y en PDF/DOCX/XLSX), cada una con su caption."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ml.evaluation.nested_eval import FOLD_DEP, NESTED_NOTE, SCOPE_NOTE, SELECTION_WARNING, cap
from ml.viz.figures import OKABE_ITO, Figura, _layout
from reporting.builder import Documento, Tabla

VIG = "orienta qué tan confiable es el pronóstico para priorizar la vigilancia; no constituye alerta oficial."


def _src(out: dict) -> str:
    d = out.get("datos", {})
    return f"Ejecución {str(out['run_id'])[:8]} · {d.get('nombre', '')} · SHA-256 {str(d.get('sha256'))[:12]}…" + (" · SINTÉTICO" if out.get("sintetico") else "")


def _scope(out: dict, models) -> str:
    return f"tarea {out['tarea']}, horizonte {out['horizonte']} {out.get('datos', {}).get('periodo', '')}, modelos {', '.join(models)}, pliegues externos 1–5"


def tables(out: dict) -> list[tuple[str, Tabla]]:
    src, task = _src(out), out["tarea"]
    unit = out.get("datos", {}).get("unidad", "")
    models = list(out["por_pliegue"])
    t = []
    ctl = pd.DataFrame(out["integridad"]["controles"])
    t.append(("integridad", Tabla(ctl, "Validación de integridad antes de calcular métricas", "—", src,
                                  cap("los controles de integridad (pliegues completos, identificadores, presencia de observado/predicción, clases, "
                                      "repeticiones, mismas poblaciones, procedencia).", "estado del control", _scope(out, models), f"{len(ctl)} controles",
                                      "lectura de results.json de Fase 2 sin reentrenar", "sólo se evalúan los pliegues marcados como evaluables.",
                                      "un control en «error» invalida la comparación afectada.", VIG))))
    comp = pd.DataFrame(out["completitud"])
    t.append(("completitud", Tabla(comp, "Completitud y alertas", "pliegues", src,
                                   cap("cuántos pliegues externos están guardados y son evaluables por modelo, y los motivos de exclusión.", "conteo",
                                       _scope(out, models), "por modelo", "conteo de pliegues", "los no evaluables no reciben métricas inventadas.",
                                       "con menos de 5 pliegues la comparación es exploratoria.", VIG))))
    cfg = pd.DataFrame([{"elemento": k, "Fase 2 (registrado)": str(v)} for k, v in out["configuracion_fase2"].items()]
                       + [{"elemento": f"evaluación: {k}", "Fase 2 (registrado)": str(v)} for k, v in out["configuracion_evaluacion"].items()])
    t.append(("configuracion", Tabla(cfg, "Registro de configuración (Fase 2 y evaluación)", "—", src,
                                     cap("la configuración original de Fase 2 y la de esta evaluación.", "—", _scope(out, models), "—", "—",
                                         "permite reproducir el análisis.", "si el umbral se modificó, el análisis es una sensibilidad exploratoria.", VIG))))
    for m in models:
        rows = []
        for r in out["por_pliegue"][m]:
            rr = {k: v for k, v in r.items() if k not in ("hiperparametros",) and not isinstance(v, (dict, list))}
            rows.append(rr)
        df = pd.DataFrame(rows)
        num = df.select_dtypes("number").columns
        df[num] = df[num].round(4)
        metodo = ("umbral registrado en Fase 2 (OOF interno); métricas recalculadas sobre outer_val guardado" if task == "clasificacion"
                  else "errores en unidades del objetivo; sesgo = predicción − observación; R² = NSE = 1 − SSE/SST; KGE (2009)")
        t.append((f"pliegue_{m}", Tabla(df.astype(str), f"Métricas por pliegue externo – {m}", unit or "adimensional", src,
                                        cap("una fila por pliegue externo con métricas sobre outer_val.", f"métricas ({unit or 'adimensional'})", _scope(out, [m]),
                                            f"{len(df)} pliegues", metodo, "desempeño en periodos futuros no usados para ajustar.",
                                            "el «mejor valor interno» de Optuna NO es una métrica externa. " + FOLD_DEP, VIG))))
        s = pd.DataFrame([{"métrica": k, **v} for k, v in out["resumen"][m].items() if v.get("n_pliegues")])
        if len(s):
            t.append((f"resumen_{m}", Tabla(s.round(4), f"Resumen entre pliegues – {m}", unit or "adimensional", src,
                                            cap("media, desviación estándar, mediana, mínimo y máximo de los pliegues evaluables.", unit or "adimensional",
                                                _scope(out, [m]), f"{int(s['n_pliegues'].max())} pliegues", "estadísticos descriptivos por pliegue (unidad = pliegue)",
                                                "tendencia central y estabilidad entre periodos.", "las predicciones individuales no son réplicas independientes.", VIG))))
        hp = pd.DataFrame([{"pliegue": r["pliegue"], **{k: str(v) for k, v in (r.get("hiperparametros") or {}).items()}} for r in out["por_pliegue"][m]])
        t.append((f"hiper_{m}", Tabla(hp, f"Hiperparámetros usados por pliegue (Fase 2) – {m}", "—", src,
                                      cap("los hiperparámetros elegidos en los 3 pliegues internos de cada pliegue externo.", "—", _scope(out, [m]), "5 pliegues",
                                          "registro de Fase 2 (no se vuelven a buscar)", "trazabilidad del modelo evaluado.", "no implican causalidad.", VIG))))
    if out.get("por_grupo"):
        g = pd.DataFrame(out["por_grupo"]).round(4)
        t.append(("grupos", Tabla(g.astype(str), f"Desempeño por {out['configuracion_evaluacion']['resumen']}", unit, src,
                                  cap("el desempeño desagregado por estación o mes objetivo, con su soporte.", unit, _scope(out, models), f"{len(g)} grupos",
                                      "agregación descriptiva de predicciones externas", "sólo comparar grupos con «soporte_suficiente» = True.",
                                      "grupos pequeños dan estimaciones inestables; no es inferencia.", VIG))))
    st = out["estadistica"]["pliegues"]
    if st.get("wilcoxon_holm"):
        w = pd.DataFrame(st["wilcoxon_holm"]).round(4)
        fr = st.get("friedman", {})
        t.append(("wilcoxon", Tabla(w.astype(str), f"Comparación pareada por pliegue ({out['estadistica']['metrica']})", "diferencia de métrica; p", src,
                                    cap(f"Friedman global ({fr.get('estado')}; p = {fr.get('p', '—')}) y Wilcoxon bilateral por pares con Holm.",
                                        out["estadistica"]["metrica"], _scope(out, models), f"{st['n_pliegues_completos']} pliegues completos",
                                        st["metodo"], "diferencias consistentes entre pliegues sugieren ventaja de un modelo.", FOLD_DEP,
                                        "no declarar un modelo superior sólo por un p-valor."))))
    if out["estadistica"]["pronosticos"]:
        dm = pd.DataFrame([{k: (str(v) if isinstance(v, dict) else v) for k, v in r.items()} for r in out["estadistica"]["pronosticos"]])
        t.append(("dm", Tabla(dm.astype(str), "Comparación de pronósticos con errores pareados (Diebold–Mariano y bootstrap por bloques)", "pérdida", src,
                              cap("diferencias de pérdida entre pronósticos pareados por fecha y estación.", "pérdida cuadrática / Brier", _scope(out, models),
                                  "fechas de las 5 ventanas externas", "DM con HAC Newey–West (L = max(h−1, ⌊n^1/3⌋)) y corrección HLN; bootstrap de bloques móviles",
                                  "un estadístico negativo indica menor pérdida del primero.", "muestras cortas reducen la fiabilidad del HAC; p corregidos por Holm.", VIG))))
    rk = out["ranking"]
    if rk["tabla"]:
        t.append(("ranking", Tabla(pd.DataFrame(rk["tabla"]).round(4), "Clasificación comparativa (EXPLORATORIA)", rk["metrica"], src,
                                   cap("el orden de los modelos por la media de la métrica primaria externa.", rk["metrica"], _scope(out, models), "5 pliegues",
                                       "media entre pliegues", "orientación preliminar.", SELECTION_WARNING, "confirmar con prueba independiente antes de decidir."))))
    return t


def figures(out: dict) -> list[tuple[str, Figura]]:
    src, task = _src(out), out["tarea"]
    unit = out.get("datos", {}).get("unidad", "")
    models = list(out["por_pliegue"])
    figs = []
    metric = "roc_auc" if task == "clasificacion" else "rmse"
    fig = go.Figure()
    for k, m in enumerate(models):
        rows = [r for r in out["por_pliegue"][m] if r["evaluable"]]
        fig.add_trace(go.Scatter(x=[f"E{r['pliegue']}" for r in rows], y=[r.get(metric) for r in rows], mode="lines+markers", name=m,
                                 line=dict(color=OKABE_ITO[k % 10])))
    _layout(fig, f"{metric} por modelo y pliegue externo", "Pliegue externo", metric)
    figs.append(("metrica_pliegue", Figura(fig, "Métrica primaria por modelo y pliegue", cap(
        "la métrica primaria externa de cada modelo en cada pliegue.", f"{metric} ({unit or 'adimensional'})", _scope(out, models),
        "5 pliegues por modelo", "recalculada desde outer_val guardado", "líneas que se cruzan indican que ningún modelo domina en todos los periodos.",
        FOLD_DEP, VIG), src)))
    fig = go.Figure()
    for k, m in enumerate(models):
        fig.add_trace(go.Box(y=[r.get(metric) for r in out["por_pliegue"][m] if r["evaluable"]], name=m, boxpoints="all", marker_color=OKABE_ITO[k % 10]))
    _layout(fig, f"Dispersión de {metric} entre pliegues", "", metric)
    figs.append(("dispersion", Figura(fig, "Dispersión entre pliegues", cap("la variabilidad de la métrica entre los pliegues externos.", metric,
                                       _scope(out, models), "5 puntos por modelo", "caja y puntos individuales", "cajas anchas = desempeño inestable entre periodos.",
                                       "con 5 puntos los cuartiles son aproximados.", VIG), src)))
    if task == "clasificacion":
        for m in models:
            cv = out["curvas"].get(m, {})
            f2 = make_subplots(rows=1, cols=2, subplot_titles=("ROC", "Precisión–exhaustividad"))
            skipped, prevs = [], []
            for j, (k, c) in enumerate(cv.items()):
                if not c["calculable"]:
                    skipped.append(f"E{k}")
                    continue
                col = OKABE_ITO[j % 10]
                r = next(x for x in out["por_pliegue"][m] if str(x["pliegue"]) == k)
                f2.add_trace(go.Scatter(x=c["roc"]["fpr"], y=c["roc"]["tpr"], mode="lines", line=dict(color=col),
                                        name=f"E{k} AUC {r.get('roc_auc', 0):.2f} (P={c['positivos']}, N={c['negativos']})"), row=1, col=1)
                f2.add_trace(go.Scatter(x=c["pr"]["recall"], y=c["pr"]["precision"], mode="lines", line=dict(color=col), showlegend=False), row=1, col=2)
                f2.add_trace(go.Scatter(x=[0, 1], y=[c["prevalencia"]] * 2, mode="lines", line=dict(color=col, dash="dot", width=1), showlegend=False,
                                        hovertemplate=f"prevalencia E{k}: {c['prevalencia']:.3f}"), row=1, col=2)
                prevs.append(c["prevalencia"])
            f2.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="gray"), name="No discriminación"), row=1, col=1)
            f2.update_xaxes(title_text="Tasa de falsos positivos", row=1, col=1)
            f2.update_yaxes(title_text="Sensibilidad", row=1, col=1)
            f2.update_xaxes(title_text="Recall", row=1, col=2)
            f2.update_yaxes(title_text="Precisión", row=1, col=2)
            _layout(f2, f"ROC y PR por pliegue – {m}", "", "", height=440)
            figs.append((f"rocpr_{m}", Figura(f2, f"Curvas ROC y PR – {m}", cap(
                "curvas ROC (diagonal = no discriminación) y PR (línea punteada = prevalencia de la clase positiva, nivel sin habilidad) por pliegue.",
                "tasas 0–1; clase positiva = 1 (riesgo)", _scope(out, [m]), f"positivos/negativos por pliegue en la leyenda; prevalencias {', '.join(f'{p:.2f}' for p in prevs)}",
                "curvas de puntajes guardados, sin interpolación ni agrupación entre pliegues", "curvas por encima de su referencia indican habilidad.",
                ("pliegues omitidos por tener una sola clase: " + ", ".join(skipped) + ". " if skipped else "") + "las curvas no dependen del umbral.", VIG), src)))
            cm = out["confusion"].get(m, {})
            n = len(cm)
            f3 = make_subplots(rows=2, cols=max(n, 1), subplot_titles=[f"E{k} conteos (umbral {v['umbral']:.3f})" for k, v in cm.items()]
                               + [f"E{k} normalizada por fila" for k in cm], vertical_spacing=0.18)
            for j, (k, v) in enumerate(cm.items(), 1):
                z = np.array(v["conteos"])
                zn = np.array(v["normalizada_fila"])
                lab = ["No riesgo (0)", "Riesgo (1)"]
                f3.add_trace(go.Heatmap(z=z, x=["Pred. 0", "Pred. 1"], y=lab, text=z, texttemplate="%{text}", colorscale="Blues", showscale=False), row=1, col=j)
                f3.add_trace(go.Heatmap(z=zn, x=["Pred. 0", "Pred. 1"], y=lab, text=zn.round(2), texttemplate="%{text}", colorscale="Greens", zmin=0, zmax=1,
                                        showscale=False), row=2, col=j)
            f3.update_yaxes(autorange="reversed")
            _layout(f3, f"Matrices de confusión por pliegue – {m}", "", "", height=520)
            fn = sum(v["conteos"][1][0] for v in cm.values())
            fp = sum(v["conteos"][0][1] for v in cm.values())
            figs.append((f"cm_{m}", Figura(f3, f"Matrices de confusión – {m}", cap(
                "conteos (fila superior) y proporciones normalizadas por fila real (fila inferior) por pliegue. Orden de clases: 0 = sin riesgo, 1 = riesgo.",
                "casos estación-fecha", _scope(out, [m]), f"falsos negativos totales {fn}, falsos positivos {fp}",
                "umbral registrado en Fase 2 (OOF interno)" if not out["sensibilidad_exploratoria"] else "umbral MODIFICADO (sensibilidad exploratoria)",
                "los falsos negativos son eventos de riesgo no anticipados (costo operacional alto); los falsos positivos, falsas alarmas.",
                "el umbral no se optimizó con estas matrices; el costo relativo FN/FP es una decisión de gestión, no de la métrica.", VIG), src)))
    else:
        for m in models:
            f4 = go.Figure()
            for j, r in enumerate(out["por_pliegue"][m]):
                f4.add_trace(go.Bar(x=[f"E{r['pliegue']}"], y=[r.get("sesgo")], name=f"E{r['pliegue']}", marker_color=OKABE_ITO[j % 10], showlegend=False,
                                    error_y=dict(type="data", array=[r.get("mae")], visible=True)))
            _layout(f4, f"Sesgo (± MAE) por pliegue – {m}", "Pliegue externo", f"Sesgo predicción − observación ({unit})")
            figs.append((f"err_{m}", Figura(f4, f"Error de regresión por pliegue – {m}", cap(
                "el sesgo medio (barra) y el error absoluto medio (bigote) en cada pliegue.", unit, _scope(out, [m]), "5 pliegues",
                "sesgo = media(pred − obs); MAE = media|pred − obs|", "sesgos negativos = subestimación del caudal/índice.",
                "un sesgo cercano a 0 no implica errores pequeños; ver MAE.", VIG), src)))
    fig = go.Figure()
    for k, m in enumerate(models):
        rows = out["por_pliegue"][m]
        key = "roc_auc" if task == "clasificacion" else "rmse"
        fig.add_trace(go.Bar(x=[f"E{r['pliegue']}" for r in rows], y=[r.get(key) for r in rows], name=m, marker_color=OKABE_ITO[k % 10]))
    ref_key = "roc_auc_persistencia" if task == "clasificacion" else "rmse_persistencia"
    first = out["por_pliegue"][models[0]] if models else []
    fig.add_trace(go.Scatter(x=[f"E{r['pliegue']}" for r in first], y=[r.get(ref_key) for r in first], mode="markers+lines", name="Persistencia",
                             marker=dict(symbol="x", size=11, color="black")))
    if task == "regresion":
        fig.add_trace(go.Scatter(x=[f"E{r['pliegue']}" for r in first], y=[r.get("rmse_climatologia") for r in first], mode="markers+lines",
                                 name="Climatología", marker=dict(symbol="diamond", size=9, color="#999999")))
    fig.update_layout(barmode="group")
    _layout(fig, "Comparación con referencias en los mismos pliegues", "Pliegue externo", "ROC-AUC" if task == "clasificacion" else f"RMSE ({unit})")
    figs.append(("baselines", Figura(fig, "Comparación con persistencia y climatología", cap(
        "el desempeño de cada modelo frente a referencias sin aprendizaje evaluadas en EXACTAMENTE el mismo pliegue.",
        "ROC-AUC" if task == "clasificacion" else f"RMSE ({unit})", _scope(out, models), "5 pliegues", "referencias calculadas por la Fase 2 en el mismo outer_val",
        "un modelo útil supera a la persistencia de forma consistente.", FOLD_DEP, "si no supera a la persistencia no aporta información nueva."), src)))
    return figs


def document(out: dict, author: str, version: str) -> Documento:
    doc = Documento("Evaluación de modelos – validación cruzada anidada 5×3", "Científico", author, _src(out), version)
    doc.h("1. Alcance y advertencias")
    for w in out["advertencias"] + [SELECTION_WARNING, FOLD_DEP]:
        doc.p(w)
    for key, tb in tables(out):
        doc.tabla(tb)
    doc.h("2. Figuras")
    for key, fg in figures(out):
        doc.figura(fg)
    doc.conclusiones += [NESTED_NOTE, SCOPE_NOTE, SELECTION_WARNING]
    if out.get("sintetico"):
        doc.conclusiones.insert(0, "Datos SINTÉTICOS: este reporte sólo demuestra el funcionamiento.")
    return doc
