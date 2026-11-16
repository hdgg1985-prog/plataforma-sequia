"""Figuras del entrenamiento anidado 5×3 (Plotly). Cada figura incluye un pie interpretativo."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.metrics import precision_recall_curve, roc_curve

from ml.nested.report import ADVERTENCIA_INFERENCIA, caption
from ml.viz.figures import OKABE_ITO, Figura, _layout

VIG = "apoya la vigilancia de sequía al cuantificar qué tan confiable es el pronóstico; no reemplaza los avisos oficiales."


def cv_diagram(res: dict, fuente: str) -> Figura:
    fig = go.Figure()
    y, labels = 0, []
    def bar(y, a, b, color, name, show):
        ms = max((pd.Timestamp(b) - pd.Timestamp(a)).total_seconds() * 1000, 86_400_000)    # en ejes de fecha la longitud va en ms
        fig.add_trace(go.Bar(x=[ms], y=[y], base=[pd.Timestamp(a).isoformat()], orientation="h", marker_color=color,
                             name=name, showlegend=show, legendgroup=name, hovertemplate=f"{name}: {a} – {b}<extra></extra>"))
    shown = set()
    for o in res["pliegues_externos"]:
        for kind, a, b, col in (("Entrenamiento externo", o["entrenamiento_desde"], o["objetivo_entrenamiento_hasta"], OKABE_ITO[0]),
                                ("Validación externa", o["validacion_desde"], o["validacion_hasta"], OKABE_ITO[3])):
            bar(y, a, b, col, kind, kind not in shown)
            shown.add(kind)
        labels.append(f"Externo {o['pliegue']}")
        y += 1
        for i in res["pliegues_internos"].get(str(o["pliegue"]), []):
            for kind, a, b, col in (("Entrenamiento interno", i["entrenamiento_desde"], i["objetivo_entrenamiento_hasta"], OKABE_ITO[5]),
                                    ("Validación interna", i["validacion_desde"], i["validacion_hasta"], OKABE_ITO[1])):
                bar(y, a, b, col, kind, kind not in shown)
                shown.add(kind)
            labels.append(f"   interno {o['pliegue']}.{i['pliegue']}")
            y += 1
    fig.update_layout(barmode="overlay")
    fig.update_yaxes(tickvals=list(range(len(labels))), ticktext=labels, autorange="reversed")
    _layout(fig, "Validación cruzada anidada temporal 5 × 3", "Fecha (emisión / objetivo)", "", height=max(460, 22 * len(labels) + 120))
    fig.update_xaxes(type="date")
    cap = caption("las ventanas de entrenamiento (hasta la última FECHA OBJETIVO usada) y de validación de los 5 pliegues externos y de los 3 "
                  "internos dentro de cada entrenamiento externo.", "fecha", "5 externos × 3 internos",
                  "el hueco entre el fin del entrenamiento y el inicio de la validación es la purga por horizonte; ninguna barra azul toca la naranja.",
                  "las ventanas recientes pueden pertenecer a regímenes climáticos distintos.", VIG)
    return Figura(fig, "Diagrama de la validación cruzada anidada", cap, fuente)


def optuna_history(res: dict, model: str, fuente: str, direction: str) -> Figura:
    fig = go.Figure()
    rec = res["modelos"][model]
    for k, f in enumerate(rec["pliegues"]):
        comp = [t for t in f["ensayos"] if t.get("estado", "COMPLETE") == "COMPLETE" and t.get("valor") is not None]
        if not comp:
            continue
        v = [t["valor"] for t in comp]
        best = np.maximum.accumulate(v) if direction == "maximize" else np.minimum.accumulate(v)
        x = [t["ensayo"] for t in comp]                       # sólo trials completos (podados/fallidos no cuentan)
        c = OKABE_ITO[k % 10]
        fig.add_trace(go.Scatter(x=x, y=v, mode="markers", marker=dict(color=c, size=6), name=f"Externo {f['pliegue']} – ensayo", legendgroup=str(k)))
        fig.add_trace(go.Scatter(x=x, y=best, mode="lines", line=dict(color=c, width=2), name=f"Externo {f['pliegue']} – mejor acumulado", legendgroup=str(k)))
    metric = rec["pliegues"][0]["metrica_interna"] if rec["pliegues"] else ""
    _layout(fig, f"Historial de Optuna por pliegue externo – {rec['etiqueta']}", "Ensayo", f"{metric} interno (media de 3 pliegues)")
    cap = caption("el valor de cada ensayo y el mejor acumulado dentro de cada pliegue externo.", f"{metric} interno", f"{len(rec['pliegues'])} estudios independientes",
                  "una curva que se estabiliza indica que la búsqueda convergió con el presupuesto dado.",
                  "se evalúa sólo en los 3 pliegues internos; pocos ensayos exploran poco el espacio.", "transparencia del ajuste de hiperparámetros.")
    return Figura(fig, "Historial de Optuna", cap, fuente)


def param_stability(res: dict, model: str, fuente: str) -> Figura | None:
    rec = res["modelos"][model]
    rows = [(f["pliegue"], k, v) for f in rec["pliegues"] for k, v in f["mejores_parametros"].items() if isinstance(v, (int, float)) and not isinstance(v, bool)]
    if not rows:
        return None
    df = pd.DataFrame(rows, columns=["pliegue", "param", "valor"])
    params = sorted(df["param"].unique())
    fig = make_subplots(rows=1, cols=len(params), subplot_titles=params)
    for j, p in enumerate(params, 1):
        sub = df[df["param"] == p]
        fig.add_trace(go.Scatter(x=[p] * len(sub), y=sub["valor"], mode="markers+text", text=[f"E{k}" for k in sub["pliegue"]], textposition="middle right",
                                 marker=dict(size=10, color=OKABE_ITO[0]), showlegend=False), row=1, col=j)
        if (sub["valor"] > 0).all() and sub["valor"].max() / max(sub["valor"].min(), 1e-12) > 50:
            fig.update_yaxes(type="log", row=1, col=j)
    _layout(fig, f"Estabilidad de los mejores hiperparámetros – {rec['etiqueta']}", "", "Valor", height=420)
    cap = caption("el mejor valor de cada hiperparámetro numérico en cada pliegue externo (E1…E5).", "unidades del hiperparámetro", "5 pliegues externos",
                  "valores dispersos indican que el desempeño es poco sensible a ese parámetro o que la búsqueda fue corta.",
                  "no implica que un valor sea causalmente mejor.", "robustez del procedimiento de entrenamiento.")
    return Figura(fig, "Estabilidad de hiperparámetros", cap, fuente)


def roc_pr(res: dict, model: str, fuente: str) -> Figura:
    rec = res["modelos"][model]
    fig = make_subplots(rows=1, cols=2, subplot_titles=("ROC", "Precisión–exhaustividad"))
    for k, f in enumerate(rec["pliegues"]):
        p = pd.DataFrame(f["predicciones"])
        c = OKABE_ITO[k % 10]
        fpr, tpr, _ = roc_curve(p["y"], p["puntaje"])
        pr, rc, _ = precision_recall_curve(p["y"], p["puntaje"])
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", line=dict(color=c), name=f"Externo {f['pliegue']} (AUC {f['metricas']['roc_auc']:.2f})"), row=1, col=1)
        fig.add_trace(go.Scatter(x=rc, y=pr, mode="lines", line=dict(color=c), showlegend=False), row=1, col=2)
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="gray"), name="Azar"), row=1, col=1)
    fig.update_xaxes(title_text="Tasa de falsos positivos", row=1, col=1)
    fig.update_yaxes(title_text="Sensibilidad (recall)", row=1, col=1)
    fig.update_xaxes(title_text="Recall", row=1, col=2)
    fig.update_yaxes(title_text="Precisión", row=1, col=2)
    _layout(fig, f"Curvas ROC y PR por pliegue externo – {rec['etiqueta']}", "", "", height=440)
    cap = caption("curvas ROC y precisión–exhaustividad de cada pliegue externo. Clase positiva (1) = riesgo (sequía o caudal bajo).",
                  "tasas (0–1)", f"{len(rec['pliegues'])} ventanas externas", "curvas por encima de la diagonal indican capacidad de discriminación en periodos futuros.",
                  "las curvas no dependen del umbral; con pocos eventos por ventana son inestables. " + ADVERTENCIA_INFERENCIA, VIG)
    return Figura(fig, "Curvas ROC y PR", cap, fuente)


def confusion_grid(res: dict, model: str, fuente: str) -> Figura:
    rec = res["modelos"][model]
    n = len(rec["pliegues"])
    fig = make_subplots(rows=1, cols=n + 1, subplot_titles=[f"Externo {f['pliegue']}" for f in rec["pliegues"]] + ["Agregado OOF (descriptivo)"])
    tot = np.zeros((2, 2), int)
    for j, f in enumerate(rec["pliegues"], 1):
        c = f["metricas"]["confusion"]
        z = np.array([[c["tn"], c["fp"]], [c["fn"], c["tp"]]])
        tot += z
        fig.add_trace(go.Heatmap(z=z, x=["Pred. 0", "Pred. 1"], y=["Real 0", "Real 1"], text=z, texttemplate="%{text}", colorscale="Blues", showscale=False), row=1, col=j)
    fig.add_trace(go.Heatmap(z=tot, x=["Pred. 0", "Pred. 1"], y=["Real 0", "Real 1"], text=tot, texttemplate="%{text}", colorscale="Greens", showscale=False),
                  row=1, col=n + 1)
    fig.update_yaxes(autorange="reversed")
    _layout(fig, f"Matrices de confusión – {rec['etiqueta']}", "", "", height=330)
    thr = ", ".join(f"E{f['pliegue']}: {f['umbral']:.3f}" for f in rec["pliegues"])
    cap = caption(f"aciertos y errores con el umbral operativo elegido en OOF interno ({thr}). Positivo (1) = riesgo; negativo (0) = sin riesgo.",
                  "casos (estación-fecha)", f"{n} pliegues + agregado", "FN = eventos de riesgo no anticipados; FP = falsas alarmas.",
                  "el agregado es descriptivo: no cambia la unidad estadística (pliegue externo).", VIG)
    return Figura(fig, "Matrices de confusión", cap, fuente)


def regression_errors(res: dict, model: str, fuente: str, unit: str) -> Figura:
    rec = res["modelos"][model]
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Error (predicho − observado) por pliegue", "Observado vs predicho"))
    for k, f in enumerate(rec["pliegues"]):
        p = pd.DataFrame(f["predicciones"])
        c = OKABE_ITO[k % 10]
        fig.add_trace(go.Box(y=p["prediccion"] - p["y"], name=f"E{f['pliegue']}", marker_color=c, showlegend=False), row=1, col=1)
        fig.add_trace(go.Scattergl(x=p["y"], y=p["prediccion"], mode="markers", marker=dict(size=4, color=c, opacity=0.5), name=f"Externo {f['pliegue']}"), row=1, col=2)
    allp = pd.concat([pd.DataFrame(f["predicciones"]) for f in rec["pliegues"]]) if rec["pliegues"] else pd.DataFrame({"y": [0, 1]})
    lo, hi = float(allp["y"].min()), float(allp["y"].max())
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", line=dict(dash="dash", color="black"), name="Identidad"), row=1, col=2)
    fig.update_yaxes(title_text=f"Error ({unit})", row=1, col=1)
    fig.update_xaxes(title_text=f"Observado ({unit})", row=1, col=2)
    fig.update_yaxes(title_text=f"Predicho ({unit})", row=1, col=2)
    _layout(fig, f"Errores de regresión – {rec['etiqueta']}", "", "", height=440)
    cap = caption("la distribución del error en cada ventana externa y la relación observado-predicho.", unit, f"{len(rec['pliegues'])} pliegues externos",
                  "cajas centradas en 0 indican ausencia de sesgo; la dispersión indica la magnitud típica del error.",
                  "puntos vecinos en el tiempo están correlacionados. " + ADVERTENCIA_INFERENCIA, VIG)
    return Figura(fig, "Errores de regresión", cap, fuente)


def baselines(res: dict, model: str, fuente: str, task: str, unit: str) -> Figura:
    rec = res["modelos"][model]
    key = "roc_auc" if task == "clasificacion" else "rmse"
    x = [f"E{f['pliegue']}" for f in rec["pliegues"]]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=x, y=[f["metricas"][key] for f in rec["pliegues"]], name=rec["etiqueta"], marker_color=OKABE_ITO[0]))
    fig.add_trace(go.Bar(x=x, y=[f["referencias"]["persistencia"][key] for f in rec["pliegues"]], name="Persistencia", marker_color=OKABE_ITO[1]))
    fig.add_trace(go.Bar(x=x, y=[f["referencias"]["climatologia"][key] for f in rec["pliegues"]], name="Climatología", marker_color="#999999"))
    fig.update_layout(barmode="group")
    lab = "ROC-AUC (mayor es mejor)" if key == "roc_auc" else f"RMSE ({unit}; menor es mejor)"
    _layout(fig, f"Comparación con persistencia y climatología – {rec['etiqueta']}", "Pliegue externo", lab)
    cap = caption("el desempeño del modelo frente a dos referencias sin aprendizaje, calculadas en la misma ventana externa (la climatología usa sólo outer_train).",
                  lab, f"{len(rec['pliegues'])} pliegues", "un modelo útil debe superar a la persistencia de forma consistente entre ventanas.",
                  ADVERTENCIA_INFERENCIA, "si el modelo no supera a la persistencia, no aporta información nueva para la vigilancia.")
    return Figura(fig, "Comparación con referencias", cap, fuente)


def importance(res: dict, model: str, fuente: str, kind: str, labels: dict) -> Figura | None:
    rec = res["modelos"][model]
    vals = [f["importancia"].get(kind) for f in rec["pliegues"] if f["importancia"].get(kind)]
    if not vals:
        return None
    df = pd.DataFrame([v["valores"] for v in vals])
    m, s = df.mean(), df.std(ddof=1) if len(df) > 1 else df.mean() * 0
    order = m.abs().sort_values(ascending=True).index[-15:]
    fig = go.Figure(go.Bar(x=m[order], y=[labels.get(c, c) for c in order], orientation="h", error_x=dict(type="data", array=s[order].fillna(0)),
                           marker_color=OKABE_ITO[2 if kind == "permutacion" else 0]))
    tipo = vals[0]["tipo"]
    _layout(fig, f"Importancia – {tipo} – {rec['etiqueta']}", "Media entre pliegues (± desv. estándar)", "", height=max(380, 26 * len(order) + 120))
    cap = caption(f"la contribución predictiva de cada variable ({tipo}), promediada sobre {len(vals)} pliegues externos.", "unidades de la medida indicada",
                  f"{len(vals)} pliegues; 15 variables principales", "variables con mayor valor contribuyen más a las predicciones del modelo entrenado.",
                  "es asociación predictiva, NO causalidad; variables correlacionadas se reparten la importancia; la permutación se calculó en outer_val "
                  "después de las métricas, sin realimentar la búsqueda.", "ayuda a verificar que el modelo usa señales hidrológicamente plausibles.")
    return Figura(fig, f"Importancia de variables ({kind})", cap, fuente)


def models_by_fold(res: dict, metric: str, fuente: str) -> Figura | None:
    recs = [r for r in res["modelos"].values() if r["pliegues"]]
    if len(recs) < 2:
        return None
    fig = go.Figure()
    for k, r in enumerate(recs):
        fig.add_trace(go.Scatter(x=[f"E{f['pliegue']}" for f in r["pliegues"]], y=[f["metricas"].get(metric) for f in r["pliegues"]],
                                 mode="lines+markers", name=r["etiqueta"], line=dict(color=OKABE_ITO[k % 10])))
    _layout(fig, f"Comparación pareada de modelos por pliegue externo ({metric})", "Pliegue externo", metric)
    cap = caption("el desempeño de cada candidato en las MISMAS cinco ventanas externas.", metric, f"{len(recs)} modelos × 5 pliegues",
                  "permite ver si un modelo supera a otro de forma consistente entre periodos.",
                  "comparación exploratoria con 5 observaciones relacionadas; no se declara significancia.", VIG)
    return Figura(fig, "Comparación pareada de modelos", cap, fuente)


def durations(res: dict, fuente: str) -> Figura:
    fig = go.Figure()
    for k, r in enumerate(res["modelos"].values()):
        fig.add_trace(go.Bar(x=[f"E{f['pliegue']}" for f in r["pliegues"]], y=[f["duracion_s"] for f in r["pliegues"]], name=r["etiqueta"],
                             marker_color=OKABE_ITO[k % 10]))
    fig.update_layout(barmode="group")
    _layout(fig, "Duración de cómputo por pliegue externo", "Pliegue externo", "Segundos")
    cap = caption("el tiempo de cálculo de cada pliegue (búsqueda + reentrenamiento + evaluación).", "segundos", "pliegues completados",
                  "sirve para planificar presupuestos de cómputo.", "NO es una métrica científica de desempeño; depende del equipo.", "planificación operativa.")
    return Figura(fig, "Duración por pliegue", cap, fuente)
