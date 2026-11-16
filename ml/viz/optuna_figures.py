"""Figuras de las búsquedas Optuna (valores INTERNOS) a partir del historial guardado de trials.

Cada función devuelve ``(Figura | None, motivo)``: con estudios vacíos, de un solo trial, sin trials completos o sin
variación se devuelve una explicación en lugar de un gráfico engañoso.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from ml.viz.figures import OKABE_ITO, Figura, _layout

STATE_COLOR = {"COMPLETE": OKABE_ITO[2], "PRUNED": OKABE_ITO[1], "FAIL": OKABE_ITO[3], "RUNNING": "#999999", "WAITING": "#cccccc"}


def caption(que: str, ctx: dict, n: str, metodo: str, interp: str, limite: str) -> str:
    return (f"Qué presenta: {que} Valores INTERNOS (Optuna sobre los 3 pliegues internos; outer_val no interviene). Modelo {ctx['modelo']}, tarea {ctx['tarea']}, "
            f"objetivo {ctx['objetivo']}, horizonte {ctx['horizonte']}. Incluye: {n}. Métrica: {ctx['metrica']} ({ctx['direccion']}; {ctx['unidad']}). "
            f"Método: {metodo}. Interpretación permitida: {interp} Limitación: {limite} Datos: {'semilla SINTÉTICA (demostrativo)' if ctx['sintetico'] else 'datos observados/importados'}.")


def trials_frame(fold: dict) -> pd.DataFrame:
    rows = []
    for t in fold.get("ensayos", []):
        rows.append({"trial": t["ensayo"], "estado": t.get("estado", "COMPLETE"), "valor": t.get("valor"), "duracion_s": t.get("duracion_s"),
                     **{f"p_{k}": v for k, v in (t.get("parametros_crudos") or t.get("parametros") or {}).items()}})
    return pd.DataFrame(rows)


def history(fold: dict, ctx: dict, maximize: bool, src: str):
    df = trials_frame(fold)
    if df.empty:
        return None, "Estudio sin trials."
    comp = df[df["estado"] == "COMPLETE"].dropna(subset=["valor"])
    if comp.empty:
        return None, "Ningún trial completo (todos podados o fallidos): no hay historial de valores."
    fig = go.Figure()
    for st, g in df.dropna(subset=["valor"]).groupby("estado"):
        fig.add_trace(go.Scatter(x=g["trial"], y=g["valor"], mode="markers", name=st, marker=dict(color=STATE_COLOR.get(st, "#666"), size=8)))
    best = comp["valor"].cummax() if maximize else comp["valor"].cummin()
    fig.add_trace(go.Scatter(x=comp["trial"], y=best, mode="lines", name="Mejor acumulado (completos)", line=dict(color="black")))
    _layout(fig, f"Historial de optimización – {ctx['modelo']} – pliegue externo {fold['pliegue']}", "Trial", f"{ctx['metrica']} interno")
    cap = caption("el valor de cada trial y el mejor valor acumulado entre los trials completos.", ctx, f"{len(df)} trials ({len(comp)} completos)",
                  "valores de la función objetivo (media de 3 pliegues internos)", "una curva estable sugiere que la búsqueda convergió con este presupuesto.",
                  "un solo trial no permite juzgar convergencia; los trials podados no cuentan como mejores." if len(comp) < 2 else
                  "el óptimo interno puede sobreajustar la selección; la generalización se evalúa en outer_val.")
    return Figura(fig, "Historial de optimización", cap, src), ""


def states(fold: dict, ctx: dict, src: str):
    df = trials_frame(fold)
    if df.empty:
        return None, "Estudio sin trials."
    fig = go.Figure(go.Bar(x=df["trial"], y=df["duracion_s"].fillna(0), marker_color=[STATE_COLOR.get(s, "#666") for s in df["estado"]],
                           text=df["estado"], hovertemplate="trial %{x}: %{text}, %{y:.2f} s<extra></extra>"))
    _layout(fig, f"Duración y estado de los trials – pliegue externo {fold['pliegue']}", "Trial", "Segundos")
    cnt = df["estado"].value_counts().to_dict()
    cap = caption("la duración y el estado (COMPLETE, PRUNED, FAIL) de cada trial.", ctx, ", ".join(f"{k}: {v}" for k, v in cnt.items()),
                  "tiempo de pared por trial", "trials podados terminan antes y ahorran cómputo.", "la duración depende del equipo; no es una métrica científica.")
    return Figura(fig, "Duración y estado de trials", cap, src), ""


def slices(fold: dict, ctx: dict, src: str):
    df = trials_frame(fold)
    comp = df[df["estado"] == "COMPLETE"].dropna(subset=["valor"]) if len(df) else df
    if len(comp) < 2:
        return None, "Se necesitan al menos 2 trials completos para un slice plot."
    params = [c for c in comp.columns if c.startswith("p_") and comp[c].nunique() > 1]
    if not params:
        return None, "Los trials completos no variaron sus parámetros."
    from plotly.subplots import make_subplots
    fig = make_subplots(rows=1, cols=len(params), subplot_titles=[p[2:] for p in params], shared_yaxes=True)
    for j, p in enumerate(params, 1):
        x = comp[p]
        fig.add_trace(go.Scatter(x=x.astype(str) if x.dtype == object else x, y=comp["valor"], mode="markers", marker=dict(color=comp["trial"], colorscale="Viridis"),
                                 showlegend=False), row=1, col=j)
    _layout(fig, f"Slice plot – pliegue externo {fold['pliegue']}", "", f"{ctx['metrica']} interno", height=400)
    cap = caption("el valor objetivo frente a cada hiperparámetro (color = número de trial).", ctx, f"{len(comp)} trials completos", "dispersión marginal",
                  "patrones claros indican zonas prometedoras del espacio.", "efectos marginales: ignoran interacciones entre parámetros.")
    return Figura(fig, "Slice plot", cap, src), ""


def parallel(fold: dict, ctx: dict, src: str):
    df = trials_frame(fold)
    comp = df[df["estado"] == "COMPLETE"].dropna(subset=["valor"]) if len(df) else df
    num = [c for c in comp.columns if c.startswith("p_") and pd.api.types.is_numeric_dtype(comp[c]) and comp[c].nunique() > 1]
    if len(comp) < 2 or not num:
        return None, "Se necesitan ≥ 2 trials completos y al menos un parámetro numérico que varíe."
    fig = px.parallel_coordinates(comp, dimensions=num + ["valor"], color="valor", color_continuous_scale="Viridis")
    _layout(fig, f"Coordenadas paralelas – pliegue externo {fold['pliegue']}", "", "", height=420)
    cap = caption("cada trial completo como una línea a través de sus parámetros numéricos y su valor.", ctx, f"{len(comp)} trials", "coordenadas paralelas",
                  "líneas del mismo color agrupadas muestran combinaciones asociadas a buenos valores.", "con pocos trials el patrón es poco fiable.")
    return Figura(fig, "Coordenadas paralelas", cap, src), ""


def contour(fold: dict, ctx: dict, src: str, pair: tuple[str, str] | None = None):
    df = trials_frame(fold)
    comp = df[df["estado"] == "COMPLETE"].dropna(subset=["valor"]) if len(df) else df
    num = [c for c in comp.columns if c.startswith("p_") and pd.api.types.is_numeric_dtype(comp[c]) and comp[c].nunique() > 1]
    if len(comp) < 3 or len(num) < 2:
        return None, "Se necesitan ≥ 3 trials completos y dos parámetros numéricos que varíen."
    a, b = (f"p_{pair[0]}", f"p_{pair[1]}") if pair else (num[0], num[1])
    fig = go.Figure(go.Contour(x=comp[a], y=comp[b], z=comp["valor"], colorscale="Viridis", contours_coloring="heatmap", line_smoothing=0.85,
                               colorbar=dict(title=ctx["metrica"])))
    fig.add_trace(go.Scatter(x=comp[a], y=comp[b], mode="markers", marker=dict(color="white", line=dict(color="black", width=1)), name="trials"))
    _layout(fig, f"Contorno {a[2:]} × {b[2:]} – pliegue externo {fold['pliegue']}", a[2:], b[2:], height=440)
    cap = caption(f"el valor interno interpolado sobre el par ({a[2:]}, {b[2:]}).", ctx, f"{len(comp)} trials", "interpolación sobre los trials observados",
                  "zonas de color favorable sugieren combinaciones prometedoras.", "la superficie es una interpolación: entre puntos lejanos no hay evidencia.")
    return Figura(fig, "Contorno", cap, src), ""


def intermediate(fold: dict, ctx: dict, src: str):
    df = [t for t in fold.get("ensayos", []) if t.get("intermedios")]
    if not df:
        return None, "Sin valores intermedios: no se configuró un pruner (o ningún trial reportó pasos)."
    fig = go.Figure()
    for t in df:
        steps = sorted(t["intermedios"], key=int)
        fig.add_trace(go.Scatter(x=[int(s) + 1 for s in steps], y=[t["intermedios"][s] for s in steps], mode="lines+markers", name=f"trial {t['ensayo']} ({t.get('estado')})",
                                 line=dict(color=STATE_COLOR.get(t.get("estado"), "#666"))))
    _layout(fig, f"Valores intermedios por pliegue interno – pliegue externo {fold['pliegue']}", "Pliegue interno (paso)", f"{ctx['metrica']} acumulado")
    cap = caption("la media acumulada de la métrica tras cada pliegue interno, usada por el pruner.", ctx, f"{len(df)} trials", "reportes intermedios a Optuna",
                  "trials cortados antes del pliegue 3 fueron podados por la regla de la mediana.", "sólo 3 pasos: la poda es una aproximación conservadora.")
    return Figura(fig, "Valores intermedios", cap, src), ""


def importance(fold: dict, ctx: dict, src: str):
    imp = fold.get("importancia_hiperparametros")
    if not imp or not imp.get("valores"):
        return None, (imp or {}).get("motivo", "Importancia no calculada.")
    s = pd.Series(imp["valores"]).sort_values()
    fig = go.Figure(go.Bar(x=s.values, y=s.index, orientation="h", marker_color=OKABE_ITO[0]))
    _layout(fig, f"Importancia de hiperparámetros (fANOVA) – pliegue externo {fold['pliegue']}", "Importancia relativa", "", height=380)
    cap = caption("la importancia relativa de cada hiperparámetro estimada con fANOVA sobre los trials completos.", ctx, f"{imp.get('n_trials')} trials completos",
                  "optuna.importance (fANOVA)", "parámetros con mayor valor se asociaron más con la variación del objetivo DENTRO de este espacio y estos trials.",
                  "es asociación en el espacio explorado, no causalidad ni relevancia científica general; con pocos trials es inestable.")
    return Figura(fig, "Importancia de hiperparámetros", cap, src), ""


_ = np
