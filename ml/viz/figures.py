"""Figuras científicas (Plotly) con interpretación automática basada en los valores calculados.

Las mismas funciones alimentan la interfaz (interactiva) y los reportes (PNG 300 ppp vía Kaleido).
Paleta accesible: Okabe–Ito (segura para daltonismo)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from ml.algorithms.individual import LABELS

OKABE_ITO = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#000000", "#999999", "#882255"]
SPI_COLORS = [[0, "#8c510a"], [0.35, "#d8b365"], [0.5, "#f5f5f5"], [0.65, "#5ab4ac"], [1, "#01665e"]]
FONT = dict(family="Arial, Helvetica, sans-serif", size=13)


@dataclass
class Figura:
    fig: go.Figure
    titulo: str
    interpretacion: str
    fuente: str


def _layout(fig: go.Figure, title: str, x: str, y: str, height: int = 430) -> go.Figure:
    fig.update_layout(title=dict(text=title, x=0.01, font=dict(size=15)), xaxis_title=x, yaxis_title=y, template="plotly_white",
                      font=FONT, colorway=OKABE_ITO, height=height, margin=dict(l=60, r=20, t=60, b=55),
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1))
    return fig


def _name(m: str) -> str:
    return LABELS.get(m, m)


# ------------------------------------------------------------------ EDA
def precip_series(obs: pd.DataFrame, stations: list[str], fuente: str) -> Figura:
    fig = go.Figure()
    for st in stations:
        g = obs[obs["station_code"] == st]
        fig.add_trace(go.Scatter(x=g["date"], y=g["precip_mm"], mode="lines", name=st, line=dict(width=1.2)))
    _layout(fig, "Precipitación mensual por punto de observación", "Fecha (mes)", "Precipitación (mm/mes)")
    s = obs[obs["station_code"].isin(stations)]
    idx = s["precip_mm"].idxmax() if s["precip_mm"].notna().any() else None
    peak = s.loc[idx] if idx is not None else None
    txt = (f"Serie mensual de {len(stations)} punto(s). El máximo registrado es {peak['precip_mm']:.0f} mm en "
           f"{pd.Timestamp(peak['date']):%m/%Y} ({peak['station_code']}). " if peak is not None else "")
    txt += "Se aprecia la marcada estacionalidad (estación lluviosa dic–abr en la sierra). Picos aislados en la costa suelen asociarse a eventos El Niño."
    return Figura(fig, "Precipitación mensual", txt, fuente)


def climatology(clim: pd.DataFrame, fuente: str) -> Figura:
    fig = go.Figure()
    meses = ["Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago", "Set", "Oct", "Nov", "Dic"]
    for st, g in clim.groupby("station_code"):
        fig.add_trace(go.Scatter(x=[meses[m - 1] for m in g["mes"]], y=g["precip_mm"], mode="lines+markers", name=st))
    _layout(fig, "Climatología mensual de precipitación (media del periodo)", "Mes", "Precipitación media (mm/mes)")
    wet = clim.groupby("mes")["precip_mm"].mean()
    txt = (f"El mes más lluvioso en promedio regional es {meses[int(wet.idxmax()) - 1]} ({wet.max():.0f} mm) y el más seco "
           f"{meses[int(wet.idxmin()) - 1]} ({wet.min():.1f} mm). Los déficits en los meses lluviosos tienen mayor impacto en la oferta hídrica anual.")
    return Figura(fig, "Climatología mensual", txt, fuente)


def boxplot(obs: pd.DataFrame, var: str, unit: str, fuente: str) -> Figura:
    fig = go.Figure()
    for i, (st, g) in enumerate(obs.groupby("station_code")):
        fig.add_trace(go.Box(y=g[var], name=st, marker_color=OKABE_ITO[i % 10], boxmean=True))
    _layout(fig, f"Distribución de {var} por punto de observación", "Punto", f"{var} ({unit})")
    med = obs.groupby("station_code")[var].median().sort_values()
    txt = (f"Las medianas van de {med.iloc[0]:.1f} {unit} ({med.index[0]}) a {med.iloc[-1]:.1f} {unit} ({med.index[-1]}). "
           "Los puntos fuera de los bigotes son valores atípicos según el criterio de 1,5·RIC; en variables hidrometeorológicas suelen ser extremos reales.")
    fig.update_layout(showlegend=False)
    return Figura(fig, f"Diagrama de caja de {var}", txt, fuente)


def histogram(obs: pd.DataFrame, var: str, unit: str, fuente: str) -> Figura:
    s = obs[var].dropna()
    fig = go.Figure(go.Histogram(x=s, nbinsx=40, marker_color=OKABE_ITO[0]))
    _layout(fig, f"Histograma de {var}", f"{var} ({unit})", "Frecuencia (n.º de meses)")
    from scipy import stats
    sk = stats.skew(s) if len(s) > 3 else 0
    txt = (f"n = {len(s)}; media = {s.mean():.2f} {unit}, mediana = {s.median():.2f} {unit}, asimetría = {sk:.2f}. "
           + ("La distribución es asimétrica positiva: justifica la transformación logarítmica y el ajuste gamma del SPI."
              if sk > 1 else "La distribución es aproximadamente simétrica."))
    return Figura(fig, f"Histograma de {var}", txt, fuente)


def scatter(obs: pd.DataFrame, x: str, y: str, ux: str, uy: str, fuente: str) -> Figura:
    d = obs[[x, y, "station_code"]].dropna()
    fig = go.Figure()
    for i, (st, g) in enumerate(d.groupby("station_code")):
        fig.add_trace(go.Scattergl(x=g[x], y=g[y], mode="markers", name=st, marker=dict(size=4, opacity=0.6, color=OKABE_ITO[i % 10])))
    _layout(fig, f"Relación entre {x} y {y}", f"{x} ({ux})", f"{y} ({uy})")
    from scipy import stats
    r = stats.spearmanr(d[x], d[y]) if len(d) > 3 else None
    txt = (f"Correlación de Spearman ρ = {r.statistic:.2f} (p = {r.pvalue:.2g}, n = {len(d)}). " if r is not None else "") + \
        "La asociación observada es estadística y no implica causalidad; parte de ella puede deberse a la estacionalidad compartida."
    return Figura(fig, "Diagrama de dispersión", txt, fuente)


def corr_heatmap(corr: dict, fuente: str) -> Figura:
    m = np.array(corr["matriz"])
    v = corr["variables"]
    fig = go.Figure(go.Heatmap(z=m, x=v, y=v, zmin=-1, zmax=1, colorscale="RdBu", text=np.round(m, 2), texttemplate="%{text}",
                               colorbar=dict(title="ρ")))
    _layout(fig, "Matriz de correlación de Spearman", "", "", height=520)
    iu = np.triu_indices_from(m, 1)
    order = np.argsort(-np.abs(m[iu]))
    pairs = [f"{v[iu[0][k]]}–{v[iu[1][k]]} (ρ = {m[iu][k]:.2f})" for k in order[:3]]
    txt = ("Pares más correlacionados: " + "; ".join(pairs) + ". Correlaciones altas entre predictores (p. ej. temperaturas) indican "
           "redundancia: los modelos de árboles la toleran, pero dificulta la interpretación individual de las variables.")
    return Figura(fig, "Mapa de calor de correlaciones", txt, fuente)


def missing_heatmap(miss_station: list[dict], fuente: str) -> Figura:
    d = pd.DataFrame(miss_station).set_index("station_code")
    fig = go.Figure(go.Heatmap(z=d.to_numpy(), x=list(d.columns), y=list(d.index), colorscale="Oranges", zmin=0,
                               text=d.round(1).to_numpy(), texttemplate="%{text}", colorbar=dict(title="%")))
    _layout(fig, "Porcentaje de valores faltantes por punto y variable", "Variable", "Punto", height=420)
    mx = d.stack()
    txt = (f"El faltante máximo es {mx.max():.1f} % ({mx.idxmax()[1]} en {mx.idxmax()[0]}). " if len(mx) else "") + \
        "Los faltantes se imputan con la mediana del entrenamiento dentro del pipeline; la precipitación faltante no se imputa al calcular el SPI."
    return Figura(fig, "Mapa de faltantes", txt, fuente)


def spi_series(serie: pd.DataFrame, station: str, fuente: str) -> Figura:
    g = serie[serie["station_code"] == station].copy()
    g["date"] = pd.to_datetime(g["date"])
    colors = np.where(g["spi3"] <= -1, "#D55E00", np.where(g["spi3"] >= 1, "#0072B2", "#999999"))
    fig = go.Figure(go.Bar(x=g["date"], y=g["spi3"], marker_color=colors, name="SPI-3"))
    fig.add_hline(y=-1, line_dash="dash", line_color="#D55E00", annotation_text="Umbral de sequía (−1)")
    _layout(fig, f"SPI-3 mensual – {station}", "Fecha (mes)", "SPI-3 (adimensional, desviaciones estándar)")
    s = g["spi3"].dropna()
    pct = (s <= -1).mean() * 100 if len(s) else 0
    worst = g.loc[g["spi3"].idxmin()] if len(s) else None
    txt = (f"El {pct:.1f} % de los meses presenta sequía (SPI-3 ≤ −1). " +
           (f"El valor más bajo es {worst['spi3']:.2f} en {worst['date']:%m/%Y}. " if worst is not None else "") +
           "Barras naranjas = sequía; azules = condiciones húmedas (SPI-3 ≥ 1).")
    return Figura(fig, f"SPI-3 – {station}", txt, fuente)


def spi_histogram(spi: dict, fuente: str) -> Figura:
    b = spi["bordes"]
    fig = go.Figure(go.Bar(x=[(b[i] + b[i + 1]) / 2 for i in range(len(b) - 1)], y=spi["histograma"],
                           marker_color=["#D55E00" if b[i] < -1 else "#0072B2" for i in range(len(b) - 1)]))
    _layout(fig, "Distribución del SPI-3 (variable objetivo)", "SPI-3 (adimensional)", "Frecuencia (n.º de meses)")
    d = spi["desbalance"]
    txt = (f"Media = {spi['media']:.2f}, desviación = {spi['desv']:.2f} (≈ N(0,1) por construcción). La clase «sequía» representa "
           f"{d['sequia_pct']:.1f} % de los meses: existe desbalance de clases, por lo que se usan pesos de clase y métricas "
           "robustas (precisión promedio, MCC, exactitud balanceada).")
    return Figura(fig, "Distribución del SPI-3", txt, fuente)


def station_map(df: pd.DataFrame, value: str, title: str, fuente: str, unit: str = "") -> Figura:
    fig = go.Figure(go.Scattergeo(lon=df["lon"], lat=df["lat"], text=df["station_code"], mode="markers+text",
                                  textposition="top center",
                                  marker=dict(size=16, color=df[value], colorscale=SPI_COLORS if "spi" in value else "Viridis",
                                              cmin=-2.5 if "spi" in value else None, cmax=2.5 if "spi" in value else None,
                                              colorbar=dict(title=unit or value), line=dict(width=1, color="black"))))
    fig.update_geos(fitbounds="locations", resolution=50, showcountries=True, showcoastlines=True, showland=True,
                    landcolor="#f2efe9", showocean=True, oceancolor="#dceaf5", lataxis_showgrid=True, lonaxis_showgrid=True)
    _layout(fig, title, "Longitud (°)", "Latitud (°)", height=480)
    hi = df.loc[df[value].idxmax()]
    lo = df.loc[df[value].idxmin()]
    txt = f"Valor máximo en {hi['station_code']} ({hi[value]:.2f} {unit}) y mínimo en {lo['station_code']} ({lo[value]:.2f} {unit})."
    if "spi" in value:
        n = int((df[value] <= -1).sum())
        txt += f" {n} punto(s) en condición de sequía (SPI ≤ −1)."
    return Figura(fig, title, txt, fuente)


# ------------------------------------------------------------------ modelos
def model_comparison(res: dict, metric: str, split: str, fuente: str) -> Figura:
    models = [m for m in res["modelos"]]
    vals, lo, hi = [], [], []
    for m in models:
        v = res["modelos"][m][f"{split}_metricas"].get(metric)
        vals.append(v)
        ci = (res["modelos"][m].get("prueba_ic95") or {}).get(metric) if split == "prueba" else None
        lo.append(v - ci[0] if ci and ci[0] is not None else 0)
        hi.append(ci[1] - v if ci and ci[1] is not None else 0)
    win = res["seleccion"]["ganador"]
    colors = [OKABE_ITO[3] if m == win else OKABE_ITO[0] for m in models]
    fig = go.Figure(go.Bar(x=[_name(m) for m in models], y=vals, marker_color=colors,
                           error_y=dict(type="data", symmetric=False, array=hi, arrayminus=lo, visible=split == "prueba")))
    ref = res["referencias"].get("persistencia" + ("_prueba" if split == "prueba" else ""), {}).get(metric)
    if ref is not None:
        fig.add_hline(y=ref, line_dash="dot", annotation_text=f"Persistencia = {ref:.3f}")
    _layout(fig, f"Comparación de modelos – {metric} ({'prueba independiente' if split == 'prueba' else 'validación cruzada temporal'})",
            "Modelo", metric)
    bi = int(np.nanargmin(vals) if metric in ("rmse", "mae", "brier", "ece", "log_loss") else np.nanargmax(vals))
    txt = (f"El mejor valor de {metric} en {split} corresponde a {_name(models[bi])} ({vals[bi]:.3f}). "
           f"El ganador seleccionado (rojo) es {_name(win)}. ")
    if split == "prueba":
        txt += "Las barras de error son IC 95 % por bootstrap de bloques mensuales; intervalos solapados sugieren diferencias no concluyentes."
    return Figura(fig, f"Comparación de modelos ({metric})", txt, fuente)


def cv_folds(res: dict, fuente: str) -> Figura:
    metric = res["metrica_principal"]
    fig = go.Figure()
    for i, (m, r) in enumerate(res["modelos"].items()):
        fig.add_trace(go.Box(y=r["cv_scores"], name=_name(m), boxpoints="all", marker_color=OKABE_ITO[i % 10]))
    _layout(fig, f"Variabilidad de {metric} entre pliegues de origen móvil", "Modelo", metric)
    fig.update_layout(showlegend=False)
    stab = sorted(((r["cv_desv"], m) for m, r in res["modelos"].items()))
    fr = res["pruebas_estadisticas"]["friedman"].get("friedman", {})
    txt = (f"El modelo más estable es {_name(stab[0][1])} (desv. = {stab[0][0]:.3f}). Prueba de Friedman: "
           f"χ² = {fr.get('estadistico', float('nan')):.2f}, p = {fr.get('p_valor', float('nan')):.3g}. "
           "La dispersión refleja cambios de régimen climático entre periodos de validación.")
    return Figura(fig, "Estabilidad en validación cruzada", txt, fuente)


def pred_vs_obs(test: pd.DataFrame, model: str, fuente: str) -> Figura:
    fig = go.Figure(go.Scattergl(x=test["y"], y=test[model], mode="markers", marker=dict(size=4, opacity=0.5, color=OKABE_ITO[0]),
                                 name="Meses de prueba"))
    lim = [-3.5, 3.5]
    fig.add_trace(go.Scatter(x=lim, y=lim, mode="lines", line=dict(dash="dash", color="black"), name="Identidad"))
    _layout(fig, f"Pronóstico vs. observado – {_name(model)}", "SPI-3 observado (adimensional)", "SPI-3 pronosticado (adimensional)")
    r = np.corrcoef(test["y"], test[model])[0, 1]
    slope = np.polyfit(test["y"], test[model], 1)[0]
    txt = (f"Correlación r = {r:.2f}; pendiente de regresión = {slope:.2f}. Una pendiente < 1 indica que el modelo atenúa los extremos "
           "(subestima la intensidad de sequías severas), comportamiento típico de modelos que minimizan el error cuadrático.")
    return Figura(fig, "Pronóstico vs. observado", txt, fuente)


def residuals(test: pd.DataFrame, model: str, fuente: str) -> Figura:
    e = test[model] - test["y"]
    fig = go.Figure(go.Histogram(x=e, nbinsx=40, marker_color=OKABE_ITO[2]))
    _layout(fig, f"Distribución de residuos – {_name(model)}", "Residuo = pronóstico − observado (SPI)", "Frecuencia")
    from scipy import stats
    txt = (f"Sesgo medio = {e.mean():.3f}; desviación = {e.std():.3f}; asimetría = {stats.skew(e):.2f}. "
           "Un sesgo cercano a 0 indica ausencia de error sistemático; colas largas señalan meses de difícil pronóstico (cambios bruscos).")
    return Figura(fig, "Residuos", txt, fuente)


def roc_curves(test: pd.DataFrame, models: list[str], fuente: str) -> Figura:
    from sklearn.metrics import roc_auc_score, roc_curve
    fig = go.Figure()
    aucs = {}
    for i, m in enumerate(models):
        fpr, tpr, _ = roc_curve(test["y"], test[m])
        aucs[m] = roc_auc_score(test["y"], test[m])
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{_name(m)} (AUC = {aucs[m]:.3f})", line=dict(color=OKABE_ITO[i % 10])))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="gray"), name="Azar"))
    _layout(fig, "Curvas ROC – detección de sequía (prueba)", "Tasa de falsos positivos (1 − especificidad)", "Tasa de verdaderos positivos (sensibilidad)", 480)
    best = max(aucs, key=aucs.get)
    txt = f"Mayor AUC-ROC: {_name(best)} ({aucs[best]:.3f}). AUC = 0,5 equivale a azar; con desbalance de clases conviene complementar con la curva precisión–exhaustividad."
    return Figura(fig, "Curvas ROC", txt, fuente)


def pr_curves(test: pd.DataFrame, models: list[str], fuente: str) -> Figura:
    from sklearn.metrics import average_precision_score, precision_recall_curve
    fig = go.Figure()
    aps = {}
    for i, m in enumerate(models):
        p, r, _ = precision_recall_curve(test["y"], test[m])
        aps[m] = average_precision_score(test["y"], test[m])
        fig.add_trace(go.Scatter(x=r, y=p, mode="lines", name=f"{_name(m)} (AP = {aps[m]:.3f})", line=dict(color=OKABE_ITO[i % 10])))
    prev = float(test["y"].mean())
    fig.add_hline(y=prev, line_dash="dash", annotation_text=f"Prevalencia = {prev:.2f}")
    _layout(fig, "Curvas precisión–exhaustividad (prueba)", "Exhaustividad (recall)", "Precisión", 480)
    best = max(aps, key=aps.get)
    txt = f"Mayor precisión promedio: {_name(best)} (AP = {aps[best]:.3f}) frente a una línea base de {prev:.2f} (prevalencia de sequía)."
    return Figura(fig, "Curvas precisión–exhaustividad", txt, fuente)


def confusion(m: dict, model: str, fuente: str) -> Figura:
    z = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    pct = z / z.sum() * 100
    fig = go.Figure(go.Heatmap(z=z, x=["Pred.: no sequía", "Pred.: sequía"], y=["Obs.: no sequía", "Obs.: sequía"], colorscale="Blues",
                               text=[[f"{z[i, j]}<br>({pct[i, j]:.1f} %)" for j in range(2)] for i in range(2)], texttemplate="%{text}"))
    _layout(fig, f"Matriz de confusión – {_name(model)} (umbral {m['umbral']:.2f})", "Clase predicha", "Clase observada", 420)
    txt = (f"Sensibilidad = {m['recall']:.2f} ({m['tp']} de {m['tp'] + m['fn']} sequías detectadas); especificidad = {m['especificidad']:.2f}; "
           f"{m['fp']} falsas alarmas. MCC = {m['mcc']:.2f}. El umbral se fijó maximizando F1 en validación cruzada, no en la prueba.")
    return Figura(fig, "Matriz de confusión", txt, fuente)


def calibration(test: pd.DataFrame, model: str, fuente: str) -> Figura:
    from ml.evaluation.metrics import curves
    c = curves(test["y"], test[model])["calibracion"]
    fig = go.Figure(go.Scatter(x=c["pred"], y=c["obs"], mode="lines+markers", name=_name(model)))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="gray"), name="Calibración perfecta"))
    _layout(fig, f"Diagrama de fiabilidad – {_name(model)}", "Probabilidad pronosticada", "Frecuencia observada de sequía")
    from ml.evaluation.metrics import expected_calibration_error
    ece = expected_calibration_error(test["y"], test[model])
    txt = f"Error de calibración esperado (ECE) = {ece:.3f}. Puntos bajo la diagonal indican sobreestimación de la probabilidad de sequía."
    return Figura(fig, "Calibración probabilística", txt, fuente)


def shap_bar(imp: list[dict], title: str, fuente: str, key: str = "media_abs_shap") -> Figura:
    top = imp[:15][::-1]
    fig = go.Figure(go.Bar(x=[r[key] for r in top], y=[r["etiqueta"] for r in top], orientation="h", marker_color=OKABE_ITO[0]))
    _layout(fig, title, "Importancia (media |SHAP|, unidades del objetivo)" if key == "media_abs_shap" else "Pérdida de desempeño al permutar", "", 520)
    fig.update_layout(margin=dict(l=280))
    t3 = ", ".join(r["etiqueta"] for r in imp[:3])
    txt = (f"Las variables con mayor contribución predictiva son: {t3}. La importancia mide cuánto usa el modelo cada variable; "
           "no prueba causalidad física.")
    return Figura(fig, title, txt, fuente)


def shap_dependence(dep: dict, feature: str, label: str, fuente: str) -> Figura:
    d = dep[feature]
    fig = go.Figure(go.Scatter(x=d["x"], y=d["shap"], mode="markers", marker=dict(size=5, color=OKABE_ITO[3], opacity=0.6)))
    _layout(fig, f"Dependencia SHAP – {label}", label, "Contribución SHAP al pronóstico")
    x, s = np.asarray(d["x"], float), np.asarray(d["shap"], float)
    m = np.isfinite(x) & np.isfinite(s)
    from scipy import stats
    rho = stats.spearmanr(x[m], s[m]).statistic if m.sum() > 3 else np.nan
    txt = (f"Relación monótona aprendida ρ = {rho:.2f}: " + ("valores mayores aumentan el pronóstico." if rho > 0.3 else
           "valores mayores reducen el pronóstico." if rho < -0.3 else "relación no monótona o débil.")
           + " La dispersión vertical refleja interacciones con otras variables.")
    return Figura(fig, f"Dependencia de {label}", txt, fuente)


def loso_bar(loso: list[dict], metric: str, fuente: str) -> Figura:
    d = pd.DataFrame(loso)
    fig = go.Figure(go.Bar(x=d["estacion_excluida"], y=d[metric], marker_color=OKABE_ITO[4]))
    _layout(fig, f"Transferencia espacial: {metric} en la estación excluida del entrenamiento", "Estación excluida", metric)
    worst = d.loc[d[metric].idxmax() if metric in ("rmse", "mae") else d[metric].idxmin()]
    txt = (f"Peor transferencia en {worst['estacion_excluida']} ({worst[metric]:.3f}). La variabilidad indica cuán bien generaliza el modelo "
           "a subcuencas sin historia propia en el entrenamiento.")
    return Figura(fig, "Transferencia entre estaciones (LOSO)", txt, fuente)


def optuna_history(trials: pd.DataFrame, model: str, fuente: str) -> Figura:
    t = trials[trials["state"] == "COMPLETE"]
    fig = go.Figure(go.Scatter(x=t["number"], y=t["value"], mode="markers+lines", name="Ensayo"))
    _layout(fig, f"Historial de optimización Optuna – {_name(model)}", "N.º de ensayo", "Objetivo (CV)")
    txt = f"{len(t)} ensayos completos; rango del objetivo [{t['value'].min():.3f}, {t['value'].max():.3f}]. Una dispersión amplia indica alta sensibilidad a los hiperparámetros."
    return Figura(fig, "Optimización de hiperparámetros", txt, fuente)


def error_by_month(rows: list[dict], key: str, fuente: str) -> Figura:
    d = pd.DataFrame(rows)
    meses = ["Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago", "Set", "Oct", "Nov", "Dic"]
    fig = go.Figure(go.Bar(x=[meses[int(m) - 1] for m in d["mes"]], y=d[key], marker_color=OKABE_ITO[1]))
    _layout(fig, f"{key} por mes objetivo (prueba)", "Mes objetivo", key)
    w = d.loc[d[key].idxmax()] if key != "exactitud" else d.loc[d[key].idxmin()]
    txt = f"El desempeño más débil se da en {meses[int(w['mes']) - 1]} ({key} = {w[key]:.3f}), típicamente en la transición entre estaciones."
    return Figura(fig, "Error por mes", txt, fuente)


def local_contrib(contribs: list[dict], fuente: str) -> Figura:
    top = contribs[:10][::-1]
    fig = go.Figure(go.Bar(x=[c["contribucion"] for c in top], y=[c["etiqueta"] for c in top], orientation="h",
                           marker_color=["#0072B2" if c["contribucion"] > 0 else "#D55E00" for c in top]))
    _layout(fig, "Contribuciones locales (SHAP) a esta predicción", "Contribución al valor pronosticado", "", 420)
    fig.update_layout(margin=dict(l=280))
    txt = "Azul: empuja el pronóstico hacia valores mayores; naranja: hacia valores menores. Explica el modelo, no la causalidad."
    return Figura(fig, "Explicación local", txt, fuente)


def flow_vs_normal(serie: pd.DataFrame, rio: str, fuente: str) -> Figura:
    """Caudal mensual observado frente a la mediana y la banda normal (percentiles 20–80) del mismo mes."""
    d = serie.assign(date=pd.to_datetime(serie["date"]))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=d["date"], y=d["p80_m3s"], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=d["date"], y=d["p20_m3s"], mode="lines", line=dict(width=0), fill="tonexty",
                             fillcolor="rgba(86,180,233,0.25)", name="Rango normal (P20–P80)"))
    fig.add_trace(go.Scatter(x=d["date"], y=d["normal_m3s"], mode="lines", line=dict(dash="dash"), name="Normal (mediana)"))
    fig.add_trace(go.Scatter(x=d["date"], y=d["caudal_m3s"], mode="lines+markers", name="Caudal observado"))
    title = f"Caudal mensual – {rio}"
    _layout(fig, title, "Mes", "Caudal (m³/s)")
    bajo = int((d["caudal_m3s"] <= d["p20_m3s"]).sum())
    txt = (f"{len(d)} meses; {bajo} por debajo del percentil 20 (caudal bajo). Último: {d['caudal_m3s'].iloc[-1]:.1f} m³/s frente a "
           f"una normal de {d['normal_m3s'].iloc[-1]:.1f} m³/s.") if len(d) else "Sin datos."
    return Figura(fig, title, txt, fuente)


def trend_line(df: pd.DataFrame, x: str, y: str, title: str, xt: str, yt: str, fuente: str) -> Figura:
    fig = go.Figure(go.Scatter(x=df[x], y=df[y], mode="lines+markers"))
    _layout(fig, title, xt, yt)
    txt = f"{len(df)} puntos; último valor = {df[y].iloc[-1]:.2f}." if len(df) else "Sin datos."
    return Figura(fig, title, txt, fuente)
