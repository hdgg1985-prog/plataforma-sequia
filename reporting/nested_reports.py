"""Contenido de los reportes operacional, de gestión y técnico a partir de una ejecución anidada GUARDADA.

Los tres se derivan de los mismos resultados (results.json de Fase 2 y su evaluación de Fase 3); sólo cambia la
selección y el orden de secciones. Los filtros de estación/periodo afectan únicamente a tablas y figuras
DESCRIPTIVAS (observado vs. pronosticado); las métricas comparativas se presentan siempre sobre la población completa
que produjo el resultado guardado. No se reentrena ni se recalcula la evaluación.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from ml.evaluation.eval_outputs import figures as eval_figures
from ml.evaluation.eval_outputs import tables as eval_tables
from ml.evaluation.nested_eval import FOLD_DEP, NESTED_NOTE, SCOPE_NOTE, SELECTION_WARNING, tidy
from ml.viz import nested_figures as NF
from ml.viz.figures import OKABE_ITO, Figura, _layout
from reporting.v2 import FiguraR, Reporte, Seccion, TablaR

TIPOS = {"operacional": "Reporte operacional", "gestion": "Reporte de gestión", "tecnico": "Reporte técnico/científico"}
NO_OFICIAL = ("Las salidas de esta plataforma son de apoyo al análisis: no son alertas ni decisiones oficiales y no reemplazan a SENAMHI, "
              "ANA u otra autoridad. Un pronóstico de riesgo, SPI o caudal no es un balance de disponibilidad hídrica.")


def procedencia(res: dict) -> str:
    d = res.get("datos", {})
    if d.get("sintetico"):
        return "Datos semilla SINTÉTICOS – sólo demuestran el funcionamiento; no son observaciones oficiales"
    if d.get("fuente") == "spi":
        return f"Dataset público importado: {d.get('nombre')} (procedencia registrada en la versión del dataset)"
    return f"Dataset importado por el usuario: {d.get('nombre')} (fuente y licencia declaradas al registrarlo)"


def _missing(df: pd.DataFrame) -> pd.DataFrame:
    """Valores faltantes o no calculables se muestran como «no evaluable» (nunca «None»/«nan» ni un número supuesto)."""
    import re
    num = re.compile(r"^-?\d+(\.\d+)?([eE][-+]?\d+)?$")

    def conv(v):
        if v is None or (isinstance(v, float) and np.isnan(v)) or (isinstance(v, str) and v in ("None", "nan", "NaN")):
            return "no evaluable"
        if isinstance(v, str) and num.match(v.strip()):
            return float(v) if any(ch in v for ch in ".eE") else int(v)   # números editables en Excel, no texto
        return v
    out = df.copy()
    for c in out.columns:
        out[c] = out[c].map(conv)
    return out


def _from_tabla(t, unidad: str, alcance: str, resultado: str, interp: str, limite: str, definiciones: str = "ver nota técnica") -> TablaR:
    return TablaR(df=_missing(t.df), titulo=t.titulo, descripcion=t.interpretacion, unidad_analisis=unidad, unidades=t.unidades, alcance=alcance,
                  definiciones=definiciones, resultado=resultado, interpretacion=interp, limite=limite or t.limitaciones or "—", fuente=t.fuente)


def _fig(f: Figura, alcance: str, resultado: str, interp: str, limite: str) -> FiguraR:
    return FiguraR(fig=f, alcance=alcance, resultado=resultado, interpretacion=interp, limite=limite)


def build(res: dict, ev: dict, ev_station: dict | None, tipo: str, filtros: dict, autor: str, version: str) -> Reporte:
    if tipo not in TIPOS:
        raise ValueError(f"Tipo de reporte inválido: {tipo}")
    d, cfg = res.get("datos", {}), res["configuracion"]
    task, unit = cfg["task"], d.get("unidad", "")
    models = list(ev["por_pliegue"])
    src = f"Ejecución {res['run_id'][:8]} · {d.get('nombre')}"
    alcance_full = (f"dataset {d.get('nombre')} (SHA-256 {str(d.get('sha256'))[:12]}…), {d.get('desde')} – {d.get('hasta')}, "
                    f"tarea {task}, objetivo {d.get('objetivo_etiqueta')}, horizonte {cfg.get('horizon')} {d.get('periodo', '')}, "
                    f"5 pliegues externos (población completa, sin filtros)")
    df = tidy(res)
    est = filtros.get("estaciones") or sorted(df["estacion"].unique()) if len(df) else []
    desde, hasta = filtros.get("desde"), filtros.get("hasta")
    flt = df[df["estacion"].isin(est)] if len(df) else df
    if len(flt) and desde:
        flt = flt[flt["fecha"] >= pd.Timestamp(desde)]
    if len(flt) and hasta:
        flt = flt[flt["fecha"] <= pd.Timestamp(hasta)]
    alcance_flt = f"estaciones {', '.join(est)}; periodo {desde or 'inicio'} – {hasta or 'fin'} (filtros de presentación)"
    tb = dict(eval_tables(ev))
    fg = dict(eval_figures(ev))
    key = "roc_auc" if task == "clasificacion" else "rmse"
    resumen_metric = {m: ev["resumen"][m].get(key, {}) for m in models}

    def s_dataset():
        rows = [("Procedencia", procedencia(res)), ("Fuente", d.get("fuente")), ("Nombre", d.get("nombre")), ("SHA-256", d.get("sha256")),
                ("Frecuencia", d.get("frecuencia")), ("Filas de modelado", d.get("filas")), ("Estaciones", ", ".join(d.get("estaciones", []))),
                ("Periodo", f"{d.get('desde')} – {d.get('hasta')}"), ("Referencia sin fuga hasta", d.get("referencia_sin_fuga_hasta")),
                ("Objetivo", f"{d.get('objetivo_etiqueta')} [{unit}]"), ("Prevalencia de la clase de riesgo", d.get("prevalencia"))]
        t = TablaR(pd.DataFrame(rows, columns=["Elemento", "Valor"]).astype(str), "Dataset, procedencia y cobertura", "procedencia y cobertura del dataset analizado",
                   "dataset", "—", alcance_full, "SHA-256 = huella del archivo registrado", f"{d.get('filas')} filas de {len(d.get('estaciones', []))} estaciones.",
                   "Identifica de forma verificable qué datos produjeron los resultados.", "Un dataset sintético no permite conclusiones sobre La Libertad.", src)
        return Seccion("Dataset, procedencia y cobertura", texto=list(d.get("notas", [])), tablas=[t])

    def s_quality():
        ts = [_from_tabla(tb["integridad"], "control de integridad", alcance_full, f"{ev['integridad']['pliegues_evaluables']} pliegue-modelo evaluables.",
                          "Sólo los pliegues evaluables reciben métricas.", "Un control en error invalida la comparación afectada."),
              _from_tabla(tb["completitud"], "modelo", alcance_full, "Pliegues guardados y evaluables por modelo.", "Muestra qué falta, sin rellenar valores.",
                          "Los no evaluables no se sustituyen por valores supuestos.")]
        return Seccion("Calidad y completitud de los resultados", tablas=ts)

    def s_obs_pred():
        if flt.empty:
            return Seccion("Observado y pronosticado por estación", no_disponible="No hay predicciones externas guardadas para los filtros elegidos.")
        last = flt[flt["pliegue"] == flt["pliegue"].max()]
        rows = []
        for (m, st), g in last.sort_values("fecha").groupby(["modelo", "estacion"]):
            r = g.iloc[-1]
            row = {"modelo": m, "estación": st, "fecha de emisión": r["fecha"].date().isoformat(),
                   "fecha objetivo": r["fecha_objetivo"].date().isoformat() if pd.notna(r["fecha_objetivo"]) else "no disponible",
                   "observado": r["y"]}
            if task == "clasificacion":
                row.update({"puntaje": r["puntaje"], "umbral registrado": r["umbral"], "indicador (puntaje ≥ umbral)": int(r["puntaje"] >= r["umbral"])})
            else:
                row.update({"pronosticado": r["prediccion"], "error (pred − obs)": r["prediccion"] - r["y"]})
            rows.append(row)
        t = TablaR(pd.DataFrame(rows).round(4), "Último valor observado y pronosticado por estación (ventana externa más reciente)",
                   "el valor más reciente de cada estación en la última ventana de validación externa", "estación-fecha", unit or "clase", alcance_flt,
                   "pronóstico emitido en la fecha de emisión para t+h; error = pronóstico − observado", f"{len(rows)} combinaciones modelo-estación.",
                   "Permite revisar el comportamiento reciente del pronóstico por estación.",
                   "Es una ventana de evaluación histórica, no un pronóstico operativo actual.", src)
        f = go.Figure()
        for k, (st, g) in enumerate(flt[flt["modelo"] == models[0]].sort_values("fecha").groupby("estacion")):
            c = OKABE_ITO[k % 10]
            yobs = g["y"]
            f.add_trace(go.Scatter(x=g["fecha_objetivo"] if g["fecha_objetivo"].notna().any() else g["fecha"], y=yobs, mode="lines", name=f"{st} observado",
                                   line=dict(color=c)))
            yp = g["puntaje"] if task == "clasificacion" else g["prediccion"]
            f.add_trace(go.Scatter(x=g["fecha_objetivo"] if g["fecha_objetivo"].notna().any() else g["fecha"], y=yp, mode="lines",
                                   name=f"{st} {'puntaje' if task == 'clasificacion' else 'pronosticado'}", line=dict(color=c, dash="dash")))
        _layout(f, f"Observado y {'puntaje de riesgo' if task == 'clasificacion' else 'pronosticado'} – {models[0]}", "Fecha objetivo",
                unit or "valor", height=460)
        fig = Figura(f, "Serie observada y pronosticada", (f"Líneas continuas: observado; discontinuas: {'puntaje' if task == 'clasificacion' else 'pronóstico'} del "
                                                          f"modelo {models[0]} emitido h periodos antes, en las ventanas externas. Método: predicciones guardadas de Fase 2."), src)
        return Seccion("Observado y pronosticado por estación", tablas=[t],
                       figuras=[_fig(fig, alcance_flt, "Seguimiento visual del pronóstico frente al observado.",
                                     "Desfases sistemáticos indican sesgo o retraso del pronóstico.", "Las ventanas son históricas; no es una predicción vigente.")])

    def s_alerts():
        if task != "clasificacion":
            return Seccion("Indicadores de vigilancia", no_disponible="No hay umbrales de alerta configurados para regresión en esta ejecución.")
        if flt.empty:
            return Seccion("Indicadores de vigilancia", no_disponible="Sin predicciones para los filtros elegidos.")
        g = flt.assign(ind=(flt["puntaje"] >= flt["umbral"]).astype(int)).groupby(["modelo", "estacion"]).agg(
            fechas=("fecha", "nunique"), indicadores=("ind", "sum"), eventos_observados=("y", "sum")).reset_index()
        t = TablaR(g, "Indicadores de vigilancia (puntaje ≥ umbral registrado) por estación", "conteo de fechas con indicador activo y eventos observados",
                   "estación", "fechas (conteo)", alcance_flt, "indicador = puntaje del modelo ≥ umbral elegido en OOF interno (Fase 2)",
                   f"{int(g['indicadores'].sum())} indicadores en {int(g['fechas'].sum())} fechas-estación.",
                   "Compara cuántas veces se activó el indicador con los eventos observados.", NO_OFICIAL, src)
        return Seccion("Indicadores de vigilancia", tablas=[t])

    def s_uncert():
        return Seccion("Incertidumbre del pronóstico", no_disponible="La Fase 2 no almacena intervalos ni bandas de predicción; no se reconstruyen.")

    def s_metrics():
        ts = []
        for m in models:
            s = resumen_metric[m]
            ts.append(_from_tabla(tb[f"pliegue_{m}"], "pliegue externo", alcance_full,
                                  f"{key} por pliegue entre {s.get('minimo', float('nan')):.3g} y {s.get('maximo', float('nan')):.3g}." if s.get("n_pliegues") else "No evaluable.",
                                  "Desempeño en periodos futuros no usados para ajustar.", FOLD_DEP))
            if f"resumen_{m}" in tb:
                ts.append(_from_tabla(tb[f"resumen_{m}"], "pliegue externo", alcance_full, "Media, DE, mediana y rango entre pliegues.",
                                      "Tendencia central y estabilidad.", "Las filas no son réplicas independientes."))
        figs = [_fig(fg["metrica_pliegue"], alcance_full, "Métrica primaria por pliegue.", "Ver estabilidad entre periodos.", FOLD_DEP)]
        return Seccion("Métricas por modelo y pliegue externo", tablas=ts, figuras=figs)

    def s_baselines():
        rows = []
        for m in models:
            for r in ev["por_pliegue"][m]:
                row = {"modelo": m, "pliegue": r["pliegue"], key: r.get(key)}
                row["persistencia"] = r.get("roc_auc_persistencia" if task == "clasificacion" else "rmse_persistencia")
                if task == "regresion":
                    row.update(climatologia=r.get("rmse_climatologia"), skill_vs_persistencia=r.get("skill_rmse_persistencia"))
                rows.append(row)
        t = TablaR(pd.DataFrame(rows).round(4), "Comparación con persistencia y climatología (mismos pliegues)", "métrica del modelo frente a referencias sin aprendizaje",
                   "pliegue externo", key if task == "clasificacion" else f"RMSE ({unit})", alcance_full,
                   "skill = 1 − RMSE_modelo/RMSE_persistencia (positivo = mejora)", f"{len(rows)} filas modelo-pliegue.",
                   "Un modelo útil supera a la persistencia de forma consistente.", FOLD_DEP, src)
        return Seccion("Comparación con modelos de referencia", tablas=[t],
                       figuras=[_fig(fg["baselines"], alcance_full, "Modelo vs. referencias por pliegue.", "Consistencia de la mejora.", FOLD_DEP)])

    def s_station():
        if not ev_station or not ev_station.get("por_grupo"):
            return Seccion("Desempeño por estación", no_disponible="No hay desagregación por estación disponible.")
        t = _from_tabla(dict(eval_tables(ev_station))["grupos"], "estación", alcance_full, "Desempeño agregado por estación con su soporte.",
                        "Comparar sólo estaciones con soporte suficiente.", "Agregación descriptiva; no es inferencia.")
        return Seccion("Desempeño por estación", tablas=[t])

    def s_hparams():
        return Seccion("Hiperparámetros utilizados", tablas=[_from_tabla(tb[f"hiper_{m}"], "pliegue externo", alcance_full, "Hiperparámetros por pliegue.",
                                                                       "Elegidos sólo con validación interna.", "No implican causalidad.") for m in models])

    def s_stats():
        ts = []
        for k, txt in (("wilcoxon", "Friedman y Wilcoxon-Holm por pliegue."), ("dm", "Diebold–Mariano y bootstrap por bloques."), ("ranking", "Orden exploratorio.")):
            if k in tb:
                ts.append(_from_tabla(tb[k], "pliegue / fecha", alcance_full, txt, "Contraste exploratorio con potencia limitada.",
                                      SELECTION_WARNING if k == "ranking" else FOLD_DEP))
        if not ts:
            return Seccion("Pruebas estadísticas", no_disponible="No hay comparaciones evaluables (se requiere más de un modelo o errores pareados).")
        return Seccion("Pruebas estadísticas", texto=[FOLD_DEP], tablas=ts)

    def s_interp():
        figs = []
        for m in models:
            for kind in ("intrinseca", "permutacion"):
                f = NF.importance(res, m, src, kind, d.get("etiquetas_variables", {}))
                if f:
                    figs.append(_fig(f, alcance_full, f"Importancia {kind} de {m}.", "Contribución predictiva de cada variable.",
                                     "Asociación predictiva, NO causalidad."))
        if not figs:
            return Seccion("Interpretabilidad", no_disponible="La ejecución no guardó importancias de variables.")
        return Seccion("Interpretabilidad", figuras=figs)

    def s_curves():
        figs = [_fig(f, alcance_full, "Curvas/matrices/errores por pliegue.", "Ver capacidad de discriminación o magnitud del error.",
                     "Pliegues de una sola clase se omiten y se informan.") for k, f in fg.items() if k.startswith(("rocpr_", "cm_", "err_"))]
        return Seccion("Curvas, matrices y errores", figuras=figs) if figs else Seccion("Curvas, matrices y errores", no_disponible="No hay figuras evaluables.")

    def s_validation():
        if not res.get("pliegues_externos"):
            return Seccion("Preparación y validación", no_disponible="La ejecución no guardó las fronteras de los pliegues.")
        t = TablaR(__import__("ml.nested.report", fromlist=["splits_table"]).splits_table(res), "Fronteras temporales de la validación anidada 5 × 3",
                   "ventanas de entrenamiento y validación", "ventana", "fechas", alcance_full, "purga: fecha objetivo de entrenamiento < inicio de validación",
                   "5 externos × 3 internos.", "Validación de periodos futuros sin fuga.", "Ventanas recientes pueden tener otro régimen.", src)
        return Seccion("Preparación y validación", texto=[NESTED_NOTE], tablas=[t],
                       figuras=[_fig(NF.cv_diagram(res, src), alcance_full, "Esquema 5 × 3 con purga.", "Ninguna ventana de entrenamiento toca su validación.", "—")])

    def s_versions():
        v = res.get("versiones", {})
        t = TablaR(pd.DataFrame(list(v.items()), columns=["Paquete", "Versión"]), "Versiones de software", "versiones usadas en la ejecución", "paquete", "—",
                   alcance_full, "—", f"{len(v)} paquetes.", "Reproducibilidad.", "—", src)
        return Seccion("Versiones de software", tablas=[t])

    def s_limits():
        return Seccion("Limitaciones y necesidades de datos", texto=[
            NO_OFICIAL, "Necesidades: caudales observados de ANA/SNIRH o SENAMHI con 15–20 años; una prueba final independiente (periodo no usado) y "
            "validación externa en estaciones no vistas antes de usar los resultados en gestión.", SELECTION_WARNING])

    def s_purpose():
        return Seccion("Propósito analítico", texto=[f"Evaluar de forma reproducible el pronóstico de {d.get('objetivo_etiqueta')} a {cfg.get('horizon')} "
                                                     f"{d.get('periodo', '')} con validación cruzada anidada temporal 5 × 3 y comparar con persistencia y climatología."])

    plan = {"operacional": [s_dataset, s_quality, s_obs_pred, s_alerts, s_uncert, s_limits],
            "gestion": [s_dataset, s_metrics, s_baselines, s_quality, s_limits],
            "tecnico": [s_purpose, s_dataset, s_validation, s_quality, s_metrics, s_station, s_baselines, s_curves, s_stats, s_hparams, s_interp, s_uncert,
                        s_versions, s_limits]}[tipo]
    secciones = [fn() for fn in plan]
    resumen = [f"{TIPOS[tipo]} de la ejecución {res['run_id'][:8]} ({task}, {d.get('objetivo_etiqueta')}, horizonte {cfg.get('horizon')} {d.get('periodo', '')})."]
    for m, s in resumen_metric.items():
        if s.get("n_pliegues"):
            resumen.append(f"{m}: {key} media {s['media']:.3g} (DE {s.get('desv_estandar') or 0:.3g}; rango {s['minimo']:.3g}–{s['maximo']:.3g}) en "
                           f"{s['n_pliegues']} pliegues externos.")
        else:
            resumen.append(f"{m}: no evaluable.")
    resumen.append(procedencia(res) + ".")
    advert = list(dict.fromkeys(ev["advertencias"] + [NO_OFICIAL, SCOPE_NOTE] + (["Prueba rápida (pocos ensayos): resultado no científico."]
                                                                               if int(cfg.get("trials") or 0) < 5 else [])))
    meto = [("Validación", "CV anidada temporal 5 externos × 3 internos, origen móvil, purga ≥ horizonte (Fase 2)"),
            ("Evaluación", "métricas recalculadas desde predicciones externas guardadas, sin reentrenar (Fase 3)"),
            ("Configuración", str({k: cfg.get(k) for k in ("task", "target", "horizon", "model", "trials", "seed", "primary_metric")})),
            ("Dataset", f"{d.get('nombre')} · SHA-256 {d.get('sha256')}"), ("run_id", res["run_id"]), ("Procedencia", procedencia(res)),
            ("Filtros de presentación", str(filtros) + " (no alteran métricas comparativas)"), ("Plantilla", "reportes v2")]
    return Reporte(titulo=f"{TIPOS[tipo]} – {d.get('objetivo_etiqueta')} (h={cfg.get('horizon')})", tipo=TIPOS[tipo], autor=autor, procedencia=procedencia(res),
                   dataset=str(d.get("nombre")), dataset_sha256=str(d.get("sha256")), run_id=res["run_id"], filtros=filtros, version_app=version,
                   resumen=resumen, advertencias=advert, secciones=secciones, metodologia=meto,
                   pagina=filtros.get("pagina", "A4"), orientacion=filtros.get("orientacion", "vertical"))


_ = np
