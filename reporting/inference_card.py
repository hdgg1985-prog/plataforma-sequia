"""Ficha de una inferencia individual (PDF/DOCX/XLSX con la plantilla v2)."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from ml.viz.figures import OKABE_ITO, Figura, _layout
from reporting.v2 import FiguraR, Reporte, Seccion, TablaR

LIM_EXPL = "Contribuciones asociadas al score del modelo frente a una referencia de fondo; no son causas ni recomendaciones de intervención."


def build_card(rec: dict, autor: str, version: str) -> Reporte:
    rel = rec["release"]
    demo = rec["estado"] == "demostracion"
    src = f"Inferencia {rec['inferencia_id'][:8]} · release {rel['codigo']}"
    alc = (f"estación {rec['estacion']}, emisión {rec['fecha_emision']}, objetivo {rec['fecha_objetivo']} (h = {rec['horizonte_meses']} meses), "
           f"modelo {rel['algoritmo']} v{rel['version']} ({rel['estado']})")
    ent = pd.DataFrame([{"variable": e["etiqueta"], "código": e["variable"], "valor": e["valor"] if e["valor"] is not None else "faltante (imputado con mediana de entrenamiento)"}
                        for e in rec["entrada"]])
    t_in = TablaR(ent, "Valores de entrada usados", "predictores construidos con el FeatureBuilder guardado hasta la fecha de emisión", "caso individual",
                  "según variable (log1p mm, °C, %, m/s, SPI adimensional)", alc, "solo información ≤ fecha de emisión; el pipeline guardado imputa y escala",
                  f"{len(ent)} predictores.", "Describe exactamente qué datos recibió el modelo.", "Un único caso; no representa otras fechas o estaciones.", src)
    r = rec["resultado"]
    if rec["tarea"] == "regresion":
        res = pd.DataFrame([{"elemento": "SPI-3 pronosticado", "valor": r["valor"], "unidad": r["unidad"]},
                            {"elemento": "Categoría SPI descriptiva", "valor": r["categoria_spi_descriptiva"], "unidad": "—"}]
                           + ([{"elemento": "Probabilidad de sequía (indicativa)", "valor": r["probabilidad_sequia_indicativa"],
                                "unidad": "P(SPI-3 ≤ −1) derivada del pronóstico y su error fuera de muestra"}]
                              if r.get("probabilidad_sequia_indicativa") is not None else [])
                           + [{"elemento": k, "valor": v, "unidad": "SPI"} for k, v in rec.get("referencias", {}).items()])
    else:
        res = pd.DataFrame([{"elemento": "Clase positiva", "valor": r["clase_positiva"], "unidad": "—"},
                            {"elemento": "Score de la clase positiva", "valor": r["score_clase_positiva"], "unidad": r["tipo_score"]},
                            {"elemento": "Umbral", "valor": r["umbral"], "unidad": r["origen_umbral"]},
                            {"elemento": "Clase predicha", "valor": r["clase_predicha"], "unidad": "1 = sequía"}])
    t_res = TablaR(res.astype(str), "Resultado individual", "salida del modelo (predicción y score) separada de la severidad", "caso individual", "ver columna unidad",
                   alc, "score/probabilidad ≠ clase; la clase usa el umbral registrado", "Ver tabla.", "Salida del modelo para este caso.",
                   "No garantiza que el evento ocurra; no es aviso oficial.", src)
    sv = rec["severidad"]
    t_sev = TablaR(pd.DataFrame([{"categoria": sv["categoria"], "motivo": sv["motivo"], **({k: v for k, v in (sv.get("regla") or {}).items()})}]).astype(str),
                   "Severidad y regla aplicada", "categoría de visualización derivada de una regla versionada", "caso individual", "según regla", alc,
                   "regla vigente de mayor rango cuyo umbral se cumple", sv["categoria"], "Traduce el valor a una categoría documentada.",
                   "Categoría de visualización con fuente publicada; no es severidad hidrológica ni aviso oficial.", src)
    u = rec["incertidumbre"]
    t_unc = TablaR(pd.DataFrame([{"elemento": k, "valor": str(v)} for k, v in u.items()]), "Incertidumbre", "tipo y método de la incertidumbre presentada",
                   "caso individual", "SPI o probabilidad", alc, "intervalo de PREDICCIÓN conformal (residuos OOF) o probabilidad por clase", u.get("tipo", "—"),
                   "Rango plausible o probabilidad según el método indicado.", u.get("advertencia", "Sin intervalo validado no se muestra intervalo."), src)
    ex = rec.get("explicacion") or {}
    secs = [Seccion("Entrada", tablas=[t_in]), Seccion("Resultado individual", tablas=[t_res]), Seccion("Severidad y regla aplicada", tablas=[t_sev]),
            Seccion("Incertidumbre", tablas=[t_unc])]
    if ex.get("contribuciones"):
        cdf = pd.DataFrame(ex["contribuciones"])[["etiqueta", "valor", "contribucion"]]
        f = go.Figure(go.Bar(x=cdf["contribucion"][::-1], y=cdf["etiqueta"][::-1], orientation="h",
                             marker_color=[OKABE_ITO[5] if v > 0 else OKABE_ITO[3] for v in cdf["contribucion"][::-1]]))
        _layout(f, "Contribuciones locales al score (SHAP)", "Contribución (unidades del score)", "", height=480)
        fig = Figura(f, "Contribuciones locales", f"{ex['metodo']}. Valor base {ex['valor_base']:.3f}. {ex['propiedad']}. {LIM_EXPL}", src)
        secs.append(Seccion("Explicación del modelo", tablas=[TablaR(cdf.round(4), "Contribuciones locales de las variables", "aporte de cada variable al score",
                                                                      "caso individual", "unidades del score", alc, ex["propiedad"], "12 variables principales.",
                                                                      "Variables que más aumentaron o redujeron el score.", LIM_EXPL, src)],
                            figuras=[FiguraR(fig, alc, "Barras positivas aumentan el score; negativas lo reducen.", "Factores asociados al score de este caso.", LIM_EXPL)]))
    ap = rec["aplicabilidad"]
    secs.append(Seccion("Calidad y aplicabilidad", texto=[ap["estado"], ap["alcance"]],
                        tablas=[TablaR(pd.DataFrame(ap["comprobaciones"]), "Comprobaciones de aplicabilidad", "verificaciones de la entrada frente al entrenamiento",
                                       "caso individual", "—", alc, "rangos por deciles guardados en el artefacto", ap["estado"], "Indica si la entrada es inusual.",
                                       ap["alcance"], src)]))
    cert = rel.get("certificacion") or {}
    secs.append(Seccion("Certificación del modelo (evidencia global)", texto=[cert.get("esquema", "—"), cert.get("nota", "")],
                        tablas=[TablaR(pd.DataFrame([{"métrica": k, "valor": v} for k, v in (cert.get("prueba") or {}).items()]), "Métricas en la prueba independiente",
                                       "desempeño del modelo en una colección de casos (no en este caso)", "colección de evaluación", "según métrica", alc,
                                       "calculadas en la prueba independiente", "Ver tabla.", "Respaldo global del modelo.",
                                       "No es una prueba estadística sobre esta predicción individual.", src)]))
    secs.append(Seccion("Advertencias y límites", texto=rec["advertencias"]))
    du = rec.get("datos_usados") or {"dataset_version_id": rel["dataset_version_id"], "sha256": rel["sha256_dataset"], "dataset": "", "hasta": "—"}
    return Reporte(titulo=("DEMOSTRACIÓN — " if demo else "") + f"Ficha de inferencia individual {rec['inferencia_id'][:8]}", tipo="Ficha de inferencia",
                   autor=autor, procedencia=("DEMOSTRACIÓN — DATOS SINTÉTICOS" if rel.get("sintetico") else
                                             f"Datos de entrada: {du['dataset']} versión id {du['dataset_version_id']} (hasta {du['hasta']}; "
                                             f"entrenamiento con la versión id {rel['dataset_version_id']}); release {rel['estado']}"),
                   dataset=f"versión id {du['dataset_version_id']}", dataset_sha256=du["sha256"], run_id=rec["inferencia_id"],
                   filtros={"estacion": rec["estacion"], "emision": rec["fecha_emision"]}, version_app=version,
                   resumen=[f"Release {rel['codigo']} ({rel['algoritmo']} v{rel['version']}, {rel['estado']}); hash de entrada {rec['hash_entrada'][:16]}…",
                            f"Severidad: {sv['categoria']}. Aplicabilidad: {ap['estado']}."],
                   advertencias=rec["advertencias"], secciones=secs,
                   metodologia=[("Inferencia", "pipeline guardado (sin reajuste); FeatureBuilder con parámetros SPI del entrenamiento"),
                                ("Artefacto", f"SHA-256 {rel['sha256_artefacto']} verificado + firma HMAC"), ("Explicación", ex.get("metodo", "—")),
                                ("Incertidumbre", str(u.get("metodo", u.get("tipo")))), ("Regla de severidad", str((sv.get('regla') or {}).get('rule_set', 'no configurada')))])
