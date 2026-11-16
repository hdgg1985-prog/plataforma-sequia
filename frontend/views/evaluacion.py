"""Evaluación científica, validación estadística, selección del ganador y explicabilidad."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from frontend.components import api, ui
from ml.algorithms.individual import LABELS
from ml.preprocessing.features import FEATURE_LABELS
from ml.viz import figures as F
from reporting.builder import Tabla


@st.cache_data(ttl=900, show_spinner="Cargando resultados…")
def _res(exp_id: int, token: str):
    return api.get(f"/experiments/{exp_id}/results"), pd.DataFrame(api.get(f"/experiments/{exp_id}/predictions", params={"which": "prueba"}))


@st.cache_data(ttl=900, show_spinner=False)
def _results(exp_id: int, token: str):
    return api.get(f"/experiments/{exp_id}/results")


def _fmt_ci(ci):
    return "—" if not ci or ci[0] is None else f"[{ci[0]:.3f}, {ci[1]:.3f}]"


TASK_LABEL = {"regresion": "Regresión del SPI-3", "clasificacion": "Clasificación del riesgo de sequía"}
METRIC_LABEL = {"rmse": "RMSE (menor es mejor)", "average_precision": "Precisión promedio (mayor es mejor)",
                "auc_roc": "ROC-AUC (mayor es mejor)", "mae": "MAE (menor es mejor)"}
LOWER_IS_BETTER = {"rmse", "mae", "brier", "ece"}


def _exp_label(e: dict) -> str:
    tag = " · ⚠ SINTÉTICO" if e.get("sintetico") else (" · 🟢 en producción" if e.get("en_produccion") else "")
    ds = f" · {e['dataset_nombre']}" if e.get("dataset_nombre") else ""
    return f"{e['id']} – {TASK_LABEL.get(e['task'], e['task'])}, h={e['horizon']}{ds}{tag}"


def latest_real(exps: list[dict]) -> dict[tuple[str, int], dict]:
    """Por (tarea, horizonte): el experimento cuyo ganador está EN PRODUCCIÓN (el que usa la app); si no hay, el
    finalizado más reciente. Nunca experimentos con datos sintéticos."""
    out: dict[tuple[str, int], dict] = {}
    real = [e for e in exps if e.get("status") == "FINALIZADO" and not e.get("sintetico")]
    for e in sorted(real, key=lambda e: e["id"], reverse=True):
        if e.get("en_produccion"):
            out[(e["task"], e["horizon"])] = e
    for e in sorted(real, key=lambda e: e["id"], reverse=True):
        out.setdefault((e["task"], e["horizon"]), e)
    return dict(sorted(out.items(), key=lambda kv: (kv[0][0] != "regresion", kv[0][1])))


def winners_table(res: dict) -> pd.DataFrame:
    """Una fila por modelo: CV, prueba e IC95 de la métrica principal; marca el ganador y el mejor en prueba."""
    m = res["metrica_principal"]
    win = res["seleccion"]["ganador"]
    rows = [{"Modelo": LABELS.get(k, k), "_k": k, f"{m} CV": r.get("cv_media"), f"{m} prueba": r["prueba_metricas"].get(m),
             "IC95 prueba": _fmt_ci(r["prueba_ic95"].get(m))} for k, r in res["modelos"].items()]
    df = pd.DataFrame(rows)
    best = df[f"{m} prueba"].idxmin() if m in LOWER_IS_BETTER else df[f"{m} prueba"].idxmax()
    df["Resultado"] = ["🏆 Ganador (selección por CV)" if k == win else "" for k in df["_k"]]
    df.loc[best, "Resultado"] = (df.loc[best, "Resultado"] + " · " if df.loc[best, "Resultado"] else "") + "⭐ Mejor en prueba"
    return df.drop(columns=["_k"]).round(4)


def render_summary(exps: list[dict]) -> None:
    """Panel destacado: mejor algoritmo por tarea y horizonte con los datos reales."""
    groups = latest_real(exps)
    st.subheader("🏆 Modelos en uso por tarea")
    st.caption("Algoritmo ganador de cada tarea y horizonte que la aplicación usa hoy para pronosticar (en producción), con datos reales.")
    if not groups:
        st.info("No hay experimentos finalizados con datos reales.")
        return
    cols = st.columns(len(groups))
    loaded = {}
    for col, ((task, h), e) in zip(cols, groups.items()):
        try:
            res = loaded[e["id"]] = _results(e["id"], st.session_state.token)
        except api.ApiError:
            col.warning(f"Experimento {e['id']}: resultados no disponibles")
            continue
        m, win = res["metrica_principal"], res["seleccion"]["ganador"]
        val = res["modelos"][win]["prueba_metricas"].get(m)
        estado = "🟢 en producción" if e.get("en_produccion") else "🟡 candidato (no publicado)"
        col.metric(f"{TASK_LABEL[task]} · h={h} mes(es)", LABELS.get(win, win),
                   help=f"Experimento {e['id']} ({e.get('dataset_nombre') or 'dataset ' + str(e['dataset_version_id'])}). "
                        f"Ganador elegido por validación cruzada multicriterio; la prueba independiente sólo informa.")
        col.caption((f"{m} en prueba: **{val:.3f}** · " if val is not None else "") + f"experimento {e['id']} · {estado}")
    with st.expander("Ver la comparación de los 5 algoritmos en cada tarea", expanded=True):
        for (task, h), e in groups.items():
            res = loaded.get(e["id"])
            if not res:
                continue
            m = res["metrica_principal"]
            src = f"Experimento {e['id']} – {e.get('dataset_nombre') or 'dataset ' + str(e['dataset_version_id'])}"
            ui.tabla(Tabla(winners_table(res), f"{TASK_LABEL[task]}, horizonte {h} mes(es)", METRIC_LABEL.get(m, m), src,
                           f"Ganador: {res['seleccion']['etiqueta_ganador']}. 🏆 = elegido por validación cruzada (criterio de la "
                           f"plataforma); ⭐ = mejor valor en la prueba independiente {res['datos']['periodo_prueba'][0][:4]}–"
                           f"{res['datos']['periodo_prueba'][1][:4]}. Pueden no coincidir: la prueba no se usa para elegir.",
                           limitaciones="Se muestra el experimento cuyo ganador está en producción; los demás (incluidos los "
                                        "candidatos reentrenados) siguen disponibles en el selector inferior."),
                     f"ev_sum_{task}_{h}")
    st.divider()


def render() -> None:
    ui.reset_counters("evaluacion")
    ui.header("🧪 Evaluación y explicabilidad", "Matriz comparativa, pruebas estadísticas, selección, robustez, SHAP/LIME y análisis de errores",
              "**Cómo leer:** la selección se basa sólo en validación cruzada temporal; la prueba independiente se usa para informar "
              "el desempeño final. Diferencie asociación (correlación), contribución predictiva (SHAP) y causalidad (no evaluada).")
    if api.can("anidado:ver"):
        kinds = ["holdout", "anidada"] + ([] if st.session_state.get("invitado") else ["sensibilidad"])
        kind = st.radio("Tipo de evaluación", kinds, horizontal=True, key="ev_kind",
                        format_func={"holdout": "Experimentos (CV temporal + prueba independiente)", "anidada": "Ejecuciones anidadas 5×3 (Fase 3)",
                                     "sensibilidad": "Sensibilidad a la fuente de datos"}.get)
        if kind == "anidada":
            from frontend.views import evaluacion_anidada
            evaluacion_anidada.render()
            return
        if kind == "sensibilidad":
            from frontend.views import sensibilidad_fuentes
            sensibilidad_fuentes.render()
            return
    try:
        exps = [e for e in api.get("/experiments") if e["status"] == "FINALIZADO"]
    except api.ApiError as e:
        api.show_error(e)
        return
    if not exps:
        st.info("No hay experimentos finalizados.")
        return
    render_summary(exps)
    st.subheader("Detalle de un experimento")
    default = next((i for i, e in enumerate(exps) if e.get("en_produccion")), next((i for i, e in enumerate(exps) if not e.get("sintetico")), 0))
    exp = st.selectbox("Experimento", exps, index=default, format_func=_exp_label)
    if exp.get("sintetico"):
        st.warning("⚠ Este experimento usa datos **SINTÉTICOS**: sirve para probar la plataforma, no es un resultado real.")
    res, test = _res(exp["id"], st.session_state.token)
    for c in ("date", "target_date"):
        test[c] = pd.to_datetime(test[c])
    task, metric, win = res["tarea"], res["metrica_principal"], res["seleccion"]["ganador"]
    src = f"Experimento {exp['id']} – dataset versión {exp['dataset_version_id']}"
    st.success(f"**Modelo ganador:** {LABELS[win]} · {metric} prueba = {res['modelos'][win]['prueba_metricas'][metric]:.3f} "
               f"(IC95 {_fmt_ci(res['modelos'][win]['prueba_ic95'][metric])})")
    tabs = st.tabs(["Datos y particiones", "Comparación", "Curvas y diagnóstico", "Validación estadística", "Selección",
                    "Robustez y sensibilidad", "Explicabilidad", "Errores y transferencia"])
    d = res["datos"]
    with tabs[0]:
        st.markdown(f"- Entrenamiento: **{d['periodo_entrenamiento'][0]} – {d['periodo_entrenamiento'][1]}** ({d['filas_entrenamiento']} filas)\n"
                    f"- Prueba independiente: **{d['periodo_prueba'][0]} – {d['periodo_prueba'][1]}** ({d['filas_prueba']} filas)\n"
                    f"- Prevalencia de sequía: entrenamiento {d['prevalencia_sequia_entrenamiento']:.1%}, prueba {d['prevalencia_sequia_prueba']:.1%}")
        ui.tabla(Tabla(pd.DataFrame(d["pliegues_cv"]), "Pliegues de validación de origen móvil", "fechas; n.º de filas", src,
                       f"{len(d['pliegues_cv'])} pliegues con ventana creciente y brecha de {res['horizonte_meses']} mes(es) para evitar fuga temporal."),
                 "ev_folds")
        st.caption("Variables: " + ", ".join(FEATURE_LABELS.get(v, v) for v in d["variables"]))
    with tabs[1]:
        sec = res["metrica_secundaria"]
        keys = ["rmse", "mae", "sesgo", "r2", "skill_vs_persistencia", "pod_sequia"] if task == "regresion" else \
            ["average_precision", "auc_roc", "mcc", "f1", "balanced_accuracy", "recall", "especificidad", "precision", "accuracy", "brier", "ece"]
        rows = []
        for m, r in res["modelos"].items():
            row = {"Modelo": LABELS[m], "Familia": "Híbrido" if m in ("stacking", "voting") else "Individual",
                   f"{metric} CV (media±de)": f"{r['cv_media']:.3f} ± {r['cv_desv']:.3f}"}
            row.update({f"{k} prueba": r["prueba_metricas"].get(k) for k in keys})
            row[f"IC95 {metric}"] = _fmt_ci(r["prueba_ic95"][metric])
            row["Entrenamiento (s)"] = r["train_time_s"]
            row["Inferencia (ms/reg.)"] = r["infer_ms_por_registro"]
            rows.append(row)
        for b in ("persistencia", "climatologia"):
            rb = res["referencias"].get(f"{b}_prueba", {})
            rows.append({"Modelo": LABELS[b], "Familia": "Referencia", **{f"{k} prueba": rb.get(k) for k in keys},
                         f"IC95 {metric}": _fmt_ci((res["referencias"].get(f"{b}_prueba_ic95") or {}).get(metric))})
        comp = pd.DataFrame(rows)
        best = comp.iloc[:5][f"{metric} prueba"]
        ui.tabla(Tabla(comp.round(4), "Matriz comparativa de los cinco modelos y referencias (prueba independiente)",
                       "adimensional (SPI o probabilidad); tiempos en s y ms", src,
                       f"Ganador: {LABELS[win]}. Rango de {metric} en prueba entre modelos: {best.min():.3f}–{best.max():.3f}. "
                       + ("Skill > 0 indica mejora sobre la persistencia." if task == "regresion" else
                          "AP debe compararse con la prevalencia (línea base)."),
                       observaciones="Promedios de clasificación: clase positiva = sequía (binario); no aplica macro/micro.",
                       limitaciones="IC95 por bootstrap de bloques de 12 meses."), "ev_comp")
        ui.figura(F.model_comparison(res, metric, "prueba", src), "ev_bar_test")
        ui.figura(F.model_comparison(res, metric, "cv", src), "ev_bar_cv")
        ui.figura(F.cv_folds(res, src), "ev_cvbox")
    with tabs[2]:
        models = list(res["modelos"])
        if task == "regresion":
            m = st.selectbox("Modelo", models, index=models.index(win), format_func=LABELS.get)
            ui.figura(F.pred_vs_obs(test, m, src), f"ev_pvo_{m}")
            ui.figura(F.residuals(test, m, src), f"ev_res_{m}")
            st.caption("Las matrices de confusión y curvas ROC no aplican a la regresión; ver el experimento de clasificación.")
        else:
            ui.figura(F.roc_curves(test, models, src), "ev_roc")
            ui.figura(F.pr_curves(test, models, src), "ev_pr")
            m = st.selectbox("Modelo", models, index=models.index(win), format_func=LABELS.get)
            ui.figura(F.confusion(res["modelos"][m]["prueba_metricas"], m, src), f"ev_cm_{m}")
            ui.figura(F.calibration(test, m, src), f"ev_cal_{m}")
    with tabs[3]:
        fr = res["pruebas_estadisticas"]["friedman"]
        f0 = fr.get("friedman", {})
        chi, pv = f0.get("estadistico"), f0.get("p_valor")
        st.markdown(f"**Friedman** (rangos de {metric} en {fr['n_pliegues']} pliegues): "
                    + (f"χ² = {chi:.2f}, p = {pv:.4f}. " if chi is not None and pv is not None else "no calculable. ")
                    + "Justificación: compara k ≥ 3 modelos sobre los mismos pliegues sin suponer normalidad (Demšar, 2006).")
        if fr.get("rangos_medios"):
            st.caption("Rangos medios (1 = mejor): " + ", ".join(f"{LABELS[k]} {v:.2f}" for k, v in sorted(fr["rangos_medios"].items(), key=lambda x: x[1])))
        wil = pd.DataFrame([{"Comparación": k, "p": v["p_valor"], "p Holm": v["p_ajustado_holm"]} for k, v in fr.get("wilcoxon_holm", {}).items()])
        if len(wil):
            ui.tabla(Tabla(wil.round(4), "Wilcoxon pareado sobre pliegues con corrección de Holm", "p-valores", src,
                           f"{int((wil['p Holm'] < 0.05).sum())} de {len(wil)} comparaciones significativas.", limitaciones=fr.get("nota", "")), "ev_wil")
        for key, title in (("diebold_mariano_cv", "validación cruzada (guía la selección)"), ("diebold_mariano_prueba", "prueba independiente")):
            dm = pd.DataFrame([{"Comparación": k.replace("random_forest", "RF").replace("xgboost", "XGB"), "DM (HLN)": v["estadistico"],
                                "p": v["p_valor"], "p Holm": v["p_ajustado_holm"], "n meses": v["n"]} for k, v in res["pruebas_estadisticas"][key].items()])
            ui.tabla(Tabla(dm.round(4), f"Diebold–Mariano pareado – {title}", "estadístico t; p", src,
                           f"{int((dm['p Holm'] < 0.05).sum())} de {len(dm)} pares difieren significativamente tras Holm. "
                           "DM < 0: el primer modelo tiene menor pérdida.",
                           observaciones="Justificación: compara pronósticos con errores autocorrelacionados (varianza HAC con h−1 rezagos)."),
                     f"ev_{key}")
        if "mcnemar_cv" in res["pruebas_estadisticas"]:
            mc = pd.DataFrame([{"Comparación": k, "n01": v["n01"], "n10": v["n10"], "p": v["p_valor"], "p Holm": v["p_ajustado_holm"],
                                "Método": v["metodo"]} for k, v in res["pruebas_estadisticas"]["mcnemar_cv"].items()])
            ui.tabla(Tabla(mc.round(4), "McNemar sobre predicciones OOF (umbral operativo)", "conteos; p", src,
                           f"{int((mc['p Holm'] < 0.05).sum())} pares con tasas de error distintas.",
                           limitaciones="Supone independencia de observaciones; con autocorrelación es aproximada."), "ev_mc")
        if res.get("cv_anidada"):
            ca = pd.DataFrame([{"Modelo": LABELS[k], "CV anidada": v["media"], "CV no anidada (mismos pliegues)": v["cv_no_anidada_mismos_pliegues"]}
                               for k, v in res["cv_anidada"].items()])
            ui.tabla(Tabla(ca.round(4), "Validación cruzada anidada", metric, src, "La diferencia estima el optimismo de la sintonización."), "ev_nested")
    with tabs[4]:
        sel = res["seleccion"]
        cr = pd.DataFrame(sel["criterios"]).drop(columns=["modelo"]).round(4).sort_values("puntaje", ascending=False)
        ui.tabla(Tabla(cr, "Criterios de selección multicriterio (sólo validación cruzada)", "normalizados 0–1 en el puntaje", src,
                       f"Ganador: {sel['etiqueta_ganador']}. " + " ".join(sel["notas"]),
                       observaciones=f"Pesos: {sel['pesos']}. {sel['regla']}"), "ev_sel")
        dmw = sel.get("dm_ganador_vs_persistencia") or {}
        if dmw:
            st.markdown(f"**Ganador vs. persistencia (DM, CV):** estadístico = {dmw.get('estadistico', 0):.2f}, p Holm = {dmw.get('p_ajustado_holm', 1):.4f}")
    with tabs[5]:
        rb = pd.DataFrame(res["robustez"]).round(4)
        rb.index = [LABELS.get(i, i) for i in rb.index]
        ui.tabla(Tabla(rb.reset_index().rename(columns={"index": "Modelo"}), "Robustez ante perturbaciones (prueba)", metric, src,
                       "Ruido gaussiano proporcional a la desviación estándar de entrenamiento y supresión del ONI."), "ev_rob")
        of = pd.DataFrame(res["sobreajuste"]).T.round(4)
        of.index = [LABELS[i] for i in of.index]
        ui.tabla(Tabla(of.reset_index().rename(columns={"index": "Modelo"}), "Evaluación del sobreajuste: entrenamiento vs. CV vs. prueba", metric, src,
                       "Una brecha grande entre entrenamiento y CV indica sobreajuste; CV ≈ prueba indica buena generalización."), "ev_of")
        sens = pd.DataFrame([{"Modelo": LABELS[m], "Mejores hiperparámetros": str(r["tuning"]["best_params"]),
                              "Rango objetivo": str([round(x, 4) for x in (r["tuning"]["sensibilidad"].get("rango_objetivo") or [])]),
                              "Desv. objetivo": r["tuning"]["sensibilidad"].get("desviacion_objetivo"),
                              "Importancia de hiperparámetros": str({k: round(v, 3) for k, v in (r["tuning"]["sensibilidad"].get("importancia_hiperparametros") or {}).items()})}
                             for m, r in res["modelos"].items()])
        ui.tabla(Tabla(sens, "Hiperparámetros óptimos y sensibilidad (Optuna)", "—", src,
                       "La importancia (fANOVA) indica qué hiperparámetros explican la variación del objetivo."), "ev_hp")
        mm = st.selectbox("Historial de optimización", list(res["modelos"]), format_func=LABELS.get)
        try:
            tr = pd.DataFrame(api.get(f"/experiments/{exp['id']}/trials/{mm}"))
            if "state" not in tr:
                tr["state"] = "COMPLETE"
            ui.figura(F.optuna_history(tr, mm, src), f"ev_opt_{mm}")
        except api.ApiError as e:
            api.show_error(e)
    with tabs[6]:
        ex = res["explicabilidad"]
        st.warning(ex["advertencia"])
        ui.figura(F.shap_bar(ex["shap_global"]["importancia"], f"Importancia global – {ex['shap_global']['metodo']} ({LABELS[win]})", src), "ev_shap")
        perm = ex["permutacion"]
        ui.figura(F.shap_bar(perm, "Importancia por permutación (prueba)", src, key="importancia_media"), "ev_perm")
        for f in list(ex["shap_global"]["dependencia"])[:3]:
            ui.figura(F.shap_dependence(ex["shap_global"]["dependencia"], f, FEATURE_LABELS.get(f, f), src), f"ev_dep_{f}")
        es = ex["estabilidad_shap"]
        st.markdown(f"**Estabilidad de explicaciones:** τ de Kendall medio = {es['kendall_tau_media']:.2f} (mín. {es['kendall_tau_min']:.2f}); "
                    f"Jaccard top-10 = {es['jaccard_top10_media']:.2f}; Jaccard LIME top-5 entre semillas = {ex['ejemplo_local']['estabilidad_lime_jaccard_top5']:.2f}.")
        loc = ex["ejemplo_local"]
        st.subheader(f"Ejemplo local: {loc['estacion']} – {loc['fecha']} (SPI-3 observado en t+h = {loc['observado_spi3']:.2f})")
        ui.figura(F.local_contrib(loc["shap"]["contribuciones"], src), "ev_local")
        ui.tabla(Tabla(pd.DataFrame(loc["lime"]["reglas"]).round(4), "Reglas locales LIME", "peso en unidades del objetivo", src,
                       f"R² del modelo sustituto local = {loc['lime']['r2_local']:.2f}; valores bajos indican que la aproximación lineal local es limitada."),
                 "ev_lime")
        for n in ("random_forest", "xgboost"):
            if f"shap_global_{n}" in ex:
                ui.figura(F.shap_bar(ex[f"shap_global_{n}"], f"Importancia SHAP – {LABELS[n]}", src), f"ev_shap_{n}")
    with tabs[7]:
        er = res["errores"]
        ui.tabla(Tabla(pd.DataFrame(er["por_estacion"]).round(4), "Desempeño del ganador por estación (prueba)", "SPI o fracción", src,
                       "Permite identificar subcuencas donde el pronóstico es menos confiable."), "ev_err_st")
        key = "mae" if task == "regresion" else "exactitud"
        ui.figura(F.error_by_month(er["por_mes_objetivo"], key, src), "ev_err_m")
        if er.get("por_categoria"):
            ui.tabla(Tabla(pd.DataFrame(er["por_categoria"]).round(4), "Error por categoría de SPI observada", "SPI", src,
                           "Errores mayores en categorías extremas indican atenuación de extremos."), "ev_err_cat")
        ui.tabla(Tabla(pd.DataFrame(er["mayores_errores"]).round(3), "Diez mayores errores: predicción vs. observado", "SPI / probabilidad", src,
                       "Casos para revisión cualitativa (cambios bruscos, eventos El Niño)."), "ev_top")
        if res.get("transferencia_loso"):
            ui.figura(F.loso_bar(res["transferencia_loso"], metric, src), "ev_loso")
        if res.get("intervalos_conformales"):
            ic = res["intervalos_conformales"]
            st.markdown(f"**Intervalos de incertidumbre ({ic['metodo']}):** ±{ic['q80']:.2f} (80 %) y ±{ic['q95']:.2f} (95 %) unidades de SPI; "
                        f"cobertura empírica en prueba: {ic['cobertura_prueba_80']:.1%} y {ic['cobertura_prueba_95']:.1%}.")
        if st.download_button("⬇ Resultados completos (JSON)", __import__("json").dumps(res, ensure_ascii=False, indent=1),
                              f"resultados_exp_{exp['id']}.json", "application/json"):
            pass
