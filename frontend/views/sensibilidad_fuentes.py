"""Análisis de sensibilidad a la fuente de datos (sólo lectura; oculto al invitado: usa datos de ANA)."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from frontend.components import api, ui
from reporting.builder import Tabla

ESC_DIST = {"A": "A · CHIRPS + ERA5 + ONI", "B": "B · NASA POWER + ONI", "C": "C · ERA5 + ONI"}
ESC_PUNTO = {"A": "A · CHIRPS", "B": "B · NASA POWER", "C": "C · ERA5"}
MOD = {"ridge": "Ridge", "random_forest": "Random Forest", "svr": "SVR", "xgboost": "XGBoost", "hibrido_persistencia_lgbm": "Híbrido persistencia + LGBM",
       "logreg": "Regresión logística", "svc": "SVC", "stacking_rf_lgbm": "Stacking RF + LGBM"}
TAREA = {"regresion": "Regresión del SPI-3", "clasificacion": "Clasificación del riesgo de sequía"}


@st.cache_data(ttl=300, show_spinner="Cargando análisis de sensibilidad…")
def _load(token: str):
    return api.get("/nested/sensibilidad")


def _metric_table(t: dict, task: str, esc: dict) -> pd.DataFrame:
    cols = (["ana_n", "ana_rmse", "ana_mae", "ana_r", "ana_pod", "ana_far", "ana_skill_vs_persistencia"] if task == "regresion"
            else ["ana_n", "ana_roc_auc", "ana_pod", "ana_far"])
    names = {"ana_n": "n (meses × punto)", "ana_rmse": "RMSE", "ana_mae": "MAE", "ana_r": "r", "ana_pod": "POD sequía", "ana_far": "FAR sequía",
             "ana_skill_vs_persistencia": "Skill vs persistencia", "ana_roc_auc": "ROC-AUC"}
    df = pd.DataFrame(t["metricas"])
    df = df[["escenario", "modelo"] + [c for c in cols if c in df]].rename(columns=names)
    df["escenario"], df["modelo"] = df["escenario"].map(esc), df["modelo"].map(lambda m: MOD.get(m, m))
    return df.rename(columns={"escenario": "Fuente", "modelo": "Modelo"}).round(3)


def _tests_table(t: dict, esc: dict) -> pd.DataFrame:
    df = pd.DataFrame(t["pruebas_entre_escenarios"])
    if df.empty:
        return df
    df["par"] = df["par"].map(lambda s: " vs ".join(esc[x].split(" · ")[1] for x in s.split(" vs ")))
    df["conclusion"] = df["conclusion"].map(lambda s: s if not isinstance(s, str) or " pronostica" not in s
                                            else esc[s.split(" ")[0]].split(" · ")[1] + " pronostica mejor")
    df["modelo"] = df["modelo"].map(lambda m: MOD.get(m, m))
    return df[["modelo", "par", "n_fechas", "dif_media", "p_holm", "conclusion"]].rename(
        columns={"modelo": "Modelo", "par": "Comparación", "n_fechas": "Fechas", "dif_media": "Diferencia media de pérdida",
                 "p_holm": "p (Holm)", "conclusion": "Conclusión"}).round(4)


def _events(t: dict, esc: dict) -> pd.DataFrame:
    df = pd.DataFrame(t.get("deteccion_eventos") or [])
    if df.empty:
        return df
    df["escenario"], df["modelo"] = df["escenario"].map(esc), df["modelo"].map(lambda m: MOD.get(m, m))
    return df.pivot(index="modelo", columns="escenario", values="fraccion_detectada").reset_index().rename(columns={"modelo": "Modelo"}).round(3)


def _task_block(t: dict, task: str, esc: dict, src: str, key: str) -> None:
    st.subheader(TAREA[task])
    if "metricas" not in t:
        st.info(t.get("estado", "Sin resultados"))
        return
    per = t.get("periodo_con_referencia") or ["—", "—"]
    crit = "RMSE (menor es mejor)" if task == "regresion" else "ROC-AUC (mayor es mejor)"
    ui.tabla(Tabla(_metric_table(t, task, esc), f"Pronóstico frente al SPI-3 observado por ANA – {TAREA[task]}", "SPI (adimensional); fracciones", src,
                   f"{t['filas_con_referencia_ana']} pares punto-mes con referencia ANA entre {per[0]} y {per[1]}. Criterio: {crit}.",
                   limitaciones="Cada fuente se califica contra la MISMA referencia (ANA), no contra su propio SPI."), f"{key}_{task}_met")
    tests = _tests_table(t, esc)
    if len(tests):
        n_sig = int((tests["p (Holm)"] < 0.05).sum())
        ui.tabla(Tabla(tests, "Diebold–Mariano entre fuentes (mismas filas), corrección de Holm",
                       "pérdida: error cuadrático (regresión) o Brier (clasificación)", src,
                       f"{n_sig} de {len(tests)} comparaciones son significativas (p Holm < 0,05). Diferencia < 0: la primera fuente pierde menos."),
                 f"{key}_{task}_dm")
    ev = _events(t, esc)
    if len(ev):
        ui.tabla(Tabla(ev, "Detección de los meses de sequía observados por ANA", "fracción de puntos con sequía pronosticada", src,
                       f"{t.get('meses_evento_sequia_ana', 0)} meses con sequía observada en ≥ 50 % de los puntos con referencia."),
                 f"{key}_{task}_ev")


def _labels(r: dict, default: dict) -> dict:
    """Etiquetas «A · nombre» desde el resumen (admite escenarios nuevos agregados con --dataset)."""
    names = r.get("escenarios_nombres") or {}
    out = dict(default)
    out.update({k: f"{k} · {n.split(' – ')[0]}" for k, n in names.items()})
    for t in (r.get("tareas") or {}).values():
        for m in t.get("metricas", []):
            out.setdefault(m["escenario"], f"{m['escenario']} · escenario {m['escenario']}")
    return out


ESTADO = {"iniciando": "⏳ Iniciando", "en_curso": "⏳ En curso", "completado": "✅ Completado", "error": "❌ Error"}


def _run_panel() -> None:
    """Botón: agrega un dataset REAL como escenario nuevo y lo compara contra los actuales (segundo plano)."""
    st.divider()
    st.subheader("➕ Analizar un dataset nuevo")
    st.caption("Compara un dataset recién importado (módulo **Datos**) contra los escenarios actuales con el mismo procedimiento "
               "y la misma referencia ANA. Reutiliza los escenarios ya entrenados: sólo entrena el nuevo (≈ 1 h con 10 ensayos). "
               "No cambia el dataset activo ni los releases.")
    try:
        est = api.get("/nested/sensibilidad/estado")
    except api.ApiError as e:
        api.show_error(e)
        return
    ex, av = est.get("ejecucion") or {}, est.get("avance") or {}
    st.markdown("**Escenarios del análisis:** " + " · ".join(f"{k} = {v}" for k, v in sorted(est.get("escenarios", {}).items())))
    running = ex.get("estado") in ("iniciando", "en_curso")
    if ex:
        st.markdown(f"**Última ejecución:** {ESTADO.get(ex.get('estado'), ex.get('estado'))} · dataset «{ex.get('dataset')}»"
                    + (f" (escenario {ex['escenario']})" if ex.get("escenario") else "") + f" · {ex.get('mensaje') or ''}")
        for task, label in TAREA.items():
            if task in av:
                st.progress(float(av[task]), f"{label}: {av[task]:.0%}")
        if running and st.button("🔄 Actualizar avance", key="sens_refresh"):
            st.rerun()
        if ex.get("estado") == "completado":
            st.success("Resultados disponibles arriba, en «Puntos de la plataforma», junto a los escenarios actuales.")
            if st.button("Ver resultados actualizados", key="sens_reload"):
                _load.clear()
                st.rerun()
    if not (api.can("anidado:ejecutar") and api.can("modelos:ejecutar")):
        st.info("Ejecutar el análisis requiere un rol con permiso para entrenar modelos (administrador o científico de datos).")
        return
    try:
        cands = api.get("/nested/sensibilidad/candidatos")
    except api.ApiError as e:
        api.show_error(e)
        return
    if not cands:
        st.info("No hay datasets reales nuevos para comparar. Importe uno en **Datos → Cargar archivo CSV/Excel** "
                "(sin activarlo) y vuelva aquí.")
        return
    c1, c2 = st.columns([3, 1])
    sel = c1.selectbox("Dataset a comparar", cands, key="sens_cand",
                       format_func=lambda d: f"{d['nombre']} · {d['filas']} filas · {d['desde']} – {d['hasta']}")
    n = c2.number_input("Ensayos Optuna", 5, 20, 10, key="sens_trials",
                        help="10 = igual que los escenarios actuales (recomendado para que la comparación sea justa)")
    if int(n) != 10:
        st.caption("⚠ Con un número de ensayos distinto de 10 se vuelven a entrenar también los escenarios actuales (varias horas).")
    if st.button("▶ Ejecutar análisis de sensibilidad con este dataset", type="primary", disabled=running, key="sens_run"):
        try:
            r = api.post("/nested/sensibilidad/ejecutar", json={"version_id": sel["version_id"], "ensayos": int(n)})
            st.success(f"Análisis iniciado con «{r['dataset']}». Puede seguir usando la aplicación; use «Actualizar avance» para ver el progreso.")
            st.rerun()
        except api.ApiError as e:
            api.show_error(e)


def render() -> None:
    if st.session_state.get("invitado"):
        st.info("El análisis de sensibilidad usa datos de ANA y no está disponible para el acceso de invitado.")
        return
    st.markdown("**¿Cambian los resultados según la fuente de lluvia?** Se entrenan los mismos modelos con cada fuente y todos los "
                "pronósticos se califican contra la lluvia observada por **ANA**. El dataset activo y los releases no se modifican.")
    try:
        data = _load(st.session_state.token)
    except api.ApiError as e:
        api.show_error(e)
        return
    tabs = st.tabs(["Mismos puntos (pluviómetros de ANA)", "Puntos de la plataforma (pluviómetro a 13–47 km)"])
    with tabs[0]:
        r = data.get("mismo_punto")
        if not r:
            st.info("Aún no se ha ejecutado: `python scripts/sensibilidad_pluviometros.py`.")
        else:
            st.markdown("Cada fuente se extrae en las **coordenadas exactas** de cada pluviómetro: fuente y referencia coinciden en el punto. "
                        "Variables: sólo lluvia de la fuente + ONI. Modelos con hiperparámetros **fijos** (sin Optuna), 5 bloques temporales.")
            src = "Análisis en los mismos puntos – artifacts/sensibilidad_pluviometros"
            ui.tabla(Tabla(pd.DataFrame(r["pluviometros"]).round(3), "Pluviómetros de ANA usados", "grados; meses", src,
                           f"{len(r['pluviometros'])} pluviómetros con ≥ 120 meses válidos y las tres fuentes disponibles."), "sens_p_pluv")
            for task in TAREA:
                if task in r["tareas"]:
                    _task_block(r["tareas"][task], task, ESC_PUNTO, src, "sens_p")
    with tabs[1]:
        r = data.get("distancia")
        if not r:
            st.info("Aún no se ha ejecutado: `python scripts/sensibilidad.py todo`.")
        else:
            st.markdown("Modelos de la plataforma (CV anidada 5×3, Optuna 10 ensayos, 5 algoritmos) en sus puntos de pronóstico; la referencia es "
                        "el pluviómetro de ANA más cercano (≤ 50 km). La distancia penaliza más a la fuente de mayor resolución (CHIRPS).")
            src = "Análisis en los puntos de la plataforma – artifacts/sensibilidad"
            pareo = pd.DataFrame(r["referencia"]["pareo"])
            ui.tabla(Tabla(pareo, "Pareo de puntos de pronóstico con pluviómetros de ANA", "km; meses", src,
                           f"{int(pareo['aceptado'].sum())} de {len(pareo)} puntos con pluviómetro a ≤ {r['referencia']['max_km']:.0f} km."), "sens_d_pareo")
            for task in TAREA:
                if task in r["tareas"]:
                    _task_block(r["tareas"][task], task, _labels(r, ESC_DIST), src, "sens_d")
    _run_panel()
    st.caption("Detalle, método y limitaciones: docs/16_analisis_sensibilidad.md.")
