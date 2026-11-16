"""Predicción individual y por lotes con explicación, incertidumbre y advertencias."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from frontend.components import api, ui
from ml.viz import figures as F
from reporting.builder import Tabla


def _fuente(m: dict) -> str:
    """Datos de entrada y objetivo del modelo (p. ej. CHIRPS → SPI-3 de PISCOp en la opción D)."""
    partes = [f"datos: {m['datos']}" if m.get("datos") else "", f"aprende el {m['objetivo']}" if m.get("objetivo") else "",
              f"último mes con datos: {m['ultimo_mes'][:7]}" if m.get("ultimo_mes") else ""]
    return "".join(f" · {p}" for p in partes if p)


def _show(r: dict, key: str) -> None:
    if not r["ok"]:
        st.error(f"{r['station_code']} {r['ref_date']}: " + "; ".join(r["errores"]))
        return
    c = st.columns(5 if r["task"] == "regresion" else 4)
    if r["task"] == "regresion":
        ui.kpi(c[0], f"SPI-3 pronosticado ({r['target_date'][:7]})", f"{r['value']:.2f}", r.get("categoria"))
        ui.kpi(c[1], "Intervalo 80 %", f"[{r['interval_low']:.2f}, {r['interval_high']:.2f}]" if r.get("interval_low") is not None else "—")
        ui.kpi(c[4], "Probabilidad de sequía (indicativa)", f"{r['probability']:.0%}" if r.get("probability") is not None else "—")
        if r.get("probability_metodo"):
            st.caption(r["probability_metodo"])
    else:
        ui.kpi(c[0], f"Probabilidad de sequía ({r['target_date'][:7]})", f"{r['value']:.0%}")
        ui.kpi(c[1], "Umbral operativo", f"{r['umbral']:.0%}" if r.get("umbral") else "—")
    ui.kpi(c[2], "SPI-3 actual (mes de referencia)", f"{r['spi3_actual']:.2f}")
    ui.kpi(c[3], "Nivel", r["alert_level"])
    if "explicacion" in r:
        st.info(r["explicacion"]["texto"])
        ui.figura(F.local_contrib(r["explicacion"]["contribuciones"], "Modelo en producción"), f"pred_local_{key}")
    for w in r.get("advertencias", []):
        st.caption(f"⚠ {w}")


def render() -> None:
    ui.reset_counters("prediccion")
    ui.header("🔮 Predicción e inferencia", "Pronóstico con el modelo en producción, explicación local y registro de predicciones",
              "Seleccione el punto y el **mes de referencia** (último mes con datos observados). El modelo pronostica el SPI-3 "
              "(o la probabilidad de sequía) h meses después. Las entradas se validan: deben existir datos de lluvia de los 3 meses previos.")
    try:
        sts = api.get("/stations")
        dash = api.get("/dashboard")
    except api.ApiError as e:
        api.show_error(e)
        return
    last = dash.get("dataset", {}).get("ultimo_mes")
    mode = st.radio("Modo", ["fase6", "lotes"], horizontal=True, key="pred_mode",
                    format_func={"fase6": "Inferencia individual trazable (release registrado, severidad por regla, ficha)",
                                 "lotes": "Modelo en producción (individual y por lotes, v1)"}.get)
    if mode == "fase6":
        from frontend.views import inferencia_individual
        inferencia_individual.render()
        return
    try:   # sólo se ofrecen las tareas y horizontes con un modelo en producción
        disp = api.get("/predictions/available")
    except api.ApiError:
        disp = []
    opciones = [(d["tarea"], int(d["horizonte"])) for d in disp]
    etiqueta = lambda o: (f"SPI-3 a {o[1]} mes{'es' if o[1] > 1 else ''} (con probabilidad de sequía indicativa)" if o[0] == "regresion"
                          else f"Probabilidad de sequía a {o[1]} mes{'es' if o[1] > 1 else ''}")
    if api.can("prediccion:ejecutar") and not opciones:
        st.info("No hay modelos en producción para pronosticar.")
    if api.can("prediccion:ejecutar") and opciones:
        t1, t2 = st.tabs(["Individual", "Por lotes"])
        with t1, st.form("pred1"):
            c1, c2, c3 = st.columns(3)
            stn = c1.selectbox("Punto", [s["code"] for s in sts], format_func=lambda c: f"{c} – {next(s['name'] for s in sts if s['code'] == c)}")
            ref = c2.date_input("Mes de referencia", pd.Timestamp(last) if last else pd.Timestamp("2024-12-01"))
            task, h = c3.selectbox("Pronóstico", opciones, format_func=etiqueta)
            go = st.form_submit_button("Predecir", type="primary")
        if go:
            try:
                with st.spinner("Calculando predicción y explicación SHAP…"):
                    r = api.post("/predictions", json={"task": task, "horizon": int(h), "explain": True,
                                                       "items": [{"station_code": stn, "ref_date": str(pd.Timestamp(ref).replace(day=1).date())}]})
                st.caption(f"Modelo: {r['modelo']['nombre']} v{r['modelo']['version']}" + _fuente(r["modelo"]))
                _show(r["resultados"][0], "ind")
            except api.ApiError as e:
                api.show_error(e)
        with t2:
            task_b, h_b = st.selectbox("Pronóstico", opciones, format_func=etiqueta, key="tb")
            st.caption("Sin archivo: pronostica todos los puntos para el último mes disponible. Con archivo CSV/Excel: columnas station_code, ref_date.")
            f = st.file_uploader("Archivo de lote (opcional)", type=["csv", "xlsx"])
            if st.button("Ejecutar lote"):
                try:
                    with st.spinner("Procesando lote…"):
                        if f is not None:
                            r = api.post("/predictions/batch-file", files={"file": (f.name, f.getvalue())}, data={"task": task_b, "horizon": str(h_b)})
                        else:
                            r = api.post("/predictions", json={"task": task_b, "horizon": int(h_b), "items": [], "explain": False})
                    rows = [{"Punto": x["station_code"], "Mes ref.": x["ref_date"], "Mes objetivo": x.get("target_date"), "Valor": x.get("value"),
                             "IC80 inf": x.get("interval_low"), "IC80 sup": x.get("interval_high"),
                             "Prob. sequía": x.get("probability"), "Nivel": x.get("alert_level"),
                             "Error": "; ".join(x.get("errores", []))} for x in r["resultados"]]
                    df = pd.DataFrame(rows)
                    ui.tabla(Tabla(df.round(3), f"Resultados del lote {r['lote']}", "SPI-3 o probabilidad", f"{r['modelo']['nombre']} v{r['modelo']['version']}" + _fuente(r["modelo"]),
                                   f"{df['Nivel'].fillna('').str.startswith('ALERTA').sum()} punto(s) con alerta de {len(df)}.",
                                   limitaciones="Apoyo a decisiones; no reemplaza avisos oficiales."), "pred_batch")
                except api.ApiError as e:
                    api.show_error(e)
    st.subheader("Registro de predicciones")
    c1, c2 = st.columns(2)
    fst = c1.selectbox("Filtrar punto", ["(todos)"] + [s["code"] for s in sts])
    ftk = c2.selectbox("Filtrar tarea", ["(todas)", "regresion", "clasificacion"])
    try:
        rows = api.get("/predictions", params={**({"station": fst} if fst != "(todos)" else {}), **({"task": ftk} if ftk != "(todas)" else {})})
        df = pd.DataFrame(rows)
        st.dataframe(df, hide_index=True, use_container_width=True, height=300)
        if len(df):
            pid = st.selectbox("Consultar predicción (id)", df["id"].tolist())
            if st.button("Ver detalle y explicación"):
                det = api.get(f"/predictions/{pid}")
                st.write(f"**{det['estacion']}** · {det['mes_referencia']} → {det['mes_objetivo']} · {det['modelo']} · valor {det['valor']:.3f} · {det['alerta']}"
                         + (f" · observado {det['observado']:.2f}" if det["observado"] is not None else ""))
                if det["explicacion"]:
                    st.info(det["explicacion"]["texto"])
                    ui.figura(F.local_contrib(det["explicacion"]["contribuciones"]["items"], det["modelo"]), f"pred_det_{pid}")
            if api.can("prediccion:exportar"):
                st.download_button("⬇ Exportar registro (Excel)", api.get("/predictions-export", raw=True), "predicciones.xlsx")
    except api.ApiError as e:
        api.show_error(e)
