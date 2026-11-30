"""Protocolo de entrenamiento 70/15/15: configuración, ejecución, monitoreo, resultados y registro del modelo."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from frontend.components import api, ui

ESTADO = {"queued": "⏳ en cola", "running": "▶️ en ejecución", "completed": "✅ completada", "failed": "❌ fallida",
          "cancelled": "⏹️ cancelada"}
COLORES = {"entrenamiento": "#2a6fdb", "validación": "#e0a100", "prueba": "#c0392b"}
CRITERIOS = {"validacion_parsimonia": "Validación + parsimonia (recomendado)",
             "multicriterio": "Puntaje multicriterio del manuscrito", "cv": "Menor RMSE de validación cruzada"}


def _registros_json(df: pd.DataFrame) -> list[dict]:
    """Filas de la tabla editable aptas para JSON: las celdas vacías (NaN) se envían como null."""
    filas = []
    for r in df.to_dict(orient="records"):
        filas.append({k: (None if isinstance(v, float) and v != v else (v.item() if hasattr(v, "item") else v))
                      for k, v in r.items()})
    return filas


def _guest() -> bool:
    return bool(st.session_state.get("invitado"))


def _etq(opts: dict) -> dict:
    return {m["id"]: m["etiqueta"] for m in opts["modelos"]}


def render() -> None:
    ui.reset_counters("protocolo")
    ui.header("🧭 Protocolo 70/15/15", "Partición cronológica con purga · validación cruzada de ventana expansiva · "
              "búsqueda TPE · prueba independiente evaluada una sola vez",
              "**Qué hace:** entrena RF, XGBoost, SVR-RBF, apilamiento temporal y votación ponderada para pronosticar el "
              "SPI-3 (sistema D: entradas CHIRPS + NASA POWER, objetivo PISCOp).\n\n"
              "* **Partición anclada:** la prueba conserva 2015–2024 del manuscrito y lo anterior se reparte 70:15 entre "
              "entrenamiento y validación. Brecha de h + embargo meses en cada corte.\n"
              "* **SPI sin fuga:** gamma y climatologías se ajustan solo con el entrenamiento; ONI de la estación que termina en t.\n"
              "* **Búsqueda:** Optuna TPE en 5 pliegues expansivos del entrenamiento; la validación elige el modelo.\n"
              "* **Prueba:** se evalúa una vez por ejecución; repetir una configuración queda registrado en la bitácora.\n\n"
              "Las ejecuciones con menos de 10 ensayos o 500 réplicas bootstrap se marcan como **humo** y no tienen valor experimental.")
    try:
        opts = api.get("/protocolo/opciones")
    except api.ApiError as e:
        api.show_error(e)
        return
    tabs = st.tabs(["⚙️ Configurar y ejecutar", "📡 Monitoreo", "📊 Resultados", "🗂️ Historial"])
    with tabs[0]:
        _configurar(opts)
    with tabs[1]:
        _monitoreo()
    with tabs[2]:
        _resultados(opts)
    with tabs[3]:
        _historial()


# --------------------------------------------------------------------------- configuración
def _cuerpo_vista(opts: dict) -> dict:
    vs = {v["id"]: f"#{v['id']} · {v['nombre']} v{v['version']} ({v['desde']} → {v['hasta']})" for v in opts["versiones"]}
    sug = opts["sugerencia"]
    ids = list(vs)
    sistemas = opts.get("sistemas") or {}
    st.subheader("Datos")
    claves = list(sistemas) + ["otro"]
    sis = st.radio("Sistema", claves, horizontal=True, key="pr_sis",
                   format_func=lambda k: sistemas[k]["nombre"] if k in sistemas else "Personalizado",
                   help="Cada sistema cambia la lluvia de entrada y la del objetivo; todos se califican contra el mismo juez.")
    pre = sistemas.get(sis, {})
    ve_def = pre.get("version_entrada", sug["version_entrada"])
    vo_def = pre.get("version_objetivo", sug["version_objetivo"]) if sis in sistemas else sug["version_objetivo"]
    c1, c2, c3, c4 = st.columns([2, 2, 2, 1])
    ve = c1.selectbox("Entrada (predictores)", ids, format_func=vs.get, key=f"pr_ve_{sis}",
                      index=ids.index(ve_def) if ve_def in ids else 0)
    opc_o = [None] + ids
    vo = c2.selectbox("Objetivo (SPI-3 que aprende)", opc_o, key=f"pr_vo_{sis}",
                      format_func=lambda i: "(la misma lluvia de la entrada)" if i is None else vs[i],
                      index=opc_o.index(vo_def) if vo_def in opc_o else 0)
    opc_j = [None] + ids
    vj = c3.selectbox("Juez (habilidad real)", opc_j, key=f"pr_vj_{sis}",
                      format_func=lambda i: "(sin juez: solo habilidad aparente)" if i is None else vs[i],
                      index=opc_j.index(sug.get("version_juez")) if sug.get("version_juez") in opc_j else 0)
    fin = c4.text_input("Fin del periodo", sug["fin_periodo"], key="pr_fin", help="El manuscrito modela 1981–2024")
    if vj is None:
        st.caption("Sin juez, la prueba se califica solo contra el propio objetivo (habilidad aparente).")
    st.subheader("Partición y validación cruzada")
    c1, c2, c3, c4 = st.columns(4)
    modo = c1.radio("Modo", ["anclado", "proporcional"], key="pr_modo",
                    help="Anclado: prueba desde una fecha fija y 70:15 antes. Proporcional: 70/15/15 literal (sensibilidad).")
    ini = c1.text_input("Inicio de la prueba", "2015-01-01", key="pr_ini", disabled=modo != "anclado")
    ft = c2.number_input("Entrenamiento (%)", 10, 90, 70, 5, key="pr_ft")
    fv = c2.number_input("Validación (%)", 5, 50, 15, 5, key="pr_fv")
    c2.caption(f"Prueba: {100 - ft - fv} %")
    h = c3.number_input("Horizonte h (meses)", 1, 12, 1, key="pr_h")
    emb = c3.number_input("Embargo e (meses además de h)", 0, 12, 2, key="pr_emb",
                          help="e = 0 reproduce la regla del manuscrito; e = 2 evita compartir meses de lluvia del SPI-3")
    k = c4.number_input("Pliegues k", 2, 10, 5, key="pr_k")
    fi = c4.slider("Ventana inicial", 0.2, 0.7, 0.40, 0.05, key="pr_fi")
    al = c4.checkbox("Bloques en años completos", False, key="pr_al")
    fp = 100 - ft - fv
    return {"version_entrada": ve, "version_objetivo": vo, "version_juez": vj, "fin_periodo": fin or None,
            "particion": {"modo": modo, "frac_entrenamiento": ft / 100, "frac_validacion": fv / 100,
                          "frac_prueba": fp / 100, "inicio_prueba": ini, "horizonte": int(h), "embargo": int(emb)},
            "cv": {"n_pliegues": int(k), "frac_inicial": float(fi), "alinear_anios": al}}


def _cronograma(vp: dict) -> None:
    r = vp["particion"]
    filas = [{"subconjunto": n, "emisiones": f"{r[k]['inicio']} → {r[k]['fin']}", "objetivos": f"{r[k]['objetivo_inicio']} → "
              f"{r[k]['objetivo_fin']}", "fechas": r[k]["n_fechas"], "filas": r[k]["n_filas"],
              "% filas": round(100 * r[k]["frac_filas"], 1), "% sequía": round(100 * vp["prevalencia_sequia"][k], 1)}
             for n, k in (("entrenamiento", "entrenamiento"), ("validación", "validacion"), ("prueba", "prueba"))]
    st.dataframe(pd.DataFrame(filas), hide_index=True, width="stretch")
    st.caption(f"Brecha de {r['brecha_meses']} meses: {r['filas_purgadas']} filas purgadas · SPI ajustado hasta "
               f"{vp['tabla']['fin_ajuste_spi']} · {vp['tabla']['filas']} filas, {len(vp['tabla']['puntos'])} puntos"
               + (f" · {vp['prueba_con_juez']} pares de prueba con juez" if vp.get("prueba_con_juez") is not None else ""))
    barras = [dict(fila="Partición", ini=r[k]["inicio"], fin=r[k]["fin"], tipo=n)
              for n, k in (("entrenamiento", "entrenamiento"), ("validación", "validacion"), ("prueba", "prueba"))]
    for x in vp["pliegues"]:
        barras += [dict(fila=f"Pliegue {x['pliegue']}", ini=x["entrena_desde"], fin=x["entrena_hasta"], tipo="entrenamiento"),
                   dict(fila=f"Pliegue {x['pliegue']}", ini=x["valida_desde"], fin=x["valida_hasta"], tipo="validación")]
    gb = pd.DataFrame(barras)
    gb["fin"] = pd.to_datetime(gb["fin"]) + pd.offsets.MonthEnd(0)
    fig = px.timeline(gb, x_start="ini", x_end="fin", y="fila", color="tipo", color_discrete_map=COLORES)
    fig.update_yaxes(autorange="reversed", title=None)
    fig.update_layout(height=300, legend_title=None, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, width="stretch")
    with st.expander("Pliegues de la validación cruzada"):
        st.dataframe(pd.DataFrame(vp["pliegues"]), hide_index=True, width="stretch")


def _configurar(opts: dict) -> None:
    puede = api.can("protocolo:ejecutar") and not _guest()
    if not puede:
        st.info("Su rol (o el acceso de invitado) permite consultar ejecuciones, pero no iniciarlas.")
    if not opts["versiones"]:
        st.warning("No hay versiones de datos reales cargadas.")
        return
    body = _cuerpo_vista(opts)
    if body["particion"]["frac_prueba"] <= 0:
        st.error("Las fracciones deben dejar un porcentaje positivo para la prueba")
        return
    if st.button("👁️ Vista previa de la partición", key="pr_vp"):
        with st.spinner("Construyendo la tabla del sistema (SPI ajustado solo con el entrenamiento)…"):
            try:
                st.session_state.pr_vista = {"body": body, "res": api.post("/protocolo/vista-previa", json=body)}
            except api.ApiError as e:
                api.show_error(e)
    vista = st.session_state.get("pr_vista")
    if vista:
        if vista["body"] != body:
            st.caption("⚠ La configuración cambió desde la última vista previa.")
        _cronograma(vista["res"])
    st.subheader("Modelos y búsqueda")
    etq = _etq(opts)
    mods = st.multiselect("Algoritmos", list(etq), default=list(etq), format_func=etq.get, key="pr_mods")
    tab = pd.DataFrame(opts["tabla_espacios"])
    tab = tab[tab["modelo"].isin(mods)]
    ed = st.data_editor(tab, hide_index=True, width="stretch", num_rows="fixed", key="pr_esp",
                        disabled=["modelo", "hiperparametro", "tipo", "origen"],
                        column_config={"distribucion": st.column_config.SelectboxColumn(options=["uniforme", "log", "discreta"])})
    c = st.columns(4)
    ens = {}
    for col, b in zip(c[:3], ("random_forest", "xgboost", "svm")):
        if b in mods:
            ens[b] = int(col.number_input(f"Ensayos {etq[b]}", 2, 300, int(opts["ensayos"][b]), key=f"pr_e_{b}"))
    semilla = int(c[3].number_input("Semilla", 0, 2**31 - 1, 42, key="pr_seed"))
    c = st.columns(4)
    sel = c[0].selectbox("Selección del modelo", list(CRITERIOS), format_func=CRITERIOS.get, key="pr_sel")
    nboot = int(c[1].number_input("Réplicas bootstrap", 50, 5000, 1000, 50, key="pr_nb"))
    bloque = int(c[2].number_input("Bloque bootstrap (meses)", 3, 36, 12, key="pr_bl"))
    etiqueta = c[3].text_input("Etiqueta", "sistema_D", key="pr_tag")
    c = st.columns(4)
    usar_shap = c[0].checkbox("SHAP", True, key="pr_shap")
    reent = c[1].checkbox("Reentrenar con entr. + validación", True, key="pr_re")
    loso = c[2].checkbox("Sensibilidad: excluir un punto", False, key="pr_loso")
    repetir = c[3].checkbox("Repetir configuración ya ejecutada", False, key="pr_rep",
                            help="Vuelve a evaluar la prueba independiente con la misma configuración (queda en la bitácora)")
    umb = opts["umbral_humo"]
    humo = (ens and min(ens.values()) < umb["ensayos"]) or nboot < umb["n_bootstrap"]
    if humo:
        st.warning(f"Con menos de {umb['ensayos']} ensayos por modelo o {umb['n_bootstrap']} réplicas bootstrap la ejecución "
                   "se registra como **humo**: sirve para probar el flujo, no para citar resultados.")
    st.info("La prueba independiente se evalúa una sola vez por ejecución. Ajuste la configuración con la vista previa y la "
            "validación cruzada, nunca mirando los resultados de la prueba.")
    if st.button("▶️ Ejecutar el protocolo", type="primary", disabled=not puede or not mods, key="pr_run"):
        full = {**body, "modelos": mods, "ensayos": ens, "semilla": semilla, "seleccion": sel,
                "tabla_espacios": _registros_json(ed), "n_bootstrap": nboot, "bloque_bootstrap": bloque,
                "shap": usar_shap, "reentrenar_con_validacion": reent, "sensibilidad_loso": loso, "etiqueta": etiqueta,
                "repetir": repetir}
        try:
            with st.spinner("Validando la configuración y encolando…"):
                r = api.post("/protocolo/ejecuciones", json=full)
            st.session_state.pr_run_id = r["run_id"]
            st.success(f"Ejecución {r['run_id'][:8]} {ESTADO.get(r['estado'], r['estado'])}. Siga el avance en «Monitoreo».")
        except api.ApiError as e:
            api.show_error(e)


# --------------------------------------------------------------------------- monitoreo
def _monitoreo() -> None:
    try:
        runs = api.get("/protocolo/ejecuciones")
    except api.ApiError as e:
        api.show_error(e)
        return
    if not runs:
        st.info("Aún no hay ejecuciones.")
        return
    ids = [r["run_id"] for r in runs]
    act = st.session_state.get("pr_run_id") or next((r["run_id"] for r in runs if r["estado"] in ("queued", "running")), ids[0])
    rid = st.selectbox("Ejecución", ids, index=ids.index(act) if act in ids else 0, key="pr_mon_sel",
                       format_func=lambda i: next(f"{i[:8]} · {ESTADO.get(r['estado'], r['estado'])} · h={r['horizonte']}"
                                                  f"{' · humo' if r['humo'] else ''}" for r in runs if r["run_id"] == i))
    _vivo(rid)


@st.fragment(run_every=3)
def _vivo(run_id: str) -> None:
    try:
        r = api.get(f"/protocolo/ejecuciones/{run_id}")
    except api.ApiError as e:
        api.show_error(e)
        return
    pg = r["progreso"] or {}
    last = pg.get("ultimo") or {}
    c = st.columns(3)
    c[0].metric("Estado", ESTADO.get(r["estado"], r["estado"]))
    c[1].metric("Horizonte", f"{r['horizonte']} mes(es)")
    c[2].metric("Modelos", len(r["modelos"]))
    frac = 1.0 if r["estado"] == "completed" else float(last.get("fraccion") or 0.0)
    st.progress(min(1.0, frac), text=last.get("mensaje") or "—")
    if pg.get("tabla"):
        t = pg["tabla"]
        st.caption(f"Tabla: {t.get('filas')} filas · {len(t.get('puntos', []))} puntos · SPI ajustado hasta {t.get('fin_ajuste_spi')}")
    st.caption(f"run_id {r['run_id']} · versiones {r['version_entrada']} → {r['version_objetivo']} · semilla {r['semilla']} · "
               f"usuario {r['usuario']}")
    if r["estado"] in ("queued", "running"):
        st.caption("Las métricas se publican al terminar la ejecución.")
        if api.can("protocolo:ejecutar") and not _guest() and st.button("⏹️ Cancelar", key=f"pr_cancel_{run_id}"):
            try:
                st.info(api.post(f"/protocolo/ejecuciones/{run_id}/cancelar")["estado"])
            except api.ApiError as e:
                api.show_error(e)
    if r.get("error"):
        (st.error if r["estado"] == "failed" else st.warning)(r["error"])


# --------------------------------------------------------------------------- resultados
def _archivo(run_id: str, nombre: str):
    try:
        d = api.get(f"/protocolo/ejecuciones/{run_id}/archivo/{nombre}")
    except api.ApiError:
        return None
    if isinstance(d, dict) and set(d) >= {"columns", "data"}:
        return pd.DataFrame(d["data"], columns=d["columns"], index=d.get("index"))
    return d


def _num(v) -> str:
    """Valor legible: enteros tal cual y decimales con 4 cifras significativas."""
    if v is None or (isinstance(v, float) and v != v):
        return ""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return str(v)
    return str(int(v)) if float(v).is_integer() else f"{v:.4g}"


def _posicion(v, esp: dict) -> str:
    """Dónde quedó el valor elegido dentro del rango buscado (en escala logarítmica si la búsqueda fue logarítmica)."""
    lo, hi = esp.get("min"), esp.get("max")
    if not isinstance(v, (int, float)) or lo is None or hi is None or hi <= lo:
        return ""
    if esp.get("dist") == "log" and lo > 0 and v > 0:
        pos = (np.log(v) - np.log(lo)) / (np.log(hi) - np.log(lo))
    else:
        pos = (v - lo) / (hi - lo)
    if pos <= 0.05:
        return "en el mínimo"
    if pos >= 0.95:
        return "en el máximo"
    return f"{pos * 100:.0f} % del rango"


def _hiperparametros(R: dict, etq: dict) -> None:
    """Hiperparámetros elegidos por la búsqueda, con su rango, su importancia y el resumen de cada búsqueda."""
    g = R.get("ganador")
    espacios = (R.get("config") or {}).get("espacios") or {}
    filas, busq, pesos = [], [], []
    for m, info in (R.get("modelos") or {}).items():
        nombre = etq.get(m, m) + (" ★" if m == g else "")
        b = info.get("busqueda") or {}
        imp = b.get("importancia_hiperparametros") or {}
        for hp, v in (info.get("mejores_params") or {}).items():
            esp = (espacios.get(m) or {}).get(hp) or {}
            filas.append({"modelo": nombre, "hiperparámetro": hp, "elegido": _num(v), "inicial": _num(esp.get("inicial")),
                          "mínimo": _num(esp.get("min")), "máximo": _num(esp.get("max")),
                          "búsqueda": esp.get("dist", ""), "posición en el rango": _posicion(v, esp),
                          "importancia": f"{imp[hp] * 100:.0f} %" if hp in imp else ""})
        if info.get("n_arboles"):
            filas.append({"modelo": nombre, "hiperparámetro": "n_estimators (árboles)", "elegido": _num(info["n_arboles"]),
                          "inicial": "", "mínimo": "", "máximo": "",
                          "búsqueda": {"random_forest": "convergencia del error OOB",
                                       "xgboost": "parada temprana"}.get(m, "automático"),
                          "posición en el rango": "", "importancia": ""})
        if b:
            ini, mej = b.get("valor_inicial"), b.get("mejor_valor")
            busq.append({"modelo": nombre, "ensayos": b.get("n_ensayos"), "completos": b.get("n_completos"),
                         "podados": b.get("n_podados"), "ensayo elegido": b.get("ensayo_elegido"),
                         "RMSE-CV con valores iniciales": ini, "RMSE-CV del elegido": mej,
                         "mejora": f"{(1 - mej / ini) * 100:.1f} %" if ini and mej else "",
                         "tiempo (s)": b.get("tiempo_s")})
        if info.get("pesos"):
            pesos.append({"ensamble": nombre, **{etq.get(k, k): v for k, v in info["pesos"].items()}})
    if not filas:
        st.info("Esta ejecución no guardó los hiperparámetros elegidos.")
        return
    st.markdown("**Hiperparámetros elegidos**")
    st.dataframe(pd.DataFrame(filas), hide_index=True, width="stretch")
    st.caption("Elegidos por la búsqueda TPE (Optuna) con el menor RMSE medio en los 5 pliegues de la validación cruzada del "
               "entrenamiento. «Posición en el rango» indica si el valor quedó en un extremo del intervalo buscado; "
               "«importancia» es cuánto influyó cada hiperparámetro en el error durante la búsqueda. ★ modelo elegido.")
    if busq:
        st.markdown("**Resumen de cada búsqueda**")
        st.dataframe(pd.DataFrame(busq).round(4), hide_index=True, width="stretch")
    if pesos:
        st.markdown("**Pesos de los ensambles**")
        st.dataframe(pd.DataFrame(pesos).round(3), hide_index=True, width="stretch")
        st.caption("Apilamiento: coeficientes de la regresión de segundo nivel sobre los pronósticos de cada modelo base. "
                   "Votación: pesos de cada modelo base en el promedio.")


def _resultados(opts: dict) -> None:
    etq = _etq(opts)
    try:
        runs = [r for r in api.get("/protocolo/ejecuciones") if r["estado"] == "completed"]
    except api.ApiError as e:
        api.show_error(e)
        return
    if not runs:
        st.info("Aún no hay ejecuciones completadas.")
        return
    ids = [r["run_id"] for r in runs]
    rid = st.selectbox("Ejecución completada", ids, key="pr_res_sel",
                       format_func=lambda i: next(f"{i[:8]} · h={r['horizonte']} · {r['configuracion'].get('etiqueta', '')}"
                                                  f"{' · humo' if r['humo'] else ''} · {str(r['fin'])[:16]}" for r in runs if r["run_id"] == i))
    run = next(r for r in runs if r["run_id"] == rid)
    R = _archivo(rid, "resumen.json")
    if not isinstance(R, dict):
        st.warning("No se pudo leer el resumen de la ejecución.")
        return
    g = R["ganador"]
    if run["humo"]:
        st.error("Ejecución de humo (presupuesto mínimo): sus métricas no tienen valor experimental.")
    st.subheader(f"Modelo elegido: {etq.get(g, g)}")
    real = (R.get("metricas_prueba_juez") or {}).get(g)
    pm = real or R["metricas_prueba"][g]
    tipo = "real, contra el juez" if real else "contra el propio objetivo"
    c = st.columns(4)
    ui.kpi(c[0], "SS frente a climatología", f"{pm['ss_climatologia']:.3f}", f"Habilidad {tipo} en la prueba")
    ui.kpi(c[1], "RMSE (prueba)", f"{pm['rmse']:.3f}", f"Error {tipo}")
    ui.kpi(c[2], "AUC sequía", f"{pm['auc']:.3f}" if pm.get("auc") is not None else None)
    ui.kpi(c[3], "Adoptable", "sí" if R["adopcion"][g]["cumple_regla"] else "no",
           "Supera a la climatología y a la persistencia operativa con p de Holm < 0,05")
    for n in R.get("notas_seleccion", []):
        st.info(n)
    t = st.tabs(["Validación cruzada", "Validación y selección", "Hiperparámetros", "Prueba", "Series", "SHAP y robustez",
                 "Registro y exportación"])
    with t[0]:
        cv = _archivo(rid, "cv_rmse_pliegues.csv")
        if cv is not None:
            cv = cv.set_index(cv.columns[0])
            st.dataframe(pd.concat([cv, cv.agg(["mean", "std"]).rename(index={"mean": "media", "std": "DE"})]).round(4), width="stretch")
            lg = cv.reset_index(names="pliegue").melt("pliegue", var_name="modelo", value_name="RMSE")
            st.plotly_chart(px.strip(lg, x="modelo", y="RMSE", color="pliegue"), width="stretch")
        fr = R.get("friedman_cv") or {}
        if fr.get("p") is not None:
            st.caption(f"Friedman: χ² = {fr['chi2']:.3f}, p = {fr['p']:.3f}")
        st.dataframe(pd.DataFrame(R["pliegues_cv"]), hide_index=True, width="stretch")
    with t[1]:
        for nombre in ("seleccion.csv", "metricas_validacion.csv"):
            d = _archivo(rid, nombre)
            if d is not None:
                st.dataframe(d.round(4), width="stretch")
        st.json(R.get("calibracion", {}), expanded=False)
    with t[2]:
        _hiperparametros(R, etq)
    with t[3]:
        pt = pd.DataFrame(R["metricas_prueba"]).T
        pj = R.get("metricas_prueba_juez")
        if pj:
            st.markdown("**Habilidad aparente (contra el propio objetivo) y real (contra el juez)**")
            dmj = _archivo(rid, "diebold_mariano_juez.csv")
            filas = []
            for m in list(R["modelos"]) + [k for k in pj if k not in R["modelos"]]:
                propio = R["metricas_prueba"].get(m, {})
                real = pj.get(m, {})
                ic = real.get("ss_ic95") or [None, None]
                ph = None
                if dmj is not None and len(dmj):
                    sel = dmj[(dmj["a"] == m) & (dmj["b"] == "climatologia")]
                    ph = float(sel["p_holm"].iloc[0]) if len(sel) else None
                filas.append({"modelo o referencia": etq.get(m, m) + (" ★" if m == g else ""),
                              "R² propio": propio.get("r2") if m in R["modelos"] else None,
                              "SS propio": propio.get("ss_climatologia") if m in R["modelos"] else None,
                              "RMSE (juez)": real.get("rmse"), "r (juez)": real.get("r_pearson"),
                              "SS real": real.get("ss_climatologia"),
                              "IC95 SS real": f"[{ic[0]:.2f}; {ic[1]:.2f}]" if ic[0] is not None and ic[1] is not None else "",
                              "p de Holm (vs climatología)": ph})
            st.dataframe(pd.DataFrame(filas).round(3), hide_index=True, width="stretch")
            st.caption(f"{R.get('n_pares_juez')} pares punto-mes con juez · la regla de adopción usa la habilidad "
                       f"{'real' if R.get('adopcion_base') == 'juez' else 'aparente'} · ★ modelo elegido en la validación")
        st.markdown("**Métricas contra el propio objetivo**")
        cols = [x for x in ["n", "rmse", "mae", "r2", "r_pearson", "ss_climatologia", "ss_persistencia_operativa",
                            "ss_persistencia_objetivo", "ss_persistencia_piscop", "brier", "bss", "auc", "det_pod",
                            "det_far", "det_pofd", "cobertura_80", "cobertura_95"] if x in pt]
        st.dataframe(pt[cols].apply(pd.to_numeric, errors="coerce").round(3), width="stretch")
        filas = [{"modelo": etq.get(m, m), "SS": R["metricas_prueba"][m]["ss_climatologia"],
                  "lo": (R["metricas_prueba"][m].get("ss_ic95") or [np.nan, np.nan])[0],
                  "hi": (R["metricas_prueba"][m].get("ss_ic95") or [np.nan, np.nan])[1]} for m in R["modelos"]]
        d = pd.DataFrame(filas)
        fig = go.Figure(go.Scatter(x=d["SS"], y=d["modelo"], mode="markers", marker=dict(size=10),
                                   error_x=dict(type="data", symmetric=False, array=d["hi"] - d["SS"], arrayminus=d["SS"] - d["lo"])))
        fig.add_vline(x=0, line_dash="dash", annotation_text="climatología")
        fig.update_layout(height=300, xaxis_title="SS frente a la climatología (IC95, bootstrap por bloques)")
        st.plotly_chart(fig, width="stretch")
        dm = _archivo(rid, "diebold_mariano.csv")
        if dm is not None:
            st.markdown("**Diebold-Mariano (Newey-West, Holm)**")
            st.dataframe(dm.round(4), hide_index=True, width="stretch")
    with t[4]:
        pp = _archivo(rid, "predicciones_prueba.csv")
        if pp is not None and len(pp):
            pp["target_date"] = pd.to_datetime(pp["target_date"])
            c1, c2 = st.columns(2)
            gr = c1.selectbox("Punto", sorted(pp["_grupo"].astype(str).unique()), key="pr_pt")
            mo = c2.selectbox("Modelo", list(R["modelos"]), index=list(R["modelos"]).index(g), format_func=lambda x: etq.get(x, x),
                              key="pr_mo")
            x = pp[pp["_grupo"].astype(str) == gr].sort_values("target_date")
            q = R["calibracion"][mo]["q80"]
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=x["target_date"], y=x[f"pred_{mo}"] + q, line=dict(width=0), showlegend=False))
            fig.add_trace(go.Scatter(x=x["target_date"], y=x[f"pred_{mo}"] - q, fill="tonexty", line=dict(width=0),
                                     name="intervalo conformal 80 %", fillcolor="rgba(42,111,219,.18)"))
            fig.add_trace(go.Scatter(x=x["target_date"], y=x["y_spi3"], name="observado (PISCOp)", line=dict(color="black")))
            fig.add_trace(go.Scatter(x=x["target_date"], y=x[f"pred_{mo}"], name=f"pronóstico {etq.get(mo, mo)}",
                                     line=dict(color="#2a6fdb")))
            fig.add_hline(y=-1, line_dash="dot")
            fig.update_layout(height=360, yaxis_title="SPI-3", legend=dict(orientation="h"))
            st.plotly_chart(fig, width="stretch")
    with t[5]:
        imp = _archivo(rid, "shap_importancia.csv")
        if imp is not None:
            imp = imp.set_index(imp.columns[0]).iloc[:, 0].sort_values().tail(15)
            st.plotly_chart(px.bar(imp, orientation="h", labels={"value": "media |SHAP|", "index": ""}), width="stretch")
            st.caption(f"{(R.get('shap') or {}).get('metodo', '')} · estabilidad {(R.get('shap') or {}).get('estabilidad', {})}")
        for nombre, titulo in (("estabilidad.csv", "Estabilidad por periodo, fase ENOS, región y punto"),
                               ("deriva.csv", "Deriva entre entrenamiento y prueba")):
            d = _archivo(rid, nombre)
            if d is not None:
                st.markdown(f"**{titulo}**")
                st.dataframe(d.round(3), hide_index=True, width="stretch")
        st.markdown("**Sensibilidad**")
        st.json(R.get("sensibilidad", {}), expanded=False)
    with t[6]:
        if run.get("modelo_registrado"):
            st.success(f"El modelo elegido ya está registrado en el catálogo (versión de modelo #{run['modelo_registrado']}).")
        puede = api.can("protocolo:ejecutar") and api.can("modelos:ver") and not _guest()
        mo = st.selectbox("Modelo a registrar como candidato", list(R["modelos"]), index=list(R["modelos"]).index(g),
                          format_func=lambda x: etq.get(x, x), key="pr_reg_mo")
        st.caption("El registro crea una versión «candidato» en el catálogo. Para usarla en Predicción hay que promoverla en "
                   "«Monitoreo y MLOps»; nunca se despliega sola.")
        if st.button("📌 Registrar en el catálogo de modelos", disabled=not puede, key="pr_reg"):
            try:
                out = api.post(f"/protocolo/ejecuciones/{rid}/registrar", json={"modelo": mo})
                st.success(f"{out['modelo']} v{out['version']} registrado como {out['etapa']}. {out['aviso']}")
            except api.ApiError as e:
                api.show_error(e)
        if api.can("protocolo:exportar"):
            if st.button("Preparar exportación (.zip)", key="pr_zip_prep"):
                try:
                    st.session_state.pr_zip = (rid, api.get(f"/protocolo/ejecuciones/{rid}/zip", raw=True))
                except api.ApiError as e:
                    api.show_error(e)
            z = st.session_state.get("pr_zip")
            if z and z[0] == rid:
                st.download_button("⬇ Descargar resultados (CSV y JSON)", z[1], f"protocolo_{rid[:8]}.zip", mime="application/zip")
        st.json({"versiones": R.get("versiones"), "sha256_datos": R.get("sha256_datos"),
                 "prueba_evaluada_en": R.get("prueba_evaluada_en")}, expanded=False)


# --------------------------------------------------------------------------- historial
def _historial() -> None:
    try:
        runs = api.get("/protocolo/ejecuciones")
    except api.ApiError as e:
        api.show_error(e)
        return
    if not runs:
        st.info("Aún no hay ejecuciones.")
        return
    filas = [{"run_id": r["run_id"][:8], "estado": ESTADO.get(r["estado"], r["estado"]), "humo": r["humo"],
              "horizonte": r["horizonte"], "modo": r["configuracion"].get("particion", {}).get("modo"),
              "embargo": r["configuracion"].get("particion", {}).get("embargo"), "modelos": len(r["modelos"]),
              "ganador": (r.get("resumen") or {}).get("ganador"), "registrado": r.get("modelo_registrado"),
              "usuario": r["usuario"], "creado (UTC)": str(r["creado"])[:16], "fin (UTC)": str(r["fin"] or "")[:16]} for r in runs]
    st.dataframe(pd.DataFrame(filas), hide_index=True, width="stretch")
