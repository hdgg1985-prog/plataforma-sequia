"""Bitácora de auditoría: búsqueda, filtros, consulta histórica, exportación, integridad y retención."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from frontend.components import api, ui

MODULES = ["", "auth", "usuarios", "roles", "auditoria", "datos", "eda", "modelos", "prediccion", "dashboard", "reportes", "admin", "monitoreo"]


def render() -> None:
    ui.reset_counters("auditoria")
    ui.header("🛡️ Bitácora y auditoría", "Registro inmutable (trigger PostgreSQL) y encadenado con HMAC-SHA256",
              "Cada evento registra usuario, rol, fecha/hora con zona horaria (UTC), sesión, módulo, operación, entrada y salida "
              "resumidas, resultado, estado, identificador de correlación e IP. No se registran contraseñas, tokens ni secretos.")
    with st.form("f"):
        c = st.columns(4)
        user = c[0].text_input("Usuario")
        mod = c[1].selectbox("Módulo", MODULES)
        status = c[2].selectbox("Estado", ["", "EXITO", "ERROR"])
        op = c[3].text_input("Operación contiene")
        c = st.columns(4)
        start = c[0].date_input("Desde", value=None)
        end = c[1].date_input("Hasta", value=None)
        q = c[2].text_input("Texto o ID de correlación")
        size = c[3].selectbox("Tamaño de página", [50, 100, 250, 500])
        page = st.number_input("Página", 1, 100000, 1)
        st.form_submit_button("Buscar")
    params = {k: v for k, v in {"username": user, "module": mod, "status": status, "operation": op, "q": q, "size": size, "page": page,
                                "start": f"{start}T00:00:00" if start else None, "end": f"{end}T23:59:59" if end else None}.items() if v}
    try:
        r = api.get("/audit", params=params)
    except api.ApiError as e:
        api.show_error(e)
        return
    df = pd.DataFrame(r["items"])
    st.caption(f"{r['total']} eventos encontrados")
    if len(df):
        st.dataframe(df[["id", "ts", "username", "role", "module", "operation", "status", "result", "correlation_id", "ip", "duration_ms"]],
                     hide_index=True, use_container_width=True, height=420)
        eid = st.selectbox("Detalle del evento", df["id"].tolist())
        ev = df.set_index("id").loc[eid]
        c1, c2 = st.columns(2)
        c1.markdown("**Entrada**")
        c1.json(ev["input"] or {})
        c2.markdown("**Salida**")
        c2.json(ev["output"] or {})
    c1, c2, c3 = st.columns(3)
    if api.can("auditoria:exportar") and c1.button("Preparar exportación Excel"):
        c1.download_button("⬇ Descargar bitácora filtrada", api.get("/audit/export", params={k: v for k, v in params.items() if k in
                                                                                          ("username", "module", "status", "start", "end")}, raw=True),
                           "bitacora.xlsx")
    if c2.button("Verificar integridad de la cadena"):
        v = api.get("/audit/verify")
        (c2.success if v["integra"] else c2.error)(f"{v['eventos_verificados']} eventos verificados – "
                                                   + ("íntegra" if v["integra"] else f"alterados: {v['eventos_alterados']}"))
    if api.can("auditoria:eliminar") and api.can("admin:eliminar") and c3.button("Aplicar política de retención"):
        try:
            r2 = api.post("/audit/purge")
            c3.success(f"{r2['eliminados']} eventos anteriores a {r2['dias_retencion']} días eliminados")
        except api.ApiError as e:
            api.show_error(e)
