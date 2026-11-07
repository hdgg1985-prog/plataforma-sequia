"""Perfil del usuario: datos, preferencias, cambio de contraseña y sesiones."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from frontend.components import api, ui


def render(force: bool = False) -> None:
    ui.reset_counters("perfil")
    st.title("👤 Mi perfil")
    u = st.session_state.user
    with st.form("pw"):
        st.subheader("Cambiar contraseña")
        cur = st.text_input("Contraseña actual", type="password")
        new = st.text_input("Nueva contraseña", type="password", help="≥10 caracteres con mayúscula, minúscula, dígito y símbolo; sin el usuario")
        rep = st.text_input("Repetir nueva contraseña", type="password")
        if st.form_submit_button("Actualizar contraseña", type="primary"):
            if new != rep:
                st.error("Las contraseñas no coinciden")
            else:
                try:
                    st.success(api.post("/auth/change-password", json={"current_password": cur, "new_password": new})["mensaje"])
                    st.session_state.user = api.get("/auth/me")
                    if force:
                        st.rerun()
                except api.ApiError as e:
                    api.show_error(e)
    if force:
        return
    st.markdown(f"**Usuario:** {u['username']} · **Roles:** {', '.join(u['role_names'])}")
    prof = u.get("profile") or {}
    with st.form("prof"):
        st.subheader("Datos y preferencias")
        pos = st.text_input("Cargo", prof.get("position") or "")
        inst = st.text_input("Institución", prof.get("institution") or "")
        ph = st.text_input("Teléfono", prof.get("phone") or "")
        prefs = prof.get("preferences") or {}
        st_def = st.text_input("Punto preferido en el dashboard", prefs.get("estacion_preferida", "HUA"))
        if st.form_submit_button("Guardar perfil"):
            try:
                st.session_state.user = api.put("/auth/me/profile", json={"position": pos, "institution": inst, "phone": ph,
                                                                          "preferences": {**prefs, "estacion_preferida": st_def.upper()}})
                st.success("Perfil actualizado")
            except api.ApiError as e:
                api.show_error(e)
    st.subheader("Mis sesiones")
    try:
        st.dataframe(pd.DataFrame(api.get("/auth/sessions")), hide_index=True, use_container_width=True)
    except api.ApiError as e:
        api.show_error(e)
    with st.expander("Mis permisos efectivos"):
        st.write(", ".join(u["permissions"]))
