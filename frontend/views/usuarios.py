"""Administración de usuarios, roles y permisos (RBAC configurable sin modificar código)."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from frontend.components import api, ui


def render() -> None:
    ui.reset_counters("usuarios")
    ui.header("👥 Usuarios, roles y permisos", "Control de acceso basado en roles por módulo y operación",
              "Los permisos tienen la forma `módulo:acción`. Los cambios surten efecto en la siguiente petición del usuario.")
    try:
        users = api.get("/users")
        roles = api.get("/roles")
    except api.ApiError as e:
        api.show_error(e)
        return
    df = pd.DataFrame([{"ID": u["id"], "Usuario": u["username"], "Nombre": u["full_name"], "Correo": u["email"], "Roles": ", ".join(u["roles"]),
                        "Activo": u["is_active"], "Debe cambiar contraseña": u["must_change_password"], "Último acceso": str(u["last_login_at"] or "")[:19]}
                       for u in users])
    st.dataframe(df, hide_index=True, use_container_width=True)
    codes = [r["code"] for r in roles]
    if api.can("usuarios:crear"):
        with st.expander("➕ Crear usuario"), st.form("cu"):
            c1, c2 = st.columns(2)
            un = c1.text_input("Usuario")
            em = c2.text_input("Correo")
            fn = c1.text_input("Nombre completo")
            pw = c2.text_input("Contraseña inicial", type="password", help="≥10 caracteres con mayúscula, minúscula, dígito y símbolo")
            rs = st.multiselect("Roles", codes, default=["consulta"])
            if st.form_submit_button("Crear"):
                try:
                    api.post("/users", json={"username": un, "email": em, "full_name": fn, "password": pw, "roles": rs})
                    st.success("Usuario creado (deberá cambiar la contraseña al ingresar)")
                    st.rerun()
                except api.ApiError as e:
                    api.show_error(e)
    if api.can("usuarios:editar") and users:
        with st.expander("✏️ Editar usuario"):
            u = st.selectbox("Usuario", users, format_func=lambda x: f"{x['username']} – {x['full_name']}")
            with st.form("eu"):
                rs = st.multiselect("Roles", codes, default=u["roles"])
                act = st.checkbox("Activo", u["is_active"])
                fn = st.text_input("Nombre", u["full_name"])
                c1, c2 = st.columns(2)
                save = c1.form_submit_button("Guardar")
                reset = c2.form_submit_button("Generar contraseña temporal")
            try:
                if save:
                    api.put(f"/users/{u['id']}", json={"roles": rs, "is_active": act, "full_name": fn})
                    st.success("Actualizado")
                if reset:
                    r = api.post(f"/users/{u['id']}/reset-password")
                    st.warning(f"Contraseña temporal (se muestra una sola vez): `{r['contrasena_temporal']}`")
            except api.ApiError as e:
                api.show_error(e)
    st.subheader("Matriz de permisos por rol")
    perms = api.get("/permissions")
    mat = pd.DataFrame(False, index=[p["code"] for p in perms], columns=codes)
    for r in roles:
        mat.loc[r["permissions"], r["code"]] = True
    if api.can("roles:editar"):
        edited = st.data_editor(mat, use_container_width=True, height=500, key="perm_editor",
                                disabled=["superadmin"])
        if st.button("Guardar cambios de permisos", type="primary"):
            n = 0
            for r in roles:
                if r["code"] == "superadmin":
                    continue
                new = sorted(edited.index[edited[r["code"]]].tolist())
                if new != sorted(r["permissions"]):
                    try:
                        api.put(f"/roles/{r['id']}/permissions", json={"permissions": new})
                        n += 1
                    except api.ApiError as e:
                        api.show_error(e)
            st.success(f"{n} rol(es) actualizado(s)")
    else:
        st.dataframe(mat, use_container_width=True, height=500)
    if api.can("roles:crear"):
        with st.expander("➕ Crear rol"), st.form("cr"):
            code = st.text_input("Código (minúsculas y _)")
            name = st.text_input("Nombre")
            desc = st.text_input("Descripción")
            ps = st.multiselect("Permisos", [p["code"] for p in perms])
            if st.form_submit_button("Crear rol"):
                try:
                    api.post("/roles", json={"code": code, "name": name, "description": desc, "permissions": ps})
                    st.success("Rol creado")
                except api.ApiError as e:
                    api.show_error(e)
