"""Frontend Streamlit – Plataforma IA de pronóstico de sequía (La Libertad).

Ejecutar:  streamlit run frontend/app.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from frontend.components import api  # noqa: E402
from frontend.views import (admin, auditoria, dashboard, datos, eda, entrenamiento, entrenamiento_anidado, evaluacion, protocolo,  # noqa: E402
                            explicabilidad_imagenes, imagenes, monitoreo, perfil, prediccion, reportes, usuarios)

st.set_page_config(page_title="IA Sequía La Libertad", page_icon="💧", layout="wide", initial_sidebar_state="expanded")


def login_view() -> None:
    c1, c2, c3 = st.columns([1, 1.4, 1])
    with c2:
        st.title("💧 Plataforma IA – Riesgo de sequía")
        st.caption("Cuencas de La Libertad · Pronóstico de SPI-3 · CRISP-DM")
        tab_login, tab_reset = st.tabs(["Iniciar sesión", "Recuperar contraseña"])
        with tab_login, st.form("login"):
            u = st.text_input("Usuario", max_chars=60)
            p = st.text_input("Contraseña", type="password", max_chars=200)
            if st.form_submit_button("Ingresar", type="primary", use_container_width=True):
                if not u or not p:
                    st.warning("Ingrese usuario y contraseña")
                else:
                    try:
                        r = api.post("/auth/login", json={"username": u, "password": p})
                        st.session_state.token, st.session_state.user = r["access_token"], r["user"]
                        st.rerun()
                    except api.ApiError as e:
                        api.show_error(e)
        with tab_reset:
            with st.form("forgot"):
                st.markdown("**1. Solicitar código.** Un administrador le entregará el código por un canal verificado.")
                fu = st.text_input("Usuario", key="fu")
                if st.form_submit_button("Solicitar código"):
                    try:
                        st.info(api.post("/auth/forgot-password", json={"username": fu})["mensaje"])
                    except api.ApiError as e:
                        api.show_error(e)
            with st.form("reset"):
                st.markdown("**2. Restablecer con el código recibido.**")
                tok = st.text_input("Código", type="password")
                npw = st.text_input("Nueva contraseña", type="password", help="≥10 caracteres, mayúscula, minúscula, dígito y símbolo")
                if st.form_submit_button("Restablecer"):
                    try:
                        st.success(api.post("/auth/reset-password", json={"token": tok, "new_password": npw})["mensaje"])
                    except api.ApiError as e:
                        api.show_error(e)
        st.caption("Uso exclusivo para apoyo a decisiones. Las alertas no reemplazan los avisos oficiales de SENAMHI, ANA o INDECI.")


def try_guest() -> bool:
    """Acceso directo por enlace: si la API tiene GUEST_ACCESS=1 abre una sesión de invitado (sólo lectura)."""
    if st.session_state.get("login_manual"):
        return False
    try:
        if not api.get("/auth/guest").get("habilitado"):
            return False
        r = api.post("/auth/guest")
    except api.ApiError:
        return False
    st.session_state.token, st.session_state.user, st.session_state.invitado = r["access_token"], r["user"], True
    return True


def show_image_modules() -> bool:
    """«Datos e imágenes» y «Explicabilidad de imágenes» están ocultos del menú salvo SHOW_IMAGE_MODULES=1.
    Sólo se ocultan en la interfaz: el código, la API y los datos de imágenes se conservan."""
    return os.environ.get("SHOW_IMAGE_MODULES", "0").strip().lower() in ("1", "true", "si", "sí")


def main() -> None:
    if "token" not in st.session_state and not try_guest():
        login_view()
        if st.session_state.get("login_manual") and st.button("← Volver al acceso de invitado"):
            st.session_state.clear()
            st.rerun()
        return
    user = st.session_state.user
    invitado = st.session_state.get("invitado", False)
    if user.get("must_change_password"):
        st.warning("Debe cambiar su contraseña antes de continuar.")
        perfil.render(force=True)
        return
    pages = {"General": [st.Page(dashboard.render, title="Dashboard", icon="📊", url_path="dashboard", default=True)]}
    images = show_image_modules() and api.can("imagenes:ver")
    if api.can("datos:ver") or api.can("eda:ver") or images:
        pages["Datos"] = []
        if api.can("datos:ver"):
            pages["Datos"].append(st.Page(datos.render, title="Gestión de datos", icon="🗂️", url_path="datos"))
        if images:
            pages["Datos"].append(st.Page(imagenes.render, title="Datos e imágenes", icon="🖼️", url_path="imagenes"))
            pages["Datos"].append(st.Page(explicabilidad_imagenes.render, title="Explicabilidad de imágenes", icon="🔬", url_path="explicabilidad-imagenes"))
        if api.can("eda:ver"):
            pages["Datos"].append(st.Page(eda.render, title="Análisis exploratorio", icon="🔎", url_path="eda"))
    ia = []
    if api.can("modelos:ver"):
        ia += [st.Page(entrenamiento.render, title="Entrenamiento", icon="🧠", url_path="entrenamiento"),
               st.Page(evaluacion.render, title="Evaluación y explicabilidad", icon="🧪", url_path="evaluacion")]
    if api.can("anidado:ver"):
        ia.append(st.Page(entrenamiento_anidado.render, title="Entrenamiento anidado 5×3", icon="🧮", url_path="anidado"))
    if api.can("protocolo:ver"):
        ia.append(st.Page(protocolo.render, title="Protocolo 70/15/15", icon="🧭", url_path="protocolo"))
    if api.can("prediccion:ver"):
        ia.append(st.Page(prediccion.render, title="Predicción", icon="🔮", url_path="prediccion"))
    if api.can("monitoreo:ver"):
        ia.append(st.Page(monitoreo.render, title="Monitoreo y MLOps", icon="📈", url_path="monitoreo"))
    if ia:
        pages["Inteligencia artificial"] = ia
    gest = []
    if api.can("reportes:ver"):
        gest.append(st.Page(reportes.render, title="Reportes", icon="📄", url_path="reportes"))
    if api.can("auditoria:ver"):
        gest.append(st.Page(auditoria.render, title="Bitácora y auditoría", icon="🛡️", url_path="auditoria"))
    if api.can("usuarios:ver"):
        gest.append(st.Page(usuarios.render, title="Usuarios y roles", icon="👥", url_path="usuarios"))
    if api.can("admin:ver"):
        gest.append(st.Page(admin.render, title="Administración", icon="⚙️", url_path="admin"))
    if not invitado:
        gest.append(st.Page(perfil.render, title="Mi perfil", icon="👤", url_path="perfil"))
    if gest:
        pages["Gestión"] = gest
    with st.sidebar:
        st.markdown(f"**{user['full_name']}**  \n{', '.join(user.get('role_names', []))}")
        if invitado:
            st.info("Modo invitado: sólo lectura.")
            if st.button("Iniciar sesión con mi cuenta", use_container_width=True):
                try:
                    api.post("/auth/logout")
                except api.ApiError:
                    pass
                st.session_state.clear()
                st.session_state.login_manual = True
                st.rerun()
        else:
            _sidebar_usuario()
    st.navigation(pages).run()


def _sidebar_usuario() -> None:
    try:
        notes = [n for n in api.get("/notifications") if not n["leida"]]
        if notes:
            with st.expander(f"🔔 {len(notes)} notificación(es)"):
                for n in notes[:8]:
                    st.markdown(f"**{n['titulo']}**  \n{n['mensaje']}")
                    if st.button("Marcar leída", key=f"nr{n['id']}"):
                        api.post(f"/notifications/{n['id']}/read")
                        st.rerun()
    except api.ApiError:
        pass
    if st.button("Cerrar sesión", use_container_width=True):
        try:
            api.post("/auth/logout")
        except api.ApiError:
            pass
        st.session_state.clear()
        st.session_state.login_manual = True
        st.rerun()


main()
