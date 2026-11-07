"""Pruebas funcionales del frontend Streamlit (AppTest): cada vista se ejecuta con una sesión real
contra la API en ejecución y no debe lanzar excepciones. Requiere la API en http://127.0.0.1:8000
(scripts/iniciar.ps1); si no responde, se omiten.

Credenciales: usuario de pruebas indicado en las variables UI_TEST_USER / UI_TEST_PASSWORD o en
secrets/usuario_prueba_ui.txt (archivo local no versionado)."""
from __future__ import annotations

import os
from pathlib import Path

import pytest
import requests

ROOT = Path(__file__).resolve().parents[1]
API = os.environ.get("API_URL", "http://127.0.0.1:8000") + "/api/v1"
VIEWS = ["dashboard", "datos", "imagenes", "eda", "entrenamiento", "evaluacion", "prediccion", "monitoreo", "reportes",
         "auditoria", "usuarios", "admin", "perfil"]


def _creds():
    if os.environ.get("UI_TEST_USER"):
        return os.environ["UI_TEST_USER"], os.environ["UI_TEST_PASSWORD"]
    f = ROOT / "secrets" / "usuario_prueba_ui.txt"
    if not f.exists():
        return None
    u, p = f.read_text(encoding="utf-8").splitlines()[0].split("\t")
    return u, p


@pytest.fixture(scope="module")
def session():
    creds = _creds()
    try:
        requests.get(API + "/health", timeout=3)
    except requests.RequestException:
        pytest.skip("API no disponible en " + API)
    if creds is None:
        pytest.skip("Sin credenciales de prueba de interfaz")
    r = requests.post(API + "/auth/login", json={"username": creds[0], "password": creds[1]}, timeout=30)
    assert r.status_code == 200, r.text
    return r.json()


def _page(name, root):
    # AppTest ejecuta el código fuente de esta función de forma aislada: importaciones locales
    import importlib
    import sys
    sys.path.insert(0, root)
    importlib.import_module(f"frontend.views.{name}").render()


@pytest.mark.parametrize("view", VIEWS)
def test_view_renders_without_exceptions(session, view):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_function(_page, args=(view, str(ROOT)), default_timeout=300)
    at.session_state["token"] = session["access_token"]
    at.session_state["user"] = session["user"]
    at.run()
    assert not at.exception, f"{view}: {[e.message for e in at.exception]}"
    assert at.title, f"{view}: la vista no mostró título"
