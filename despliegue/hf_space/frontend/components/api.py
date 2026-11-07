"""Cliente HTTP de la API REST (el frontend no accede directamente a la base de datos)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import requests
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from backend.core.config import _load_dotenv  # noqa: E402

_load_dotenv(ROOT / ".env")
API = os.environ.get("API_URL", "http://127.0.0.1:8000").rstrip("/") + "/api/v1"


class ApiError(Exception):
    def __init__(self, status: int, detail):
        self.status, self.detail = status, detail
        super().__init__(f"{status}: {detail}")


def _headers() -> dict:
    tok = st.session_state.get("token")
    return {"Authorization": f"Bearer {tok}"} if tok else {}


def call(method: str, path: str, *, json=None, params=None, files=None, data=None, raw: bool = False, timeout: int = 300):
    try:
        r = requests.request(method, API + path, json=json, params=params, files=files, data=data, headers=_headers(), timeout=timeout)
    except requests.RequestException as e:
        raise ApiError(0, f"No se pudo conectar con la API ({API}): {e.__class__.__name__}") from e
    if r.status_code == 401 and path != "/auth/login":
        st.session_state.clear()
        raise ApiError(401, "Sesión expirada o inválida: vuelva a iniciar sesión")
    if r.status_code >= 400:
        try:
            detail = r.json().get("detail")
        except ValueError:
            detail = r.text[:300]
        raise ApiError(r.status_code, detail)
    return r.content if raw else (r.json() if r.content else None)


def get(path, **kw):
    return call("GET", path, **kw)


def post(path, **kw):
    return call("POST", path, **kw)


def put(path, **kw):
    return call("PUT", path, **kw)


def delete(path, **kw):
    return call("DELETE", path, **kw)


def show_error(e: ApiError) -> None:
    d = e.detail
    if isinstance(d, dict):
        st.error(d.get("mensaje", "Error"))
        for err in d.get("errores", []):
            st.caption(f"• {err if isinstance(err, str) else err.get('campo', '') + ': ' + err.get('mensaje', '')}")
        for w in d.get("advertencias", []):
            st.caption(f"⚠ {w}")
    else:
        st.error(f"{d}" if e.status else str(d))


def can(perm: str) -> bool:
    return perm in (st.session_state.get("user") or {}).get("permissions", [])
