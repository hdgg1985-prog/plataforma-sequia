"""La vista «Sensibilidad a la fuente» se renderiza sin excepciones con los resúmenes reales (API simulada, sin red)
y queda oculta para el invitado."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FILES = {"distancia": ROOT / "artifacts" / "sensibilidad" / "resumen.json",
         "mismo_punto": ROOT / "artifacts" / "sensibilidad_pluviometros" / "resumen.json"}


def _page(root, payload, invitado):
    import sys
    sys.path.insert(0, root)
    import streamlit as st

    from frontend.components import api
    api.get = lambda path, **kw: payload
    st.session_state["token"], st.session_state["invitado"] = "x", invitado
    from frontend.views import sensibilidad_fuentes
    sensibilidad_fuentes.render()


@pytest.mark.parametrize("invitado", [False, True])
def test_vista_sensibilidad(invitado):
    from streamlit.testing.v1 import AppTest
    if not all(f.exists() for f in FILES.values()):
        pytest.skip("Sin resúmenes de sensibilidad generados")
    payload = {k: json.loads(f.read_text(encoding="utf-8")) for k, f in FILES.items()}
    at = AppTest.from_function(_page, args=(str(ROOT), payload, invitado), default_timeout=120)
    at.run()
    assert not at.exception, [e.message for e in at.exception]
    text = " ".join(m.value for m in at.markdown)
    if invitado:
        assert any("no está disponible para el acceso de invitado" in i.value for i in at.info) and not at.dataframe
    else:
        assert len(at.dataframe) >= 8 and "Pronóstico frente al SPI-3 observado por ANA" in text
