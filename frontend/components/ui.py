"""Componentes de presentación: figuras y tablas numeradas con interpretación y descarga."""
from __future__ import annotations

import io
import re

import pandas as pd
import streamlit as st

from ml.viz.figures import Figura
from reporting.builder import Tabla, table_xlsx

PLOT_CONFIG = {"displaylogo": False, "toImageButtonOptions": {"format": "png", "scale": 3, "filename": "figura"}}


def _counter(kind: str) -> int:
    key = f"_n_{kind}_{st.session_state.get('_page', '')}"
    st.session_state[key] = st.session_state.get(key, 0) + 1
    return st.session_state[key]


def reset_counters(page: str) -> None:
    st.session_state["_page"] = page
    for k in [k for k in st.session_state if k.startswith(f"_n_fig_{page}") or k.startswith(f"_n_tab_{page}")]:
        st.session_state[k] = 0


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower())[:40]


def figura(f: Figura, key: str, on_export=None) -> None:
    """``on_export(nombre, formato)``: callback opcional (p. ej., registrar la descarga en la bitácora)."""
    n = _counter("fig")
    st.plotly_chart(f.fig, use_container_width=True, config=PLOT_CONFIG, key=f"plot_{key}")
    st.markdown(f"**Figura {n}.** {f.titulo}. *Fuente: {f.fuente}.*")
    st.caption(f"**Interpretación:** {f.interpretacion}")
    c0, c1, c2, c3 = st.columns([1.3, 1, 1, 1])
    name = f"figura_{n}_{_slug(f.titulo)}"
    cb = (lambda fmt: dict(on_click=on_export, args=(name, fmt))) if on_export else (lambda fmt: {})
    c3.download_button("⬇ HTML interactivo", f.fig.to_html(include_plotlyjs="cdn"), f"{name}.html", "text/html", key=f"html_{key}", **cb("html"))
    # La exportación estática (Kaleido) se genera bajo demanda para no ralentizar la página
    if c0.toggle("Preparar PNG/SVG", key=f"prep_{key}", help="Genera la figura en alta resolución (PNG 600 ppp y SVG vectorial)"):
        try:
            c1.download_button("⬇ PNG (600 ppp)", _png(f, key), f"{name}.png", "image/png", key=f"png_{key}", **cb("png"))
            c2.download_button("⬇ SVG vectorial", _svg(f, key), f"{name}.svg", "image/svg+xml", key=f"svg_{key}", **cb("svg"))
        except Exception:  # noqa: BLE001 – Kaleido/Chrome no disponible
            c1.caption("Exportación estática no disponible; use el ícono de cámara del gráfico.")
    st.divider()


@st.cache_data(show_spinner=False, max_entries=200)
def _png_cached(fig_json: str) -> bytes:
    import plotly.io as pio
    fig = pio.from_json(fig_json)
    # 1000 px × escala 6 = 6000 px ≈ 600 ppp a 10 pulgadas de ancho (calidad de publicación)
    png = fig.to_image(format="png", width=1000, height=int(fig.layout.height or 430), scale=6)
    try:
        from PIL import Image
        im = Image.open(io.BytesIO(png))
        buf = io.BytesIO()
        im.save(buf, format="PNG", dpi=(600, 600))   # incrusta la resolución en los metadatos
        return buf.getvalue()
    except Exception:  # noqa: BLE001
        return png


@st.cache_data(show_spinner=False, max_entries=200)
def _svg_cached(fig_json: str) -> bytes:
    import plotly.io as pio
    fig = pio.from_json(fig_json)
    return fig.to_image(format="svg", width=1000, height=int(fig.layout.height or 430))


def _png(f: Figura, key: str) -> bytes:
    return _png_cached(f.fig.to_json())


def _svg(f: Figura, key: str) -> bytes:
    return _svg_cached(f.fig.to_json())


def tabla(t: Tabla, key: str, height: int | None = None, on_export=None) -> None:
    n = _counter("tab")
    st.markdown(f"**Tabla {n}.** {t.titulo} *(unidades: {t.unidades})*")
    kw = {"height": height} if height else {}
    st.dataframe(t.df, use_container_width=True, hide_index=True, **kw)
    st.caption(f"**Fuente:** {t.fuente}")
    st.caption(f"**Interpretación:** {t.interpretacion}")
    if t.observaciones:
        st.caption(f"**Observaciones:** {t.observaciones}")
    if t.limitaciones:
        st.caption(f"**Limitaciones:** {t.limitaciones}")
    name = f"tabla_{n}_{_slug(t.titulo)}"
    extra = dict(on_click=on_export, args=(name, "xlsx")) if on_export else {}
    st.download_button("⬇ Exportar a Excel", table_xlsx(t, n), f"{name}.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key=f"xlsx_{key}", **extra)
    st.divider()


def kpi(col, label: str, value, help_: str | None = None, delta=None) -> None:
    col.metric(label, value if value is not None else "—", delta=delta, help=help_)


def header(title: str, subtitle: str, help_: str | None = None) -> None:
    st.title(title)
    st.caption(subtitle)
    if help_:
        with st.expander("ℹ️ Ayuda de esta sección"):
            st.markdown(help_)


def df_records(rows) -> pd.DataFrame:
    return pd.DataFrame(rows) if rows else pd.DataFrame()


def to_excel_bytes(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    df.to_excel(buf, index=False)
    return buf.getvalue()
