"""Figuras del módulo «Datos e imágenes» (Plotly), cada una con su nota interpretativa de 7 elementos."""
from __future__ import annotations

import plotly.graph_objects as go

from ml.images.stats import nota
from ml.viz.figures import OKABE_ITO, Figura, _layout


def _txt(n: dict) -> str:
    return n["interpretacion"] + " Limitación: " + n["limitaciones"]


def bars(counts: dict, title: str, xlab: str, unit_desc: str, fuente: str, relevance: str) -> Figura:
    keys = list(counts)
    vals = [counts[k] for k in keys]
    fig = go.Figure(go.Bar(x=[str(k) for k in keys], y=vals, marker_color=OKABE_ITO[0], text=vals, textposition="outside"))
    _layout(fig, title, xlab, "Imágenes (n)")
    total = sum(vals)
    top = max(counts, key=counts.get) if counts else "—"
    n = nota(f"número de imágenes por {unit_desc}.", "imagen (archivo)", f"{total} imágenes en {len(keys)} categoría(s)", "conteo",
             f"La categoría más frecuente es «{top}» ({counts.get(top, 0)} imágenes, {counts.get(top, 0) / total * 100:.0f} %)." if total else "Sin datos.",
             "Los conteos dependen de los metadatos declarados; las categorías «sin …» agrupan valores no proporcionados.", relevance)
    return Figura(fig, title, _txt(n), fuente)


def dims_scatter(rows: list[dict], fuente: str) -> Figura:
    fig = go.Figure()
    fmts = sorted({r["fmt"] for r in rows})
    for i, f in enumerate(fmts):
        sub = [r for r in rows if r["fmt"] == f]
        fig.add_trace(go.Scatter(x=[r["width"] for r in sub], y=[r["height"] for r in sub], mode="markers", name=f,
                                 marker=dict(size=[max(6, min(30, 6 + r["tamano_mb"] * 2)) for r in sub], color=OKABE_ITO[i % 10],
                                             line=dict(width=0.5, color="black")),
                                 text=[f"{r['original_name']} – {r['tamano_mb']:.2f} MB" for r in sub], hovertemplate="%{text}<br>%{x}×%{y} px"))
    _layout(fig, "Dimensiones de las imágenes (tamaño del marcador ∝ tamaño de archivo)", "Ancho (px)", "Alto (px)")
    n = nota("ancho y alto de cada imagen; el tamaño del marcador refleja el peso del archivo.", "imagen (archivo)", f"{len(rows)} imágenes",
             "valores individuales (sin agregación)",
             "Puntos dispersos indican dimensiones heterogéneas que requerirían remuestreo documentado antes de un análisis conjunto.",
             "El tamaño en píxeles no es resolución espacial; la compresión influye en el peso del archivo.",
             "Ayuda a estimar costos de almacenamiento y procesamiento.")
    return Figura(fig, "Dimensiones de las imágenes", _txt(n), fuente)


def missing_heatmap(mapa: dict, fuente: str) -> Figura:
    fig = go.Figure(go.Heatmap(z=mapa["matriz"], x=[n[:28] for n in mapa["imagenes"]], y=mapa["campos"], colorscale=[[0, "#f0f0f0"], [1, OKABE_ITO[2]]],
                               zmin=0, zmax=1, showscale=False, hovertemplate="%{y} · %{x}: %{z}<extra></extra>"))
    _layout(fig, "Disponibilidad de metadatos por imagen (verde = proporcionado)", "Imagen", "Campo", height=max(380, 26 * len(mapa["campos"]) + 120))
    fig.update_xaxes(showticklabels=len(mapa["imagenes"]) <= 40)
    tot = sum(sum(r) for r in mapa["matriz"])
    cells = sum(len(r) for r in mapa["matriz"]) or 1
    n = nota("si cada imagen tiene o no cada metadato.", "imagen × campo de metadato", f"{len(mapa['imagenes'])} imágenes × {len(mapa['campos'])} campos",
             "presencia/ausencia (0/1)", f"El {tot / cells * 100:.0f} % de las celdas tiene valor; las filas grises señalan campos a completar.",
             "Un valor presente no garantiza que sea correcto: sólo indica que fue declarado.", "Prioriza qué metadatos completar antes de activar el dataset.")
    return Figura(fig, "Disponibilidad de metadatos", _txt(n), fuente)


def band_histogram(h: dict, fuente: str, n_sample: int, seed: int) -> Figura:
    edges = h["bordes"]
    centers = [(edges[i] + edges[i + 1]) / 2 for i in range(len(edges) - 1)]
    fig = go.Figure(go.Bar(x=centers, y=h["conteos"], marker_color=OKABE_ITO[(h["banda"] - 1) % 10], width=(edges[1] - edges[0]) * 0.95))
    title = f"Histograma de la banda {h['banda']} – {h['perfil']}"
    _layout(fig, title, "Valor digital (sin calibrar)", "Píxeles muestreados (n)")
    tot = sum(h["conteos"])
    mode_bin = centers[h["conteos"].index(max(h["conteos"]))] if tot else 0
    n = nota(f"distribución de los valores digitales de la banda {h['banda']} en las imágenes con el mismo perfil radiométrico.",
             "píxel muestreado", f"{tot:,} píxeles de {h['n_imagenes']} imagen(es); hasta {n_sample:,} por imagen (semilla {seed})".replace(",", " "),
             "histograma de 64 intervalos", f"El intervalo más frecuente está alrededor de {mode_bin:.1f}.",
             "Valores digitales sin calibración: no son reflectancia ni miden precipitación, caudal o disponibilidad hídrica; los píxeles vecinos no son independientes.",
             "Permite detectar saturación (acumulación en los extremos) o imágenes vacías antes de cualquier análisis.")
    return Figura(fig, title, _txt(n), fuente)


def coverage_map(ext: list[dict], fuente: str) -> Figura | None:
    """Extensiones en coordenadas geográficas (sólo EPSG:4326); otros CRS se informan en la tabla sin reproyectar."""
    geo = [e for e in ext if e["crs"] and ("4326" in e["crs"] or "WGS 84" in e["crs"].upper())]
    if not geo:
        return None
    fig = go.Figure()
    for i, e in enumerate(geo):
        x0, y0, x1, y1 = e["bounds"]
        fig.add_trace(go.Scattergeo(lon=[x0, x1, x1, x0, x0], lat=[y0, y0, y1, y1, y0], mode="lines", name=e["nombre"][:24],
                                    line=dict(width=2, color=OKABE_ITO[i % 10])))
    fig.update_geos(fitbounds="locations", showcountries=True, showcoastlines=True, showland=True, landcolor="#f2efe9")
    _layout(fig, "Extensión de las imágenes georreferenciadas (EPSG:4326)", "Longitud (°)", "Latitud (°)", height=460)
    n = nota("el rectángulo envolvente de cada imagen en coordenadas geográficas.", "imagen georreferenciada", f"{len(geo)} imágenes en EPSG:4326",
             "envolvente (bounding box)", "Muestra qué zonas cubre el dataset.",
             "Sólo se dibujan imágenes en EPSG:4326 (sin reproyección); la exactitud depende de la georreferenciación de la fuente.",
             "Permite verificar si las imágenes cubren las cuencas de interés.")
    return Figura(fig, "Cobertura geográfica", _txt(n), fuente)
