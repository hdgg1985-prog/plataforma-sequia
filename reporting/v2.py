"""Plantilla de reportes v2 (Fase 5): PDF, Word y Excel con figuras a 600 ppp reales, tablas explicadas,
procedencia visible y protección contra inyección de fórmulas. La plantilla v1 (reporting/builder.py) se conserva."""
from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass, field
from datetime import datetime

import pandas as pd

from ml.viz.figures import Figura

TEMPLATE_VERSION = "2.0"
DPI = 600
FIG_WIDTH_IN = 6.5          # ancho físico previsto en PDF/Word (A4 vertical con márgenes de 2 cm)
DANGEROUS = ("=", "+", "-", "@", "\t", "\r")


@dataclass
class TablaR:
    df: pd.DataFrame
    titulo: str
    descripcion: str
    unidad_analisis: str
    unidades: str
    alcance: str                    # periodo, dataset y filtros
    definiciones: str
    resultado: str
    interpretacion: str
    limite: str
    fuente: str

    @property
    def n(self) -> int:
        return int(len(self.df))


@dataclass
class FiguraR:
    fig: Figura
    alcance: str
    resultado: str
    interpretacion: str
    limite: str


@dataclass
class Seccion:
    titulo: str
    texto: list[str] = field(default_factory=list)
    tablas: list[TablaR] = field(default_factory=list)
    figuras: list[FiguraR] = field(default_factory=list)
    no_disponible: str | None = None


@dataclass
class Reporte:
    titulo: str
    tipo: str
    autor: str
    procedencia: str                # "Datos semilla SINTÉTICOS" | "Dataset público importado (…)" | "Otro: …"
    dataset: str
    dataset_sha256: str
    run_id: str
    filtros: dict
    version_app: str
    resumen: list[str]
    advertencias: list[str]
    secciones: list[Seccion]
    metodologia: list[tuple[str, str]]
    fecha: datetime = field(default_factory=datetime.now)
    pagina: str = "A4"
    orientacion: str = "vertical"

    def tabla_contenidos(self) -> list[str]:
        return [f"{i}. {s.titulo}" + (" (no disponible)" if s.no_disponible else "") for i, s in enumerate(self.secciones, 1)]


# --------------------------------------------------------------------------- figuras 600 ppp
_PNG_CACHE: dict[str, bytes] = {}


def figure_png_600(f: Figura, width_in: float = FIG_WIDTH_IN) -> bytes:
    """Renderiza a width_in·600 píxeles de ancho (600 ppp EFECTIVOS) e incrusta la densidad en el PNG."""
    from PIL import Image
    key = hashlib.sha256((f.fig.to_json() + f"|{width_in}").encode()).hexdigest()
    if key in _PNG_CACHE:
        return _PNG_CACHE[key]
    base_w = 1000
    h = int(f.fig.layout.height or 430)
    raw = f.fig.to_image(format="png", width=base_w, height=h, scale=width_in * DPI / base_w)
    im = Image.open(io.BytesIO(raw))
    buf = io.BytesIO()
    im.save(buf, format="PNG", dpi=(DPI, DPI), optimize=True)
    _PNG_CACHE[key] = buf.getvalue()
    return _PNG_CACHE[key]


def figure_svg(f: Figura) -> bytes:
    """Versión vectorial complementaria (sin DPI intrínseco)."""
    return f.fig.to_image(format="svg", width=1000, height=int(f.fig.layout.height or 430))


def png_info(png: bytes) -> dict:
    from PIL import Image
    im = Image.open(io.BytesIO(png))
    dpi = im.info.get("dpi", (None, None))
    return {"ancho_px": im.width, "alto_px": im.height, "dpi": [round(float(d)) if d else None for d in dpi],
            "ancho_pulgadas_a_600ppp": round(im.width / DPI, 2)}


# --------------------------------------------------------------------------- utilidades
def safe_cell(v):
    """Neutraliza inyección de fórmulas en Excel (texto que empieza con =, +, -, @, tab o CR)."""
    if isinstance(v, str) and v.startswith(DANGEROUS):
        return "'" + v
    return v


def _fmt(v) -> str:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return "—"
    if isinstance(v, float):
        return f"{v:.4g}" if abs(v) < 1e5 else f"{v:.3e}"
    return str(v)


def caption_table(t: TablaR, num: int, fecha: datetime) -> list[tuple[str, str]]:
    return [("Qué representa", t.descripcion), ("Unidad de análisis", t.unidad_analisis), ("Unidades", t.unidades), ("Alcance", t.alcance),
            ("Registros", str(t.n)), ("Definiciones", t.definiciones), ("Resultado", t.resultado), ("Interpretación", t.interpretacion),
            ("Límite", t.limite), ("Fuente", f"{t.fuente} · generado {fecha:%d/%m/%Y %H:%M}")]


def caption_figure(fr: FiguraR) -> list[tuple[str, str]]:
    return [("Alcance", fr.alcance), ("Resultado", fr.resultado), ("Interpretación", fr.interpretacion), ("Límite", fr.limite),
            ("Nota técnica", fr.fig.interpretacion), ("Fuente", fr.fig.fuente)]


def _filtros(r) -> str:
    parts = [f"{k}={', '.join(v) if isinstance(v, list) else v}" for k, v in r.filtros.items() if v not in (None, [], '')]
    return '; '.join(parts) or 'ninguno (todas las estaciones y fechas)'


def _esc(s: str) -> str:
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


# --------------------------------------------------------------------------- PDF
def render_pdf(r: Reporte) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_JUSTIFY
    from reportlab.lib.pagesizes import A4, LETTER, landscape, portrait
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    size = (A4 if r.pagina == "A4" else LETTER)
    size = landscape(size) if r.orientacion == "horizontal" else portrait(size)
    W = size[0] - 4 * cm
    buf = io.BytesIO()
    ss = getSampleStyleSheet()
    body = ParagraphStyle("b", parent=ss["BodyText"], alignment=TA_JUSTIFY, fontSize=9.5, leading=13)
    cap = ParagraphStyle("c", parent=body, fontSize=8.3, leading=10.5, textColor=colors.HexColor("#222222"))
    cell = ParagraphStyle("t", parent=body, fontSize=7.2, leading=8.6, alignment=0)
    warn = ParagraphStyle("w", parent=body, textColor=colors.HexColor("#8A1C1C"))

    def page(c, d):
        c.saveState()
        c.setFont("Helvetica", 7)
        c.drawString(2 * cm, 1.35 * cm, f"{r.titulo[:90]} · run_id {r.run_id[:8]}")
        c.drawString(2 * cm, 0.95 * cm, f"{r.procedencia[:95]} · no es alerta oficial (SENAMHI/ANA)")
        c.drawRightString(size[0] - 2 * cm, 0.95 * cm, f"Página {d.page}")
        c.restoreState()

    els = [Paragraph(_esc(r.titulo), ss["Title"]), Spacer(1, 6)]
    meta = [["Tipo de reporte", r.tipo], ["Fecha de generación", f"{r.fecha:%d/%m/%Y %H:%M}"], ["Responsable", r.autor],
            ["Procedencia de los datos", Paragraph(_esc(r.procedencia), cell)], ["Dataset", Paragraph(_esc(r.dataset), cell)],
            ["SHA-256 del dataset", Paragraph(_esc(r.dataset_sha256), cell)], ["run_id", r.run_id],
            ["Filtros", Paragraph(_esc(_filtros(r)), cell)],
            ["Versión app / plantilla", f"{r.version_app} / {TEMPLATE_VERSION}"]]
    mt = Table(meta, colWidths=[4.5 * cm, W - 4.5 * cm])
    mt.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.grey), ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#E8EEF4")),
                            ("FONTSIZE", (0, 0), (-1, -1), 8.5), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    els += [mt, Spacer(1, 10), Paragraph("Resumen ejecutivo", ss["Heading2"])]
    els += [Paragraph(_esc(t), body) for t in r.resumen]
    els += [Paragraph("Advertencias", ss["Heading2"])] + [Paragraph("⚠ " + _esc(w), warn) for w in r.advertencias]
    els += [Paragraph("Contenido", ss["Heading2"])] + [Paragraph(_esc(t), body) for t in r.tabla_contenidos()]
    els.append(PageBreak())
    nt = nf = 0
    for i, s in enumerate(r.secciones, 1):
        els.append(Paragraph(f"{i}. {_esc(s.titulo)}", ss["Heading2"]))
        if s.no_disponible:
            els.append(Paragraph(f"<b>No disponible.</b> {_esc(s.no_disponible)}", warn))
            continue
        els += [Paragraph(_esc(t), body) for t in s.texto]
        for t in s.tablas:
            nt += 1
            cols = list(t.df.columns)
            chunk = 9 if r.orientacion == "vertical" else 13
            parts = [cols[:1] + cols[j:j + chunk - 1] for j in range(1, max(2, len(cols)), chunk - 1)] if len(cols) > chunk else [cols]
            els.append(Paragraph(f"<b>Tabla {nt}.</b> {_esc(t.titulo)}" + (f" <i>(dividida en {len(parts)} partes por ancho)</i>" if len(parts) > 1 else ""), cap))
            for part in parts:
                df = t.df[part]
                data = [[Paragraph(f"<b>{_esc(c)}</b>", cell) for c in df.columns]] + [[Paragraph(_esc(_fmt(v)), cell) for v in row]
                                                                                       for row in df.itertuples(index=False)]
                tb = Table(data, colWidths=[W / len(df.columns)] * len(df.columns), repeatRows=1)
                tb.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.3, colors.grey), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#D9E2EC")),
                                        ("VALIGN", (0, 0), (-1, -1), "TOP")]))
                els += [tb, Spacer(1, 4)]
            els += [Paragraph(f"<b>{k}:</b> {_esc(v)}", cap) for k, v in caption_table(t, nt, r.fecha)] + [Spacer(1, 10)]
        for fr in s.figuras:
            nf += 1
            png = figure_png_600(fr.fig)
            info = png_info(png)
            w = min(W, FIG_WIDTH_IN * 72)                        # 6,5 in en puntos → la imagen conserva 600 ppp efectivos
            h = w * info["alto_px"] / info["ancho_px"]
            els.append(KeepTogether([Image(io.BytesIO(png), width=w, height=h),
                                     Paragraph(f"<b>Figura {nf}.</b> {_esc(fr.fig.titulo)}", cap)]))
            els += [Paragraph(f"<b>{k}:</b> {_esc(v)}", cap) for k, v in caption_figure(fr)] + [Spacer(1, 10)]
    els += [Paragraph("Metodología y procedencia", ss["Heading2"])] + [Paragraph(f"<b>{_esc(k)}:</b> {_esc(v)}", body) for k, v in r.metodologia]
    SimpleDocTemplate(buf, pagesize=size, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=2 * cm, bottomMargin=2 * cm,
                      title=r.titulo, author=r.autor, subject=f"run_id {r.run_id}; dataset {r.dataset_sha256}").build(els, onFirstPage=page, onLaterPages=page)
    return buf.getvalue()


# --------------------------------------------------------------------------- Word
def _docx_field(paragraph, instr: str):
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    run = paragraph.add_run()
    for tag, text in (("begin", None), (None, instr), ("end", None)):
        if tag:
            e = OxmlElement("w:fldChar")
            e.set(qn("w:fldCharType"), tag)
        else:
            e = OxmlElement("w:instrText")
            e.set(qn("xml:space"), "preserve")
            e.text = text
        run._r.append(e)


def render_docx(r: Reporte) -> bytes:
    from docx import Document
    from docx.enum.section import WD_ORIENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Cm, Inches, Pt
    d = Document()
    st = d.styles["Normal"]
    st.font.name, st.font.size = "Calibri", Pt(10)
    sec = d.sections[0]
    if r.orientacion == "horizontal":
        sec.orientation = WD_ORIENT.LANDSCAPE
        sec.page_width, sec.page_height = sec.page_height, sec.page_width
    sec.left_margin = sec.right_margin = Cm(2)
    hp = sec.header.paragraphs[0]
    hp.text = f"{r.titulo} · {r.procedencia}"
    hp.runs[0].font.size = Pt(8)
    fp = sec.footer.paragraphs[0]
    fp.add_run("No es alerta oficial (SENAMHI/ANA) · Página ").font.size = Pt(8)
    _docx_field(fp, "PAGE")
    d.core_properties.title, d.core_properties.author = r.titulo, r.autor
    d.core_properties.subject, d.core_properties.keywords = f"run_id {r.run_id}", f"dataset {r.dataset_sha256}; plantilla {TEMPLATE_VERSION}"
    d.add_heading(r.titulo, 0)
    meta = d.add_table(rows=0, cols=2)
    meta.style = "Light Grid Accent 1"
    for k, v in (("Tipo de reporte", r.tipo), ("Fecha de generación", f"{r.fecha:%d/%m/%Y %H:%M}"), ("Responsable", r.autor),
                 ("Procedencia de los datos", r.procedencia), ("Dataset", r.dataset), ("SHA-256 del dataset", r.dataset_sha256), ("run_id", r.run_id),
                 ("Filtros", _filtros(r)), ("Versión app / plantilla", f"{r.version_app} / {TEMPLATE_VERSION}")):
        c = meta.add_row().cells
        c[0].text, c[1].text = k, str(v)
    d.add_heading("Resumen ejecutivo", 1)
    for t in r.resumen:
        d.add_paragraph(t).alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    d.add_heading("Advertencias", 1)
    for w in r.advertencias:
        d.add_paragraph(w, style="List Bullet")
    d.add_heading("Contenido", 1)
    for t in r.tabla_contenidos():
        d.add_paragraph(t)
    nt = nf = 0
    for i, s in enumerate(r.secciones, 1):
        h = d.add_heading(f"{i}. {s.titulo}", 1)
        h.paragraph_format.keep_with_next = True
        if s.no_disponible:
            p = d.add_paragraph()
            p.add_run("No disponible. ").bold = True
            p.add_run(s.no_disponible)
            continue
        for t in s.texto:
            d.add_paragraph(t).alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        for t in s.tablas:
            nt += 1
            cp = d.add_paragraph(style="Caption")
            cp.add_run(f"Tabla {nt}. {t.titulo}")
            cp.paragraph_format.keep_with_next = True
            tb = d.add_table(rows=1, cols=len(t.df.columns))
            tb.style = "Light Grid Accent 1"
            hdr = tb.rows[0]
            trPr = hdr._tr.get_or_add_trPr()
            el = OxmlElement("w:tblHeader")
            el.set(qn("w:val"), "true")
            trPr.append(el)                                   # encabezado repetido en cada página
            for j, c in enumerate(t.df.columns):
                hdr.cells[j].text = str(c)
            for row in t.df.itertuples(index=False):
                cells = tb.add_row().cells
                for j, v in enumerate(row):
                    cells[j].text = _fmt(v)
            for k, v in caption_table(t, nt, r.fecha):
                p = d.add_paragraph()
                p.add_run(f"{k}: ").bold = True
                p.add_run(v).font.size = Pt(8.5)
        for fr in s.figuras:
            nf += 1
            pic = d.add_paragraph()
            pic.paragraph_format.keep_with_next = True
            pic.add_run().add_picture(io.BytesIO(figure_png_600(fr.fig)), width=Inches(FIG_WIDTH_IN))
            cp = d.add_paragraph(style="Caption")
            cp.add_run(f"Figura {nf}. {fr.fig.titulo}")
            for k, v in caption_figure(fr):
                p = d.add_paragraph()
                p.add_run(f"{k}: ").bold = True
                p.add_run(v).font.size = Pt(8.5)
    d.add_heading("Metodología y procedencia", 1)
    for k, v in r.metodologia:
        p = d.add_paragraph()
        p.add_run(f"{k}: ").bold = True
        p.add_run(v)
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


# --------------------------------------------------------------------------- Excel
def _sheet_name(base: str, used: set[str]) -> str:
    name = "".join(ch for ch in base if ch not in '[]:*?/\\').strip()[:31] or "Hoja"      # límite de Excel: 31 caracteres
    out, k = name, 2
    while out in used:
        out = f"{name[:27]}_{k}"
        k += 1
    used.add(out)
    return out


def render_xlsx(r: Reporte) -> bytes:
    from openpyxl import Workbook
    from openpyxl.drawing.image import Image as XLImage
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    wb = Workbook()
    used: set[str] = set()
    ws = wb.active
    ws.title = _sheet_name("Resumen", used)
    rows = [("Título", r.titulo), ("Tipo", r.tipo), ("Fecha de generación", f"{r.fecha:%d/%m/%Y %H:%M}"), ("Responsable", r.autor),
            ("Procedencia", r.procedencia), ("Dataset", r.dataset), ("SHA-256", r.dataset_sha256), ("run_id", r.run_id),
            ("Filtros", _filtros(r)), ("Plantilla", TEMPLATE_VERSION)]
    for i, (k, v) in enumerate(rows, 1):
        ws.cell(row=i, column=1, value=k).font = Font(bold=True)
        ws.cell(row=i, column=2, value=safe_cell(str(v))).alignment = Alignment(wrap_text=True)
    rr = len(rows) + 2
    ws.cell(row=rr, column=1, value="Resumen ejecutivo").font = Font(bold=True, size=12)
    for t in r.resumen:
        rr += 1
        ws.cell(row=rr, column=2, value=safe_cell(t)).alignment = Alignment(wrap_text=True)
    rr += 2
    ws.cell(row=rr, column=1, value="Contenido").font = Font(bold=True, size=12)
    for t in r.tabla_contenidos():
        rr += 1
        ws.cell(row=rr, column=2, value=safe_cell(t))
    ws.column_dimensions["A"].width, ws.column_dimensions["B"].width = 24, 110
    nt = 0
    figs = []
    for s in r.secciones:
        figs += s.figuras
        for t in s.tablas:
            nt += 1
            wt = wb.create_sheet(_sheet_name(f"T{nt} {t.titulo}", used))
            head = [f"Tabla {nt}. {t.titulo}", f"Generado {r.fecha:%d/%m/%Y %H:%M} · fuente: {t.fuente}",
                    f"Dataset: {r.dataset} · SHA-256 {r.dataset_sha256} · run_id {r.run_id}",
                    f"Resultado: {t.resultado} | Interpretación: {t.interpretacion} | Límite: {t.limite}",
                    f"Unidad de análisis: {t.unidad_analisis} · unidades: {t.unidades} · alcance: {t.alcance} · definiciones: {t.definiciones}"]
            for i, h in enumerate(head, 1):
                c = wt.cell(row=i, column=1, value=safe_cell(h))
                c.font = Font(bold=(i == 1), size=12 if i == 1 else 9)
            hr = len(head) + 2
            for j, col in enumerate(t.df.columns, 1):
                c = wt.cell(row=hr, column=j, value=safe_cell(str(col)))
                c.font, c.fill = Font(bold=True, color="FFFFFF"), PatternFill("solid", fgColor="1F4E79")
                wt.column_dimensions[get_column_letter(j)].width = max(12, min(45, len(str(col)) + 4))
            for i, row in enumerate(t.df.itertuples(index=False), hr + 1):
                for j, v in enumerate(row, 1):
                    if isinstance(v, float) and pd.isna(v):
                        v = None
                    c = wt.cell(row=i, column=j, value=safe_cell(v if isinstance(v, (int, float)) or v is None else str(v)))
                    if isinstance(v, float):
                        c.number_format = "0.0000"
                    elif v is None:
                        c.value = "no disponible"
            wt.freeze_panes = wt.cell(row=hr + 1, column=1)
            wt.auto_filter.ref = f"A{hr}:{get_column_letter(max(1, len(t.df.columns)))}{hr + max(1, len(t.df))}"
    if figs:
        wf = wb.create_sheet(_sheet_name("Figuras", used))
        wf.cell(row=1, column=1, value="Figuras a 600 ppp efectivos (ancho previsto 6,5 in); Excel puede reescalarlas en pantalla.").font = Font(bold=True)
        row = 3
        for k, fr in enumerate(figs, 1):
            png = figure_png_600(fr.fig)
            info = png_info(png)
            wf.cell(row=row, column=1, value=safe_cell(f"Figura {k}. {fr.fig.titulo} ({info['ancho_px']}×{info['alto_px']} px, {info['dpi'][0]} ppp)")).font = Font(bold=True)
            img = XLImage(io.BytesIO(png))
            img.width, img.height = 780, int(780 * info["alto_px"] / info["ancho_px"])
            wf.add_image(img, f"A{row + 1}")
            row += img.height // 20 + 2
            for kk, v in caption_figure(fr):
                wf.cell(row=row, column=1, value=safe_cell(f"{kk}: {v}")).alignment = Alignment(wrap_text=True)
                row += 1
            row += 2
        wf.column_dimensions["A"].width = 160
    wm = wb.create_sheet(_sheet_name("Metadatos y metodología", used))
    for i, (k, v) in enumerate(r.metodologia, 1):
        wm.cell(row=i, column=1, value=safe_cell(k)).font = Font(bold=True)
        wm.cell(row=i, column=2, value=safe_cell(str(v))).alignment = Alignment(wrap_text=True)
    wm.column_dimensions["A"].width, wm.column_dimensions["B"].width = 34, 120
    wa = wb.create_sheet(_sheet_name("Fuentes, límites, advertencias", used))
    wa.cell(row=1, column=1, value="Procedencia").font = Font(bold=True)
    wa.cell(row=1, column=2, value=safe_cell(r.procedencia))
    for i, w in enumerate(r.advertencias, 3):
        wa.cell(row=i, column=1, value="Advertencia").font = Font(bold=True)
        wa.cell(row=i, column=2, value=safe_cell(w)).alignment = Alignment(wrap_text=True)
    for s in r.secciones:
        if s.no_disponible:
            n = wa.max_row + 1
            wa.cell(row=n, column=1, value="No disponible").font = Font(bold=True)
            wa.cell(row=n, column=2, value=safe_cell(f"{s.titulo}: {s.no_disponible}")).alignment = Alignment(wrap_text=True)
    wa.column_dimensions["A"].width, wa.column_dimensions["B"].width = 18, 130
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


RENDERERS = {"pdf": render_pdf, "docx": render_docx, "xlsx": render_xlsx}
