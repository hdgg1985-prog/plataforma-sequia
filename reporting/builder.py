"""Modelo de documento y renderizadores PDF (ReportLab), Word (python-docx) y Excel (openpyxl).

Cada reporte incluye: título, fecha, responsable, fuente de datos, versión y
conclusiones; cada tabla, número, título, unidades, fuente e interpretación; cada
figura, número, título, fuente e interpretación al pie."""
from __future__ import annotations

import io
from dataclasses import dataclass, field
from datetime import datetime

import pandas as pd

from ml.viz.figures import Figura


@dataclass
class Tabla:
    df: pd.DataFrame
    titulo: str
    unidades: str
    fuente: str
    interpretacion: str
    observaciones: str = ""
    limitaciones: str = ""


@dataclass
class Documento:
    titulo: str
    tipo: str
    autor: str
    fuente_datos: str
    version: str
    fecha: datetime = field(default_factory=datetime.now)
    bloques: list = field(default_factory=list)  # ("h1"|"h2"|"p", texto) | Tabla | Figura
    conclusiones: list[str] = field(default_factory=list)

    def h(self, text: str, level: int = 1):
        self.bloques.append((f"h{level}", text))

    def p(self, text: str):
        self.bloques.append(("p", text))

    def tabla(self, t: Tabla):
        self.bloques.append(t)

    def figura(self, f: Figura):
        self.bloques.append(f)


def fig_png(f: Figura, scale: float = 3.0) -> bytes:
    """PNG de alta resolución (≈300 ppp a 15 cm de ancho)."""
    return f.fig.to_image(format="png", width=1000, height=int(f.fig.layout.height or 430), scale=scale)


def fig_svg(f: Figura) -> bytes:
    return f.fig.to_image(format="svg", width=1000, height=int(f.fig.layout.height or 430))


def _fmt(v):
    if isinstance(v, float):
        return f"{v:.4g}" if abs(v) < 1e5 else f"{v:.3e}"
    return "" if v is None else str(v)


def table_xlsx(t: Tabla, numero: int = 1) -> bytes:
    """Exporta una tabla individual a Excel con sus metadatos."""
    from openpyxl import Workbook
    from openpyxl.styles import Font
    wb = Workbook()
    ws = wb.active
    ws.title = f"Tabla {numero}"[:31]
    _write_table(ws, t, numero, 1)
    ws.cell(row=1, column=1).font = Font(bold=True, size=12)
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def _write_table(ws, t: Tabla, numero: int, start_row: int) -> int:
    from openpyxl.styles import Alignment, Font, PatternFill
    r = start_row
    ws.cell(row=r, column=1, value=f"Tabla {numero}. {t.titulo}").font = Font(bold=True)
    r += 1
    ws.cell(row=r, column=1, value=f"Unidades: {t.unidades}")
    r += 1
    for j, c in enumerate(t.df.columns, 1):
        cell = ws.cell(row=r, column=j, value=str(c))
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="1F4E79")
        ws.column_dimensions[cell.column_letter].width = max(12, min(40, len(str(c)) + 4))
    for row in t.df.itertuples(index=False):
        r += 1
        for j, v in enumerate(row, 1):
            ws.cell(row=r, column=j, value=(None if (isinstance(v, float) and pd.isna(v)) else (v if isinstance(v, (int, float)) else str(v))))
    r += 2
    for label, text in (("Fuente", t.fuente), ("Interpretación", t.interpretacion), ("Observaciones", t.observaciones),
                        ("Limitaciones", t.limitaciones)):
        if text:
            c = ws.cell(row=r, column=1, value=f"{label}: {text}")
            c.alignment = Alignment(wrap_text=True, vertical="top")
            ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=max(4, len(t.df.columns)))
            ws.row_dimensions[r].height = max(30, 15 * (len(text) // 90 + 1))
            r += 1
    return r + 1


# ------------------------------------------------------------------ PDF
def render_pdf(doc: Documento) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_JUSTIFY
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    buf = io.BytesIO()
    ss = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=ss["BodyText"], alignment=TA_JUSTIFY, fontSize=9.5, leading=13)
    cap = ParagraphStyle("cap", parent=body, fontSize=8.5, leading=11, textColor=colors.HexColor("#333333"))
    cell = ParagraphStyle("cell", parent=body, fontSize=7, leading=8.5, alignment=0)

    def footer(c, d):
        c.saveState()
        c.setFont("Helvetica", 7.5)
        c.drawString(2 * cm, 1.2 * cm, f"{doc.titulo} · v{doc.version} · {doc.fecha:%d/%m/%Y %H:%M}")
        c.drawRightString(19 * cm, 1.2 * cm, f"Página {d.page}")
        c.restoreState()

    pdf = SimpleDocTemplate(buf, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=2 * cm, bottomMargin=2 * cm,
                            title=doc.titulo, author=doc.autor)
    els = [Paragraph(doc.titulo, ss["Title"]), Spacer(1, 6)]
    meta = [["Tipo de reporte", doc.tipo], ["Fecha de emisión", f"{doc.fecha:%d/%m/%Y %H:%M}"], ["Responsable", doc.autor],
            ["Fuente de datos", Paragraph(doc.fuente_datos, cell)], ["Versión", doc.version]]
    mt = Table(meta, colWidths=[4 * cm, 13 * cm])
    mt.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.grey), ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#E8EEF4")),
                            ("FONTSIZE", (0, 0), (-1, -1), 8.5), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    els += [mt, Spacer(1, 12)]
    nt = nf = 0
    for b in doc.bloques:
        if isinstance(b, tuple):
            kind, text = b
            style = {"h1": ss["Heading2"], "h2": ss["Heading3"]}.get(kind, body)
            els.append(Paragraph(text, style))
        elif isinstance(b, Tabla):
            nt += 1
            els.append(Paragraph(f"<b>Tabla {nt}.</b> {b.titulo} <i>(unidades: {b.unidades})</i>", cap))
            df = b.df.head(60)
            data = [[Paragraph(f"<b>{c}</b>", cell) for c in df.columns]] + [[Paragraph(_fmt(v), cell) for v in row] for row in df.itertuples(index=False)]
            w = 17 * cm / max(1, len(df.columns))
            t = Table(data, colWidths=[w] * len(df.columns), repeatRows=1)
            t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.3, colors.grey), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#D9E2EC")),
                                   ("VALIGN", (0, 0), (-1, -1), "TOP")]))
            els += [t, Paragraph(f"<b>Fuente:</b> {b.fuente}", cap), Paragraph(f"<b>Interpretación:</b> {b.interpretacion}", cap)]
            if b.observaciones:
                els.append(Paragraph(f"<b>Observaciones:</b> {b.observaciones}", cap))
            if b.limitaciones:
                els.append(Paragraph(f"<b>Limitaciones:</b> {b.limitaciones}", cap))
            if len(b.df) > 60:
                els.append(Paragraph(f"Se muestran 60 de {len(b.df)} filas; la versión Excel contiene la tabla completa.", cap))
            els.append(Spacer(1, 10))
        elif isinstance(b, Figura):
            nf += 1
            png = fig_png(b)
            h = 17 * cm * (b.fig.layout.height or 430) / 1000
            els += [Image(io.BytesIO(png), width=17 * cm, height=h),
                    Paragraph(f"<b>Figura {nf}.</b> {b.titulo}. <b>Fuente:</b> {b.fuente}", cap),
                    Paragraph(f"<b>Interpretación:</b> {b.interpretacion}", cap), Spacer(1, 10)]
    if doc.conclusiones:
        els.append(Paragraph("Conclusiones", ss["Heading2"]))
        for c in doc.conclusiones:
            els.append(Paragraph(f"• {c}", body))
    pdf.build(els, onFirstPage=footer, onLaterPages=footer)
    return buf.getvalue()


# ------------------------------------------------------------------ Word
def render_docx(doc: Documento) -> bytes:
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Cm, Pt

    d = Document()
    st = d.styles["Normal"]
    st.font.name, st.font.size = "Calibri", Pt(10)
    for s in d.sections:
        s.left_margin = s.right_margin = Cm(2)
    d.core_properties.title, d.core_properties.author = doc.titulo, doc.autor
    d.add_heading(doc.titulo, 0)
    meta = d.add_table(rows=0, cols=2)
    meta.style = "Light Grid Accent 1"
    for k, v in (("Tipo de reporte", doc.tipo), ("Fecha de emisión", f"{doc.fecha:%d/%m/%Y %H:%M}"), ("Responsable", doc.autor),
                 ("Fuente de datos", doc.fuente_datos), ("Versión", doc.version)):
        r = meta.add_row().cells
        r[0].text, r[1].text = k, v
    nt = nf = 0
    for b in doc.bloques:
        if isinstance(b, tuple):
            kind, text = b
            if kind == "p":
                p = d.add_paragraph(text)
                p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            else:
                d.add_heading(text, 1 if kind == "h1" else 2)
        elif isinstance(b, Tabla):
            nt += 1
            cp = d.add_paragraph()
            cp.add_run(f"Tabla {nt}. ").bold = True
            cp.add_run(f"{b.titulo} (unidades: {b.unidades})")
            df = b.df.head(80)
            t = d.add_table(rows=1, cols=len(df.columns))
            t.style = "Light Grid Accent 1"
            for j, c in enumerate(df.columns):
                t.rows[0].cells[j].text = str(c)
            for row in df.itertuples(index=False):
                cells = t.add_row().cells
                for j, v in enumerate(row):
                    cells[j].text = _fmt(v)
            for label, text in (("Fuente", b.fuente), ("Interpretación", b.interpretacion), ("Observaciones", b.observaciones),
                                ("Limitaciones", b.limitaciones)):
                if text:
                    p = d.add_paragraph()
                    p.add_run(f"{label}: ").bold = True
                    p.add_run(text).font.size = Pt(9)
        elif isinstance(b, Figura):
            nf += 1
            d.add_picture(io.BytesIO(fig_png(b, 2.5)), width=Cm(16.5))
            p = d.add_paragraph()
            p.add_run(f"Figura {nf}. ").bold = True
            p.add_run(f"{b.titulo}. Fuente: {b.fuente}")
            p2 = d.add_paragraph()
            p2.add_run("Interpretación: ").bold = True
            p2.add_run(b.interpretacion).font.size = Pt(9)
    if doc.conclusiones:
        d.add_heading("Conclusiones", 1)
        for c in doc.conclusiones:
            d.add_paragraph(c, style="List Bullet")
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


# ------------------------------------------------------------------ Excel
def render_xlsx(doc: Documento) -> bytes:
    from openpyxl import Workbook
    from openpyxl.drawing.image import Image as XLImage
    from openpyxl.styles import Alignment, Font

    wb = Workbook()
    ws = wb.active
    ws.title = "Portada"
    rows = [("Título", doc.titulo), ("Tipo de reporte", doc.tipo), ("Fecha de emisión", f"{doc.fecha:%d/%m/%Y %H:%M}"),
            ("Responsable", doc.autor), ("Fuente de datos", doc.fuente_datos), ("Versión", doc.version)]
    for i, (k, v) in enumerate(rows, 1):
        ws.cell(row=i, column=1, value=k).font = Font(bold=True)
        ws.cell(row=i, column=2, value=v).alignment = Alignment(wrap_text=True)
    ws.column_dimensions["A"].width, ws.column_dimensions["B"].width = 22, 110
    r = len(rows) + 2
    for b in doc.bloques:
        if isinstance(b, tuple):
            c = ws.cell(row=r, column=1 if b[0] != "p" else 2, value=b[1])
            if b[0] != "p":
                c.font = Font(bold=True, size=12)
            else:
                c.alignment = Alignment(wrap_text=True)
            r += 1
    if doc.conclusiones:
        r += 1
        ws.cell(row=r, column=1, value="Conclusiones").font = Font(bold=True, size=12)
        for c in doc.conclusiones:
            r += 1
            ws.cell(row=r, column=2, value=f"• {c}").alignment = Alignment(wrap_text=True)
    nt = nf = 0
    figs_ws = None
    fr = 1
    for b in doc.bloques:
        if isinstance(b, Tabla):
            nt += 1
            wst = wb.create_sheet(f"Tabla {nt}")
            _write_table(wst, b, nt, 1)
        elif isinstance(b, Figura):
            nf += 1
            if figs_ws is None:
                figs_ws = wb.create_sheet("Figuras")
            figs_ws.cell(row=fr, column=1, value=f"Figura {nf}. {b.titulo}. Fuente: {b.fuente}").font = Font(bold=True)
            img = XLImage(io.BytesIO(fig_png(b, 1.5)))
            img.width, img.height = 800, int(800 * (b.fig.layout.height or 430) / 1000)
            figs_ws.add_image(img, f"A{fr + 1}")
            rows_used = img.height // 20 + 2
            figs_ws.cell(row=fr + rows_used, column=1, value=f"Interpretación: {b.interpretacion}")
            fr += rows_used + 3
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


RENDERERS = {"pdf": render_pdf, "docx": render_docx, "xlsx": render_xlsx}
