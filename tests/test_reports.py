"""Los archivos PDF, Word y Excel generados deben ser válidos y abrirse."""
from __future__ import annotations

import io
import zipfile

import pandas as pd
import pytest

from ml.data.schema import clean, coerce
from ml.data.synthetic import generate
from ml.eda.eda import run_eda
from ml.viz import figures as F
from reporting.builder import Documento, Tabla, render_docx, render_pdf, render_xlsx, table_xlsx


@pytest.fixture(scope="module")
def doc():
    obs, _ = clean(coerce(generate(start="2000-01-01", end="2010-12-01")))
    e = run_eda(obs)
    d = Documento("Prueba de reporte", "Científico", "Pruebas", "Datos sintéticos", "1.0.0")
    d.h("Sección")
    d.p("Texto de prueba.")
    d.tabla(Tabla(pd.DataFrame(e["descriptivos"]).round(2), "Descriptivos", "varias", "sintético", "Interpretación calculada."))
    d.figura(F.spi_histogram(e["spi3"], "sintético"))
    d.conclusiones.append("Conclusión.")
    return d


def test_pdf_valid(doc):
    from pypdf import PdfReader  # noqa: PLC0415
    b = render_pdf(doc)
    assert b[:5] == b"%PDF-"
    r = PdfReader(io.BytesIO(b))
    text = "".join(p.extract_text() for p in r.pages)
    assert "Prueba de reporte" in text and "Figura 1" in text and "Tabla 1" in text


def test_docx_valid(doc):
    from docx import Document
    d = Document(io.BytesIO(render_docx(doc)))
    text = "\n".join(p.text for p in d.paragraphs)
    assert "Prueba de reporte" in text and "Interpretación" in text
    assert len(d.inline_shapes) == 1 and len(d.tables) >= 2


def test_xlsx_valid(doc):
    from openpyxl import load_workbook
    b = render_xlsx(doc)
    assert zipfile.is_zipfile(io.BytesIO(b))
    wb = load_workbook(io.BytesIO(b))
    assert {"Portada", "Tabla 1", "Figuras"} <= set(wb.sheetnames)
    assert wb["Portada"]["B1"].value == "Prueba de reporte"


def test_single_table_export():
    from openpyxl import load_workbook
    t = Tabla(pd.DataFrame({"a": [1, 2]}), "T", "u", "f", "i")
    wb = load_workbook(io.BytesIO(table_xlsx(t, 3)))
    assert wb.active["A1"].value.startswith("Tabla 3.")
