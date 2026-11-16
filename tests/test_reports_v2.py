"""Pruebas obligatorias de la Fase 5 (reportes v2) con resultados deterministas pequeños."""
from __future__ import annotations

import copy
import io
import socket
import time
import uuid

import pytest
from docx import Document as Docx
from openpyxl import load_workbook
from PIL import Image
from pypdf import PdfReader

from ml.evaluation.nested_eval import evaluate
from reporting import nested_reports as NR
from reporting import v2
from tests.conftest import H
from tests.test_nested_eval import make_res

API = "/api/v1"


def _report(task="regresion", tipo="gestion", synthetic=True, filtros=None, res=None):
    res = res or make_res(task, models=("a", "b"), synthetic=synthetic)
    res["datos"].update(nombre="Fixture determinista", estaciones=["S1", "S2"], desde="2020-01-06", hasta="2021-12-27", objetivo_etiqueta="Objetivo",
                        fuente="caudal")
    for rec in res["modelos"].values():
        for f in rec["pliegues"]:
            f.setdefault("importancia", {})
    res.setdefault("versiones", {"python": "3.11"})
    return NR.build(res, evaluate(res), evaluate(res, summary="estacion"), tipo, filtros or {"estaciones": None}, "Prueba", "1.0"), res


@pytest.fixture(scope="module")
def rep():
    return _report()[0]


@pytest.fixture(scope="module")
def files(rep):
    return {f: v2.RENDERERS[f](rep) for f in ("pdf", "docx", "xlsx")}


# 1, 2, 3, 4 y 5 ------------------------------------------------------------------------------
def test_three_formats_open_with_tables_captions_figures(rep, files):
    pdf = PdfReader(io.BytesIO(files["pdf"]))
    txt = " ".join(p.extract_text() or "" for p in pdf.pages)
    assert len(pdf.pages) >= 3 and "Resumen ejecutivo" in txt and "Límite" in txt and "Fuente" in txt and "SINTÉTICOS" in txt
    assert "Página 2" in txt and "no es alerta oficial" in txt
    assert sum(len(p.images) for p in pdf.pages) >= len([f for s in rep.secciones for f in s.figuras])
    d = Docx(io.BytesIO(files["docx"]))
    body = "\n".join(p.text for p in d.paragraphs)
    assert "Resultado:" in body and "Interpretación:" in body and "Límite:" in body and "Advertencias" in body
    assert len(d.tables) >= 3 and d.tables[1].rows[0].cells[0].text                      # tablas editables de Word
    assert len(d.inline_shapes) == len([f for s in rep.secciones for f in s.figuras])
    assert "Página" in d.sections[0].footer.paragraphs[0].text
    wb = load_workbook(io.BytesIO(files["xlsx"]))
    names = wb.sheetnames
    assert names[0] == "Resumen" and "Metadatos y metodología" in names and "Fuentes, límites, advertencias" in names and "Figuras" in names
    tsheet = wb[next(n for n in names if n.startswith("T1"))]
    assert tsheet["A1"].value.startswith("Tabla 1.") and "Interpretación" in tsheet["A4"].value and tsheet.freeze_panes and tsheet.auto_filter.ref
    assert len(wb["Figuras"]._images) == len([f for s in rep.secciones for f in s.figuras])
    nums = [c.value for row in wb[names[2]].iter_rows(min_row=8) for c in row if isinstance(c.value, float)]
    assert nums                                                                            # valores numéricos editables, no imágenes


# 6 -------------------------------------------------------------------------------------------
def test_png_600_dpi_effective(rep):
    f = next(f for s in rep.secciones for f in s.figuras)
    png = v2.figure_png_600(f.fig)
    info = v2.png_info(png)
    assert info["dpi"] == [600, 600] and info["ancho_px"] == int(v2.FIG_WIDTH_IN * 600) == 3900
    im = Image.open(io.BytesIO(png))
    h = int(f.fig.fig.layout.height or 430)
    assert abs(im.height - h * 3.9) <= 2                                                 # proporción preservada
    assert v2.figure_svg(f.fig)[:5] in (b"<svg ", b"<?xml")


# 8 y 9 ---------------------------------------------------------------------------------------
def test_missing_and_not_evaluable_and_provenance():
    res = make_res("clasificacion", models=("a",))
    for p in res["modelos"]["a"]["pliegues"][0]["predicciones"]:
        p["y"] = 0
    r, _ = _report("clasificacion", "tecnico", res=res)
    unc = next(s for s in r.secciones if s.titulo.startswith("Incertidumbre"))
    assert unc.no_disponible and "no almacena" in unc.no_disponible
    t = next(t for s in r.secciones for t in s.tablas if t.titulo.startswith("Métricas por pliegue"))
    row = t.df[t.df["pliegue"] == 1].iloc[0]
    assert row["evaluable"] == "False" and "una sola clase" in row["motivo"] and row["roc_auc"] == "no evaluable"
    rs, _ = _report(synthetic=True)
    rp, _ = _report(synthetic=False)
    assert "SINTÉTICOS" in rs.procedencia and "SINTÉTICOS" not in rp.procedencia and "importado" in rp.procedencia


# 10 ------------------------------------------------------------------------------------------
def test_excel_formula_injection_is_neutralized():
    assert v2.safe_cell("=1+1") == "'=1+1" and v2.safe_cell("@SUM(A1)") == "'@SUM(A1)" and v2.safe_cell("texto") == "texto" and v2.safe_cell(3.5) == 3.5
    res = make_res("regresion", models=("a",))
    for rec in res["modelos"].values():
        for f in rec["pliegues"]:
            for p in f["predicciones"]:
                p["estacion"] = '=HYPERLINK("http://x","clic")' if p["estacion"] == "S1" else p["estacion"]
    r, _ = _report(res=res, tipo="operacional")
    wb = load_workbook(io.BytesIO(v2.render_xlsx(r)))
    vals = [c.value for ws in wb.worksheets for row in ws.iter_rows() for c in row if isinstance(c.value, str) and "HYPERLINK" in c.value]
    assert vals and not any(v.startswith(("=", "+", "-", "@")) for v in vals)              # ninguna celda se interpreta como fórmula
    assert any(v.startswith("'=HYPERLINK") for v in vals)                                   # el valor directo quedó neutralizado


# 11 ------------------------------------------------------------------------------------------
def test_filters_and_run_id_in_metadata():
    r, res = _report(tipo="operacional", filtros={"estaciones": ["S2"], "desde": "2020-06-01", "hasta": None})
    obs = next(t for s in r.secciones for t in s.tablas if t.titulo.startswith("Último valor"))
    assert set(obs.df["estación"]) == {"S2"} and "S2" in obs.alcance
    d = Docx(io.BytesIO(v2.render_docx(r)))
    assert res["run_id"] in d.core_properties.subject and res["datos"]["sha256"] in d.core_properties.keywords
    pdf = PdfReader(io.BytesIO(v2.render_pdf(r)))
    assert res["run_id"] in pdf.metadata.get("/Subject", "")
    wb = load_workbook(io.BytesIO(v2.render_xlsx(r)))
    resumen = " ".join(str(c.value) for row in wb["Resumen"].iter_rows() for c in row if c.value)
    assert "S2" in resumen and res["run_id"] in resumen


# 14 ------------------------------------------------------------------------------------------
def test_reports_render_without_internet(monkeypatch, rep):
    real = socket.socket.connect

    def guard(self, addr):
        host = addr[0] if isinstance(addr, tuple) else str(addr)
        if host not in ("127.0.0.1", "::1", "localhost"):
            raise OSError(f"conexión externa bloqueada: {host}")
        return real(self, addr)
    monkeypatch.setattr(socket.socket, "connect", guard)
    v2._PNG_CACHE.clear()
    for f in ("pdf", "docx", "xlsx"):
        assert len(v2.RENDERERS[f](rep)) > 10_000


# 7, 12 y 13 (API) ----------------------------------------------------------------------------
@pytest.fixture(scope="module")
def run_id(client, tokens):
    h = H(tokens["analista"])
    sd = client.post(f"{API}/nested/hydro/seed", headers=H(tokens["superadmin"])).json()
    body = {"source": "caudal", "dataset_id": sd["id"], "task": "regresion", "horizon": 1, "target": "caudal_m3s", "models": ["ridge"],
            "primary_metric": "rmse", "trials": 1, "seed": int(uuid.uuid4().int % 1000)}
    rid = client.post(f"{API}/nested/runs", json=body, headers=h).json()["run_id"]
    t0 = time.time()
    while time.time() - t0 < 600:
        st = client.get(f"{API}/nested/runs/{rid}", headers=h).json()["estado"]
        if st in ("completed", "failed", "cancelled"):
            break
        time.sleep(2)
    assert st == "completed"
    return rid


def test_api_rbac_unique_names_cache_and_cleanup(client, tokens, run_id, monkeypatch):
    from backend.core.config import get_settings
    h = H(tokens["analista"])
    body = {"run_id": run_id, "tipo": "gestion", "formato": "xlsx"}
    assert client.post(f"{API}/reports/v2/preview", json=body, headers=H(tokens["consulta"])).status_code == 403
    assert client.post(f"{API}/reports/v2", json=body, headers=H(tokens["operador"])).status_code == 403    # sin acceso a ejecuciones anidadas
    assert client.post(f"{API}/reports/v2", json={**body, "estaciones": ["NOEXISTE"]}, headers=h).status_code == 422
    pv = client.post(f"{API}/reports/v2/preview", json=body, headers=h).json()
    assert pv["run_id"] == run_id and "SINTÉTICOS" in pv["procedencia"] and pv["contenido"]
    r1 = client.post(f"{API}/reports/v2", json=body, headers=h).json()
    r2 = client.post(f"{API}/reports/v2", json=body, headers=h).json()
    assert r1["cache"] == "generado" and r2["cache"].startswith("reutilizado") and r1["id"] == r2["id"]
    r3 = client.post(f"{API}/reports/v2", json={**body, "estaciones": [pv["estaciones_disponibles"][0]]}, headers=h).json()
    assert r3["archivo"] != r1["archivo"] and r3["parametros"]["run_id"] == run_id and r3["parametros"]["dataset_sha256"]
    path = get_settings().reports_dir / r1["archivo"]
    with pytest.raises(FileExistsError):
        open(path, "xb").close()                                                           # el modo usado nunca sobrescribe
    d = client.get(f"{API}/reports/{r3['id']}/download", headers=h)
    assert d.status_code == 200 and d.content[:2] == b"PK"
    import reporting.v2 as V
    before = set(get_settings().reports_dir.iterdir())
    monkeypatch.setitem(V.RENDERERS, "pdf", lambda r: (_ for _ in ()).throw(RuntimeError("fallo simulado")))
    bad = client.post(f"{API}/reports/v2", json={**body, "formato": "pdf", "tipo": "operacional"}, headers=h)
    assert bad.status_code == 500 and "detalle técnico" in bad.json()["detail"]
    assert set(get_settings().reports_dir.iterdir()) == before                             # sin archivos residuales
    ops = {e["operation"] for e in client.get(f"{API}/audit", params={"module": "reportes", "size": 50}, headers=H(tokens["superadmin"])).json()["items"]}
    assert "generar_reporte_v2" in ops
    _ = copy
