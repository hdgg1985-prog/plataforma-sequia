"""Integración del módulo «Datos e imágenes» con la API, RBAC, almacenamiento y bitácora (PostgreSQL de prueba)."""
from __future__ import annotations

import io
import json
import uuid
from datetime import date

import numpy as np
import pytest
from PIL import Image

from tests.conftest import H
from tests.test_images_unit import geotiff_bytes, png_bytes

API = "/api/v1"


def _files(specs):
    return [("files", (name, content, "application/octet-stream")) for name, content in specs]


@pytest.fixture(scope="module")
def dataset(client, tokens):
    body = {"name": f"Prueba imágenes {uuid.uuid4().hex[:6]}", "organization": "Portal de prueba", "license": "CC BY 4.0",
            "acquired_on": str(date.today()), "url": "https://example.org/dataset", "group_criterion": "misma escena"}
    r = client.post(f"{API}/images/datasets", json=body, headers=H(tokens["superadmin"]))
    assert r.status_code == 201, r.text
    d = r.json()
    assert d["status"] == "borrador" and d["code"].startswith("IMG-")
    return d


def test_config_and_rbac(client, tokens):
    r = client.get(f"{API}/images/config", headers=H(tokens["analista"]))
    assert r.status_code == 200
    assert r.json()["formatos"]["PNG"]["habilitado"] and r.json()["zip"] is False
    assert client.get(f"{API}/images/config", headers=H(tokens["consulta"])).status_code == 403
    body = {"name": "No permitido", "organization": "Org X", "license": "CC0", "acquired_on": str(date.today())}
    assert client.post(f"{API}/images/datasets", json=body, headers=H(tokens["analista"])).status_code == 403


def test_create_dataset_validation(client, tokens):
    bad = {"name": "Dataset inválido", "organization": "Org X", "license": "CC0", "acquired_on": str(date.today()), "url": "ftp://x"}
    r = client.post(f"{API}/images/datasets", json=bad, headers=H(tokens["superadmin"]))
    assert r.status_code == 422 and r.json()["detail"]["errores"][0]["campo"] == "url"


def test_prevalidate_and_upload(client, tokens, dataset):
    h = H(tokens["superadmin"])
    specs = [(f"g{g}_img{k}.png", png_bytes(32 + k, 32, seed=g * 10 + k)) for g in range(3) for k in range(2)]
    specs.append(("escena.tif", geotiff_bytes()))
    specs.append(("falso.png", b"no soy una imagen" * 20))
    r = client.post(f"{API}/images/prevalidate", files=_files(specs), data={"dataset_id": dataset["id"]}, headers=h)
    assert r.status_code == 200, r.text
    assert r.json()["validos"] == 7 and r.json()["rechazados"] == 1
    per = {name: {"group_id": name.split("_")[0], "label": "seco" if "img0" in name else "humedo", "site": f"sitio_{name[:2]}"}
           for name, _ in specs if name.startswith("g")}
    per["escena.tif"] = {"group_id": "g2", "label": "seco"}
    meta = {"comunes": {"sensor": "cámara RGB", "license": "CC BY 4.0", "acquired_at": "2023-02-10"}, "por_archivo": per}
    r = client.post(f"{API}/images/datasets/{dataset['id']}/upload", files=_files(specs), data={"metadata": json.dumps(meta)}, headers=h)
    assert r.status_code == 201, r.text
    out = r.json()
    assert len(out["guardadas"]) == 7 and len(out["rechazadas"]) == 1
    assert out["dataset"]["package_sha256"]
    tif = next(s for s in out["guardadas"] if s["archivo"] == "escena.tif")
    assert tif["georreferenciada"] is True
    # duplicado exacto rechazado en una segunda carga
    r = client.post(f"{API}/images/datasets/{dataset['id']}/upload", files=_files(specs[:1]), data={"metadata": json.dumps(meta)}, headers=h)
    assert r.status_code == 201 and len(r.json()["guardadas"]) == 0 and "Duplicado" in r.json()["rechazadas"][0]["motivo"]


def test_files_on_disk_not_in_db(client, tokens, dataset):
    from backend.core.config import get_settings
    items = client.get(f"{API}/images/datasets/{dataset['id']}/items", params={"size": 100}, headers=H(tokens["analista"])).json()["items"]
    assert len(items) == 7
    for it in items:
        path = get_settings().images_dir / f"ds_{dataset['id']}" / it["internal_name"]
        assert path.exists() and it["internal_name"].startswith(it["uid"])
        assert it["original_name"] != it["internal_name"]
    # filtros
    g0 = client.get(f"{API}/images/datasets/{dataset['id']}/items", params={"group_id": "g0"}, headers=H(tokens["analista"])).json()
    assert g0["total"] == 2
    r = client.get(f"{API}/images/items/{items[0]['uid']}/preview", params={"max_side": 64}, headers=H(tokens["analista"]))
    assert r.status_code == 200 and r.content[:8] == b"\x89PNG\r\n\x1a\n"


def test_upload_requires_permission_and_limits(client, tokens, dataset):
    r = client.post(f"{API}/images/datasets/{dataset['id']}/upload", files=_files([("a.png", png_bytes())]), headers=H(tokens["analista"]))
    assert r.status_code == 403
    from backend.core.config import get_settings
    too_many = [(f"x{i}.png", png_bytes(8, 8, seed=i)) for i in range(get_settings().img_max_files + 1)]
    r = client.post(f"{API}/images/prevalidate", files=_files(too_many), headers=H(tokens["superadmin"]))
    assert r.status_code == 413


def test_edit_metadata_with_history(client, tokens, dataset):
    h = H(tokens["superadmin"])
    it = client.get(f"{API}/images/datasets/{dataset['id']}/items", params={"group_id": "g1"}, headers=h).json()["items"][0]
    r = client.put(f"{API}/images/items/{it['uid']}", json={"cambios": {"sensor": "dron DJI", "cloud_pct": 300}, "motivo": "corrección"}, headers=h)
    assert r.status_code == 422          # nubosidad fuera de rango: no se guarda silenciosamente
    r = client.put(f"{API}/images/items/{it['uid']}", json={"cambios": {"sensor": "dron DJI"}, "motivo": "corrección de sensor"}, headers=h)
    assert r.status_code == 200 and r.json()["provided"]["sensor"] == "dron DJI"
    hist = client.get(f"{API}/images/history", params={"entity": "imagen", "entity_id": it["uid"]}, headers=h).json()
    assert hist[0]["campo"] == "sensor" and hist[0]["antes"] == "cámara RGB" and hist[0]["despues"] == "dron DJI"
    r = client.put(f"{API}/images/items/{it['uid']}", json={"cambios": {"sha256": "x"}, "motivo": "intento inválido"}, headers=h)
    assert r.status_code == 422
    assert client.put(f"{API}/images/items/{it['uid']}", json={"cambios": {"sensor": "y"}, "motivo": "sin permiso"},
                      headers=H(tokens["analista"])).status_code == 403
    r = client.put(f"{API}/images/datasets/{dataset['id']}", json={"cambios": {"citation": "Portal (2026)"}, "motivo": "agregar cita"}, headers=h)
    assert r.status_code == 200 and r.json()["citation"] == "Portal (2026)"


def test_group_validation_partition_and_activation(client, tokens, dataset):
    h = H(tokens["superadmin"])
    rep = client.post(f"{API}/images/datasets/{dataset['id']}/validate-groups", headers=H(tokens["analista"])).json()
    assert rep["valido"] and rep["n_grupos"] == 3 and rep["clases_por_grupo"]
    r = client.post(f"{API}/images/datasets/{dataset['id']}/partition", json={"semilla": 1, "aplicar": False}, headers=H(tokens["analista"]))
    assert r.status_code == 200, r.text
    assert r.json()["grupos_en_varias"] == []
    assert client.post(f"{API}/images/datasets/{dataset['id']}/partition", json={"aplicar": True}, headers=H(tokens["analista"])).status_code == 403
    r = client.post(f"{API}/images/datasets/{dataset['id']}/partition", json={"semilla": 1, "aplicar": True}, headers=h)
    assert r.status_code == 200 and r.json()["aplicada"]
    kf = client.post(f"{API}/images/datasets/{dataset['id']}/partition", json={"metodo": "group_kfold", "n_pliegues": 3}, headers=h).json()
    assert len(kf["pliegues"]) == 3
    # fuga provocada: una imagen de g0 a otra partición → bloqueante
    items = client.get(f"{API}/images/datasets/{dataset['id']}/items", params={"group_id": "g0"}, headers=h).json()["items"]
    other = next(p for p in ("entrenamiento", "validacion", "prueba") if p != items[0]["partition"])
    client.put(f"{API}/images/items/{items[0]['uid']}", json={"cambios": {"partition": other}, "motivo": "prueba de fuga"}, headers=h)
    rep = client.post(f"{API}/images/datasets/{dataset['id']}/validate-groups", headers=h).json()
    assert not rep["valido"] and any("g0" in m for m in rep["bloqueantes"])
    r = client.post(f"{API}/images/datasets/{dataset['id']}/estado", json={"estado": "activo", "confirmar": True}, headers=h)
    assert r.status_code == 409          # no se activa con errores bloqueantes
    client.put(f"{API}/images/items/{items[0]['uid']}", json={"cambios": {"partition": items[0]["partition"]}, "motivo": "revertir fuga"}, headers=h)
    assert client.post(f"{API}/images/datasets/{dataset['id']}/estado", json={"estado": "activo"}, headers=h).status_code == 409  # sin confirmación
    r = client.post(f"{API}/images/datasets/{dataset['id']}/estado", json={"estado": "activo", "confirmar": True, "motivo": "listo"}, headers=h)
    assert r.status_code == 200, r.text
    assert r.json()["dataset"]["status"] == "activo"
    assert client.post(f"{API}/images/datasets/{dataset['id']}/estado", json={"estado": "archivado", "confirmar": True},
                       headers=H(tokens["analista"])).status_code == 403


def test_stats_and_exports_are_audited(client, tokens, dataset):
    h = H(tokens["analista"])
    s = client.get(f"{API}/images/datasets/{dataset['id']}/stats", headers=h).json()
    assert s["imagen"]["n_imagenes"] == 7
    assert s["imagen"]["geografia"]["datos"][0]["epsg"] == 32717
    px = s["pixel"]
    assert px["metodo"]["semilla"] == 42 and px["por_banda"]
    assert len({h_["perfil"] for h_ in px["histogramas"]}) >= 2       # PNG uint8 y TIFF uint16 separados
    r = client.get(f"{API}/images/datasets/{dataset['id']}/stats.xlsx", headers=h)
    assert r.status_code == 200 and r.content[:2] == b"PK"
    from openpyxl import load_workbook
    wb = load_workbook(io.BytesIO(r.content))
    assert "dimensiones" in wb.sheetnames and wb["dimensiones"]["A2"].value.startswith("Interpretación")
    assert client.post(f"{API}/images/audit-export", json={"dataset_id": dataset["id"], "tipo": "figura", "nombre": "fig", "formato": "png"},
                       headers=h).json()["registrado"]
    ops = {e["operation"] for e in client.get(f"{API}/audit", params={"module": "imagenes", "size": 500},
                                              headers=H(tokens["superadmin"])).json()["items"]}
    for op in ("crear_dataset", "carga_iniciada", "carga_completada", "editar_metadatos_imagen", "validar_grupos", "aplicar_particion",
               "cambiar_estado_activo", "exportar_estadisticas_excel", "exportar_figura"):
        assert op in ops, op
    ev = client.get(f"{API}/audit", params={"module": "imagenes", "operation": "carga_completada", "size": 5}, headers=H(tokens["superadmin"])).json()["items"]
    txt = json.dumps(ev[0])
    assert "PNG\\r\\n" not in txt and "Authorization" not in txt and len(txt) < 8000      # sin contenido de archivos ni secretos
    assert all(len(x) <= 16 for x in ev[0]["output"]["sha256"])
    assert client.get(f"{API}/audit/verify", headers=H(tokens["superadmin"])).json()["integra"]


def test_empty_dataset_stats(client, tokens):
    body = {"name": f"Vacío {uuid.uuid4().hex[:6]}", "organization": "Org X", "license": "CC0", "acquired_on": str(date.today())}
    d = client.post(f"{API}/images/datasets", json=body, headers=H(tokens["superadmin"])).json()
    s = client.get(f"{API}/images/datasets/{d['id']}/stats", headers=H(tokens["analista"])).json()
    assert s["imagen"]["n_imagenes"] == 0
    rep = client.post(f"{API}/images/datasets/{d['id']}/validate-groups", headers=H(tokens["analista"])).json()
    assert not rep["valido"]
    r = client.post(f"{API}/images/datasets/{d['id']}/estado", json={"estado": "validado"}, headers=H(tokens["superadmin"]))
    assert r.status_code == 409 and any("URL" in e for e in r.json()["detail"]["errores"])
    _ = (np, Image)
