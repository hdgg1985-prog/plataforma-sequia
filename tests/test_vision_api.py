"""Integración de la Fase 4: puerta de compatibilidad, RBAC, explicación firmada, máscaras y bitácora (BD de prueba)."""
from __future__ import annotations

import io
import json
import uuid
from datetime import date

import numpy as np
import pytest
from PIL import Image

from tests.conftest import H
from tests.test_images_unit import png_bytes

torch = pytest.importorskip("torch")
API = "/api/v1"


def test_status_gate_and_rbac(client, tokens):
    assert client.get(f"{API}/vision/status", headers=H(tokens["consulta"])).status_code == 403
    s = client.get(f"{API}/vision/status", headers=H(tokens["analista"])).json()
    assert s["torch"]["disponible"] and s["torch"]["dispositivo"] == "CPU"
    assert all(not t["gradcampp"] and not t["atencion"] for t in s["modelos_tabulares"])     # tabulares: nunca CAM/atención
    body = {"image_uid": "x" * 36, "model_id": 1, "method": "gradcampp", "target": 0, "layer": "features.2"}
    assert client.post(f"{API}/vision/explain", json=body, headers=H(tokens["analista"])).status_code == 403
    assert client.post(f"{API}/vision/explain", json={**body, "layer": "../../etc"}, headers=H(tokens["superadmin"])).status_code == 422


def test_signed_model_explanation_masks_and_audit(client, tokens, tmp_path):
    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session

    from backend.api.vision import vision_root
    from backend.core.config import get_settings
    from backend.models.entities import VisionModel
    from ml.vision.models import build, save_checkpoint
    h = H(tokens["superadmin"])
    torch.manual_seed(0)
    m = build("tiny_cnn", num_classes=2)
    (vision_root() / "checkpoints").mkdir(parents=True, exist_ok=True)
    rel = f"checkpoints/prueba_{uuid.uuid4().hex[:8]}.pt"
    info = save_checkpoint(m, vision_root() / rel)
    with Session(create_engine(get_settings().database_owner_url)) as db:
        vm = VisionModel(name=f"CNN de prueba {uuid.uuid4().hex[:6]}", arch="tiny_cnn", classes=["clase_a", "clase_b"], file_path=rel, sha256=info["sha256"],
                         transform={"size": 32, "mean": [0.5] * 3, "std": [0.25] * 3, "descripcion": "redimensionado directo"},
                         extra={"kwargs": {"num_classes": 2}}, provenance={"fuente": "modelo de PRUEBA sin entrenar"}, is_synthetic=True)
        db.add(vm)
        db.commit()
        vid = vm.id
    s = client.get(f"{API}/vision/status", headers=h).json()
    me = next(v for v in s["modelos_vision"] if v["id"] == vid)
    assert me["capacidades"]["gradcampp"] and me["sintetico"] and s["estado_modulo"] == "operativo"
    ds = client.post(f"{API}/images/datasets", json={"name": f"XAI {uuid.uuid4().hex[:6]}", "organization": "Org X", "license": "CC0",
                                                     "acquired_on": str(date.today()), "url": "https://example.org"}, headers=h).json()
    up = client.post(f"{API}/images/datasets/{ds['id']}/upload", files=[("files", ("a.png", png_bytes(48, 40, seed=3), "image/png"))],
                     data={"metadata": json.dumps({"comunes": {}, "por_archivo": {"a.png": {"group_id": "g1"}}})}, headers=h).json()
    uid = up["guardadas"][0]["uid"]
    body = {"image_uid": uid, "model_id": vid, "method": "gradcampp", "target": 1, "layer": "features.2"}
    assert client.post(f"{API}/vision/explain", json={**body, "layer": "head"}, headers=h).status_code == 422          # capa incompatible
    assert client.post(f"{API}/vision/explain", json={**body, "method": "atencion"}, headers=h).status_code == 409    # sin atención real
    r = client.post(f"{API}/vision/explain", json=body, headers=h).json()
    assert r["estado"] == "evaluado" and r["imagen_sha256"] and r["modelo_sha256"] == info["sha256"] and "Limitaciones" in r["caption"]
    r2 = client.post(f"{API}/vision/explain", json=body, headers=h).json()
    assert r2["explicacion_id"] == r["explicacion_id"] and r2["cache"] == "reutilizada"
    hm = client.get(f"{API}/vision/explanations/{r['explicacion_id']}/heatmap.png", headers=h)
    assert hm.status_code == 200 and Image.open(io.BytesIO(hm.content)).size == (48, 40)
    assert client.get(f"{API}/vision/explanations/{r['explicacion_id']}/heatmap.png", headers=H(tokens["consulta"])).status_code == 403
    assert client.get(f"{API}/vision/explanations/{'0' * 64}/../../.env", headers=h).status_code == 404
    bad = io.BytesIO()
    Image.fromarray(np.zeros((10, 10), np.uint8)).save(bad, format="PNG")
    assert client.post(f"{API}/vision/masks/{uid}", files={"file": ("m.png", bad.getvalue())}, data={"source": "anotador"}, headers=h).status_code == 422
    good = io.BytesIO()
    lab = np.zeros((40, 48), np.uint8)
    lab[10:30, 10:30] = 1
    Image.fromarray(lab).save(good, format="PNG")
    assert client.post(f"{API}/vision/masks/{uid}", files={"file": ("m.png", good.getvalue())}, data={"source": "anotador de prueba"},
                       headers=H(tokens["analista"])).status_code == 403
    assert client.post(f"{API}/vision/masks/{uid}", files={"file": ("m.png", good.getvalue())}, data={"source": "anotador de prueba"}, headers=h).status_code == 201
    mt = client.get(f"{API}/vision/masks/{uid}/metrics", params={"explanation_id": r["explicacion_id"], "threshold": 0.5}, headers=h).json()
    assert mt["estado"] == "evaluado" and mt["comparada"] == "explicacion" and "no miden fidelidad" in mt["nota"]
    ev = client.get(f"{API}/audit", params={"module": "imagenes", "operation": "explicacion_imagen", "size": 5}, headers=h).json()["items"]
    txt = json.dumps(ev)
    assert ev and "\\x89PNG" not in txt and "Authorization" not in txt and "password" not in txt.lower() and len(txt) < 20000
    assert client.get(f"{API}/audit/verify", headers=h).json()["integra"]
