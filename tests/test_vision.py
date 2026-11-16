"""Pruebas obligatorias de la Fase 4 con modelos pequeños deterministas (no son resultados científicos)."""
from __future__ import annotations

import io
import json

import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")

from ml.vision import explain as X  # noqa: E402
from ml.vision import masks as MK  # noqa: E402
from ml.vision.compat import capabilities  # noqa: E402
from ml.vision.models import build, load_checkpoint, preprocess, save_checkpoint  # noqa: E402
from ml.vision.service import explanation_id, run  # noqa: E402


@pytest.fixture(scope="module")
def cnn():
    torch.manual_seed(0)
    return build("tiny_cnn", num_classes=2)


@pytest.fixture(scope="module")
def vit():
    torch.manual_seed(0)
    return build("tiny_vit", num_classes=2)


def img(seed=0, h=40, w=48):
    return np.random.default_rng(seed).integers(0, 255, (h, w, 3), dtype=np.uint8)


T = {"size": 32, "mean": [0.5, 0.5, 0.5], "std": [0.25, 0.25, 0.25], "descripcion": "redimensionado directo"}


# 1 y 2 ---------------------------------------------------------------------------------------
def test_gradcam_only_for_differentiable_models(cnn, vit):
    from sklearn.linear_model import LogisticRegression
    c = capabilities(cnn)
    assert c["gradcampp"] and c["capas_cam"] == ["features.0", "features.2"] and not c["atencion"]
    v = capabilities(vit)
    assert v["atencion"] and len(v["capas_atencion"]) == 2
    t = capabilities(LogisticRegression())
    assert not t["gradcampp"] and not t["atencion"] and "no es una red diferenciable" in t["motivo"]
    assert t["capas_cam"] == [] and t["capas_atencion"] == []


# 3, 4 y 5 ------------------------------------------------------------------------------------
def test_gradcampp_shapes_alignment_and_target_class(cnn):
    x = preprocess(img(), 32, T["mean"], T["std"])
    r0 = X.gradcampp(cnn, x, 0, "features.2")
    r1 = X.gradcampp(cnn, x, 1, "features.2")
    assert r0["forma_activacion"] == [16, 32, 32] == r0["forma_gradiente"]
    assert r0["mapa"].shape == (32, 32) and np.isfinite(r0["mapa"]).all()
    assert r0["mapa"].min() >= 0 and r0["mapa"].max() == pytest.approx(1.0)
    with torch.no_grad():
        logits = cnn(x)[0]
    assert r0["puntuacion"] == pytest.approx(float(logits[0]), abs=1e-5) and r1["puntuacion"] == pytest.approx(float(logits[1]), abs=1e-5)
    assert not np.allclose(r0["mapa_capa"], r1["mapa_capa"])            # el mapa depende de la clase objetivo
    with pytest.raises(X.NotEvaluable):
        X.gradcampp(cnn, x, 5, "features.2")


# 6 -------------------------------------------------------------------------------------------
def test_layers_without_gradients_are_not_evaluable(cnn):
    x = preprocess(img(), 32, T["mean"], T["std"])
    with pytest.raises(X.NotEvaluable, match="no es un tensor espacial"):
        X.gradcampp(cnn, x, 0, "head")
    with pytest.raises(X.NotEvaluable, match="no existe"):
        X.gradcampp(cnn, x, 0, "capa_inexistente")

    class Detached(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 4, 3, padding=1)
            self.head = torch.nn.Linear(3, 2)

        def forward(self, x):
            self.conv(x)                                                     # rama fuera del grafo de la puntuación
            return self.head(x.mean((2, 3)))
    with pytest.raises(X.NotEvaluable, match="no recibe gradientes"):
        X.gradcampp(Detached(), x, 0, "conv")


# 7 y 8 ---------------------------------------------------------------------------------------
def test_attention_capture_matches_real_weights_and_patch_geometry(vit):
    x = preprocess(img(1), 32, T["mean"], T["std"])
    a = X.attention_maps(vit, x, (4, 4), 8)
    w = a["capas"]["blocks.0.self_attn"]
    assert w.shape == (4, 17, 17) and np.allclose(w.sum(-1), 1, atol=1e-5)   # 4 cabezas, 1 CLS + 16 parches
    with torch.no_grad():                                                    # pesos recalculados directamente con el módulo real
        t = vit.embed(x).flatten(2).transpose(1, 2)
        t = torch.cat([vit.cls.expand(1, -1, -1), t], 1) + vit.pos
        _, ref = vit.blocks[0].self_attn(t, t, t, need_weights=True, average_attn_weights=False)
    assert np.allclose(w, ref[0].numpy(), atol=1e-5)
    with torch.no_grad():
        assert np.allclose(a["logits"], vit(x)[0].numpy(), atol=1e-5)       # capturar no altera la salida
    vals = np.arange(16, dtype=float)
    m = X.tokens_to_map(vals, (4, 4), 8)
    assert m.shape == (32, 32)
    for k in range(16):
        r, c = divmod(k, 4)
        assert np.all(m[r * 8:(r + 1) * 8, c * 8:(c + 1) * 8] == k)           # cada token cubre exactamente su parche
    roll = X.attention_rollout([a["capas"][n] for n in a["capas"]])
    assert roll.shape == (16,) and np.isfinite(roll).all()


# 9, 10 y 11 ----------------------------------------------------------------------------------
def test_masks_kinds_metrics_and_categorical_export():
    ref = MK.Mask("referencia", np.array([[0, 1], [1, 1]], dtype=np.uint8), "anotador")
    expl = MK.explanation_mask(np.array([[0.1, 0.9], [0.2, 0.8]]), 0.5, "exp")
    assert expl.kind == "explicacion" and "DERIVADA" in expl.title and "umbral 0.50" in expl.title
    with pytest.raises(ValueError):
        MK.Mask("explicacion", np.zeros((2, 2), np.uint8), "x")             # sin umbral no se acepta
    with pytest.raises(ValueError):
        MK.Mask("verdadera", np.zeros((2, 2), np.uint8), "x")
    assert MK.segmentation_metrics(None, expl)["estado"] == "no evaluable"
    assert MK.segmentation_metrics(expl, expl)["estado"] == "no evaluable"   # una máscara de explicación no es referencia
    bad = MK.Mask("referencia", np.zeros((3, 3), np.uint8), "x")
    assert "no alineadas" in MK.segmentation_metrics(bad, expl)["motivo"]
    m = MK.segmentation_metrics(ref, expl)
    c1 = next(r for r in m["por_clase"] if r["clase"] == 1)
    assert c1["dice"] == pytest.approx(0.8) and c1["iou"] == pytest.approx(2 / 3) and c1["soporte_pixeles"] == 3
    assert "no miden fidelidad" in m["nota"]
    lab = np.array([[0, 3], [7, 3]], dtype=np.uint8)
    png = MK.categorical_png(lab, size=(8, 8))
    out = np.asarray(Image.open(io.BytesIO(png)))
    assert set(np.unique(out)) == {0, 3, 7}                                  # sin valores interpolados


# 12, 13 y 16 ---------------------------------------------------------------------------------
def test_reproducible_id_cache_invalidation_and_caption(tmp_path, cnn, monkeypatch):
    base = dict(image_sha="a" * 64, model_sha="b" * 64, method="gradcampp", target=1, layer="features.2", transform=T, params={})
    e = explanation_id(**base)
    assert e == explanation_id(**base)
    for k, v in (("model_sha", "c" * 64), ("image_sha", "d" * 64), ("layer", "features.0"), ("target", 0), ("transform", {**T, "size": 64})):
        assert explanation_id(**{**base, k: v}) != e
    meta_img = {"uid": "11111111-0000-0000-0000-000000000000", "sha256": "a" * 64, "dataset_id": 1}
    meta_mod = {"id": 1, "sha256": "b" * 64, "arch": "tiny_cnn", "classes": ["sin_agua", "agua"], "transform": T}
    r1 = run(img(), meta_img, cnn, meta_mod, "gradcampp", 1, "features.2", out_root=tmp_path)
    r2 = run(img(), meta_img, cnn, meta_mod, "gradcampp", 1, "features.2", out_root=tmp_path)
    assert r1["estado"] == "evaluado" and r1["cache"] == "calculada" and r2["cache"] == "reutilizada"
    assert r1["explicacion_id"] == r2["explicacion_id"]
    d = tmp_path / r1["explicacion_id"]
    assert {"heatmap.png", "overlay.png", "mapa.npy", "meta.json"} <= {p.name for p in d.iterdir()}
    assert Image.open(d / "heatmap.png").size == (48, 40)                   # alineado al tamaño original
    for s in ("Qué representa", "Arquitectura", "Cómo interpretar", "Limitaciones", "no prueba causalidad", "no es un índice oficial"):
        assert s in r1["caption"]
    bad = run(img(), meta_img, cnn, meta_mod, "gradcampp", 1, "head", out_root=tmp_path)
    assert bad["estado"] == "no evaluable" and "tensor espacial" in bad["motivo"]


def test_signed_checkpoints_only(tmp_path, cnn, monkeypatch):
    p = tmp_path / "m.pt"
    info = save_checkpoint(cnn, p)
    m = load_checkpoint("tiny_cnn", p, info["sha256"], num_classes=2)
    x = preprocess(img(), 32, T["mean"], T["std"])
    with torch.no_grad():
        assert torch.allclose(m(x), cnn(x))
    (tmp_path / "m.pt.sig").write_text("0" * 64)
    with pytest.raises(PermissionError):
        load_checkpoint("tiny_cnn", p, info["sha256"], num_classes=2)
    with pytest.raises(PermissionError):
        load_checkpoint("tiny_cnn", p, "f" * 64, num_classes=2)


def test_explanation_meta_is_json_serializable(tmp_path, vit):
    meta_mod = {"id": 2, "sha256": "e" * 64, "arch": "tiny_vit", "classes": ["a", "b"], "transform": T, "grid": [4, 4], "patch": 8}
    r = run(img(2), {"uid": "2" * 36, "sha256": "f" * 64}, vit, meta_mod, "atencion", 0, None, head=1, out_root=tmp_path)
    assert r["estado"] == "evaluado" and "cabeza 1" in r["atencion_detalle"] and len(r["por_cabeza"]) == 4
    assert "no es explicación causal" in r["metodo_nombre"]
    json.dumps(r, default=str)
    rr = run(img(2), {"uid": "2" * 36, "sha256": "f" * 64}, vit, meta_mod, "rollout", 0, None, out_root=tmp_path)
    assert rr["estado"] == "evaluado" and "rollout" in rr["atencion_detalle"]
