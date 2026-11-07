"""Pruebas unitarias del módulo «Datos e imágenes» (sin base de datos)."""
from __future__ import annotations

import hashlib
import io
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from ml.images import groups as G
from ml.images import ingest as I
from ml.images import metadata as M
from ml.images import stats as S

LIM = I.Limits(max_file_bytes=5 * 1024 * 1024, max_total_bytes=20 * 1024 * 1024, max_files=10, max_pixels=4_000_000)


def png_bytes(w=64, h=48, mode="RGB", seed=0) -> bytes:
    rng = np.random.default_rng(seed)
    shape = (h, w) if mode == "L" else (h, w, len(mode))
    im = Image.fromarray(rng.integers(0, 255, shape, dtype=np.uint8))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def jpg_bytes(w=80, h=60, seed=1) -> bytes:
    rng = np.random.default_rng(seed)
    buf = io.BytesIO()
    Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8)).save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def geotiff_bytes(w=40, h=30, count=4, nodata=0, epsg=32717) -> bytes:
    from rasterio.io import MemoryFile
    from rasterio.transform import from_origin
    arr = (np.arange(count * h * w, dtype="uint16").reshape(count, h, w) % 3000) + 1
    arr[:, :5, :5] = nodata
    with MemoryFile() as m:
        with m.open(driver="GTiff", width=w, height=h, count=count, dtype="uint16", crs=f"EPSG:{epsg}",
                    transform=from_origin(700000, 9100000, 30, 30), nodata=nodata) as d:
            d.write(arr)
        return m.read()


# --------------------------------------------------------------------------- formatos y límites
def test_sniff_and_enabled_formats():
    assert I.sniff(png_bytes()[:16]) == "PNG"
    assert I.sniff(jpg_bytes()[:16]) == "JPEG"
    assert I.sniff(geotiff_bytes()[:16]) == "TIFF"
    assert I.sniff(b"hola mundo, no soy imagen") is None
    fm = I.enabled_formats()
    assert fm["PNG"]["habilitado"] and fm["JPEG"]["habilitado"] and fm["TIFF"]["habilitado"]


def test_inspect_valid_png_and_hash():
    b = png_bytes(64, 48)
    r = I.inspect("foto.png", b, LIM)
    assert r.ok, r.errors
    assert (r.fmt, r.width, r.height, r.bands, r.dtype) == ("PNG", 64, 48, 3, "uint8")
    assert r.sha256 == hashlib.sha256(b).hexdigest()
    assert r.dhash and len(r.dhash) == 16
    assert not r.is_georef


@pytest.mark.parametrize("name,content,expected", [
    ("vacio.png", b"", "vacío"),
    ("texto.png", b"esto es texto plano disfrazado de imagen" * 10, "no corresponde"),
    ("png_como.jpg", png_bytes(), "no coincide"),
    ("roto.jpg", jpg_bytes()[:200], "dañado"),
])
def test_inspect_rejects_invalid(name, content, expected):
    r = I.inspect(name, content, LIM)
    assert not r.ok
    assert any(expected in e for e in r.errors), r.errors


def test_limits_size_pixels_and_batch():
    small = I.Limits(max_file_bytes=1000, max_total_bytes=5000, max_files=2, max_pixels=1_000_000)
    assert any("tamaño máximo" in e for e in I.inspect("a.png", png_bytes(200, 200), small).errors)
    big = I.Limits(max_file_bytes=10 * 1024 * 1024, max_total_bytes=10 ** 8, max_files=5, max_pixels=10_000)
    r = I.inspect("grande.png", png_bytes(200, 200), big)       # 40 000 px > 10 000 px
    assert not r.ok and any("superan el máximo" in e for e in r.errors)
    errs = I.check_batch([("a", 3000), ("b", 3000), ("c", 10)], small)
    assert len(errs) == 2      # demasiados archivos y tamaño total excedido


def test_geotiff_georeference_and_nodata():
    r = I.inspect("escena.tif", geotiff_bytes(), LIM)
    assert r.ok, r.errors
    assert r.is_georef and r.epsg == 32717 and r.bands == 4 and r.dtype == "uint16"
    assert r.resolution == [30.0, 30.0]
    assert r.bounds[0] == 700000.0
    assert r.nodata == 0 and r.nodata_pct and r.nodata_pct > 0


def test_render_png_reports_rescaling(tmp_path):
    p = tmp_path / "x.tif"
    p.write_bytes(geotiff_bytes())
    png, info = I.render_png(p, "TIFF", 64, [3, 2, 1])
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    assert info["reescalado_valores"] is True and "percentiles" in info["normalizacion"]
    p2 = tmp_path / "y.png"
    p2.write_bytes(png_bytes(32, 32))
    _, info2 = I.render_png(p2, "PNG", 64)
    assert info2["reescalado_valores"] is False
    with pytest.raises(ValueError):
        I.render_png(p, "TIFF", 64, [1, 2])


# --------------------------------------------------------------------------- metadatos
def test_dataset_metadata_validation():
    ok = {"name": "Ortofotos SENAMHI", "organization": "SENAMHI", "license": "CC BY 4.0", "acquired_on": str(date.today())}
    assert M.validate_dataset(ok) == []
    errs = M.validate_dataset({"name": "x"})
    campos = {e["campo"] for e in errs}
    assert {"organization", "license", "acquired_on", "name"} <= campos
    assert M.validate_dataset({**ok, "url": "ftp://algo"})[0]["campo"] == "url"
    assert M.validate_dataset({**ok, "doi": "doi-invalido"})[0]["campo"] == "doi"
    assert M.validate_dataset({**ok, "acquired_on": str(date.today() + timedelta(days=3))})[0]["campo"] == "acquired_on"
    assert M.provenance_gaps(ok) == ["Indique la URL pública o el DOI de la fuente"]
    assert M.provenance_gaps({**ok, "doi": "10.1234/abc"}) == []


def test_image_metadata_validation():
    assert M.validate_image({"site": "Huamachuco", "cloud_pct": "12.5", "partition": "prueba"}) == []
    campos = {e["campo"] for e in M.validate_image({"cloud_pct": 150, "partition": "otra", "sha256": "x", "acquired_at": "2999-01-01"})}
    assert campos == {"cloud_pct", "partition", "sha256", "acquired_at"}


# --------------------------------------------------------------------------- grupos y particiones
def _df(n_groups=4, per=3, labels=True, part=None):
    rows = []
    for g in range(n_groups):
        for k in range(per):
            i = g * per + k
            rows.append({"uid": f"u{i}", "original_name": f"img_{i}.png", "group_id": f"G{g}", "label": ("seco" if k % 2 else "humedo") if labels else None,
                         "partition": part, "sha256": f"{i:064x}", "dhash": f"{(i * 0x9E3779B97F4A7C15) & ((1 << 64) - 1):016x}",
                         "status": "activa", "acquired_at": "2020-01-0" + str(1 + k), "license": "CC BY 4.0", "sensor": "S2"})
    return pd.DataFrame(rows)


def test_validate_groups_blocking_and_warnings():
    df = _df()
    rep = G.validate_groups(df)
    assert rep["valido"] and rep["n_grupos"] == 4
    df.loc[0, "group_id"] = None
    df.loc[5, "sha256"] = df.loc[9, "sha256"]          # duplicado exacto entre G1 y G3
    df.loc[2, "license"] = "Propietaria"
    rep = G.validate_groups(df)
    assert not rep["valido"]
    assert any("sin grupo" in m for m in rep["bloqueantes"])
    assert any("grupos distintos" in m for m in rep["bloqueantes"])
    assert any("licencia" in m for m in rep["advertencias"])


def test_validate_groups_without_labels_reports_not_done():
    rep = G.validate_groups(_df(labels=False))
    assert rep["clases_por_grupo"] is None
    assert any("NO se realizó" in m for m in rep["informacion"])


def test_group_leak_across_partitions_is_blocking():
    df = _df()
    df["partition"] = "entrenamiento"
    df.loc[df["group_id"] == "G3", "partition"] = "prueba"
    df.loc[0, "partition"] = "prueba"                   # G0 queda en dos particiones
    rep = G.validate_groups(df)
    assert any("Fuga" in m and "G0" in m for m in rep["bloqueantes"])
    diag = G.diagnose_partition(df)
    assert "G0" in diag["grupos_en_varias"] and not diag["valida"]


def test_propose_partition_has_no_leak_and_is_reproducible():
    df = _df(n_groups=10, per=4)
    p1 = G.propose_partition(df, (0.6, 0.2, 0.2), seed=7)
    p2 = G.propose_partition(df, (0.6, 0.2, 0.2), seed=7)
    assert p1.equals(p2)
    tmp = df.assign(partition=df["uid"].map(p1))
    assert (tmp.groupby("group_id")["partition"].nunique() == 1).all()
    assert set(p1.unique()) == {"entrenamiento", "validacion", "prueba"}
    diag = G.diagnose_partition(df, p1)
    assert diag["grupos_en_varias"] == []
    with pytest.raises(ValueError):
        G.propose_partition(_df(n_groups=2), seed=1)
    folds = G.group_kfold_diagnostic(df, 5)
    assert len(folds) == 5 and sum(f["imagenes_prueba"] for f in folds) == len(df)


# --------------------------------------------------------------------------- estadística
def _items():
    out = []
    for i, (w, h, fmt) in enumerate([(64, 48, "PNG"), (80, 60, "JPEG"), (40, 30, "TIFF")]):
        out.append({"uid": f"u{i}", "original_name": f"f{i}", "fmt": fmt, "width": w, "height": h, "bands": 3 if fmt != "TIFF" else 4,
                    "dtype": "uint8" if fmt != "TIFF" else "uint16", "size_bytes": 1000 * (i + 1), "is_georef": fmt == "TIFF",
                    "crs": "EPSG:32717" if fmt == "TIFF" else None, "epsg": 32717 if fmt == "TIFF" else None, "sha256": f"{i:064x}",
                    "group_id": "G1" if i < 2 else "G2", "label": None, "partition": None, "status": "activa",
                    "computed": {"dhash": "0" * 16, "nodata_pct": 0.0, "bounds": [700000, 9099100, 701200, 9100000] if fmt == "TIFF" else None,
                                 "resolution": [30.0, 30.0] if fmt == "TIFF" else None},
                    "provided": {"sensor": "cámara" if fmt != "TIFF" else "MSI", "acquired_at": f"2021-0{i + 1}-15"}})
    return out


def test_image_level_stats():
    out = S.image_level(S.image_table(_items()))
    assert out["n_imagenes"] == 3
    dims = {r["variable"]: r for r in out["dimensiones"]["datos"]}
    assert dims["Ancho"]["minimo"] == 40 and dims["Ancho"]["maximo"] == 80
    assert out["barras"]["grupo"] == {"G1": 2, "G2": 1}
    assert out["geografia"]["datos"][0]["epsg"] == 32717
    for k in ("cobertura", "dimensiones", "faltantes", "grupos_etiquetas"):
        txt = out[k]["interpretacion"]
        assert all(s in txt for s in ("Qué representa", "Unidad de análisis", "Tamaño", "Resumen", "Conclusión", "Relevancia")), k
        assert out[k]["limitaciones"]


def test_pixel_stats_reproducible_and_profiles_not_mixed():
    arrays = {"u0": np.random.default_rng(0).integers(0, 255, (3, 50, 50), dtype=np.uint8),
              "u1": np.random.default_rng(1).integers(0, 255, (3, 50, 50), dtype=np.uint8),
              "u2": np.random.default_rng(2).integers(0, 4000, (4, 30, 30)).astype(np.uint16)}

    def loader(it):
        a = arrays[it["uid"]]
        return a, np.zeros(a.shape[1:], bool), {"factor_reduccion": 1}
    a = S.pixel_level(_items(), loader, sample=500, seed=42)
    b = S.pixel_level(_items(), loader, sample=500, seed=42)
    assert a["por_banda"] == b["por_banda"]
    profiles = {h["perfil"] for h in a["histogramas"]}
    assert len(profiles) == 3      # PNG/uint8, JPEG/uint8 y TIFF/uint16 (sensor distinto) no se mezclan
    u8 = next(h for h in a["histogramas"] if "uint8" in h["perfil"])
    assert u8["bordes"][0] == 0 and u8["bordes"][-1] == 255
    assert "no son reflectancia" in a["limitaciones"]
