"""Ingestión segura de imágenes: detección por contenido, límites, huellas y lectura controlada.

* El formato se identifica por la firma binaria (no por la extensión) y la extensión debe coincidir.
* Las dimensiones se comprueban ANTES de decodificar píxeles (defensa contra «bombas de descompresión»).
* JPEG/PNG se leen con Pillow; TIFF/GeoTIFF y JPEG2000 con Rasterio (GDAL) cuando está disponible.
* Las lecturas para miniaturas y estadística usan remuestreo por vecino más cercano, sin alterar el original.
"""
from __future__ import annotations

import hashlib
import io
import warnings
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, features

Image.MAX_IMAGE_PIXELS = None  # el límite lo aplica check_limits() antes de decodificar

FORMATS: dict[str, dict] = {
    "JPEG": {"ext": {".jpg", ".jpeg"}, "mime": "image/jpeg", "desc": "Imagen convencional JPEG"},
    "PNG": {"ext": {".png"}, "mime": "image/png", "desc": "Imagen convencional PNG"},
    "TIFF": {"ext": {".tif", ".tiff"}, "mime": "image/tiff", "desc": "TIFF / GeoTIFF (raster geoespacial)"},
    "JP2": {"ext": {".jp2", ".j2k"}, "mime": "image/jp2", "desc": "JPEG 2000"},
}
SIN_DATO = "no proporcionado"


def _has_rasterio() -> bool:
    try:
        import rasterio  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        return False


def _rasterio_driver(name: str) -> bool:
    try:
        import rasterio
        with rasterio.Env() as env:
            return name in env.drivers()
    except Exception:  # noqa: BLE001
        return False


def enabled_formats() -> dict[str, dict]:
    """Formatos realmente habilitados en ESTE entorno (comprobado, no supuesto)."""
    rio = _has_rasterio()
    out = {
        "JPEG": {"habilitado": features.check("jpg"), "lector": "Pillow"},
        "PNG": {"habilitado": features.check("zlib"), "lector": "Pillow"},
        "TIFF": {"habilitado": rio and _rasterio_driver("GTiff"), "lector": "Rasterio (GDAL)" if rio else "—"},
        "JP2": {"habilitado": rio and _rasterio_driver("JP2OpenJPEG"), "lector": "Rasterio (OpenJPEG)" if rio else "—"},
    }
    for k, v in out.items():
        v.update(extensiones=sorted(FORMATS[k]["ext"]), descripcion=FORMATS[k]["desc"])
        if not v["habilitado"]:
            v["motivo"] = "Rasterio/GDAL no está instalado o no incluye el controlador" if k in ("TIFF", "JP2") else "Pillow sin soporte"
    return out


def sniff(head: bytes) -> str | None:
    """Identifica el formato por su firma binaria."""
    if head[:3] == b"\xff\xd8\xff":
        return "JPEG"
    if head[:8] == b"\x89PNG\r\n\x1a\n":
        return "PNG"
    if head[:4] in (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+"):
        return "TIFF"
    if head[:12] == b"\x00\x00\x00\x0cjP  \r\n\x87\n" or head[:4] == b"\xffO\xffQ":
        return "JP2"
    return None


@dataclass(frozen=True)
class Limits:
    max_file_bytes: int
    max_total_bytes: int
    max_files: int
    max_pixels: int

    @classmethod
    def from_settings(cls, s) -> "Limits":
        return cls(s.img_max_file_mb * 1024 * 1024, s.img_max_total_mb * 1024 * 1024, s.img_max_files,
                   s.img_max_megapixels * 1_000_000)

    def as_dict(self) -> dict:
        return {"max_archivo_mb": round(self.max_file_bytes / 1048576, 1), "max_total_mb": round(self.max_total_bytes / 1048576, 1),
                "max_archivos": self.max_files, "max_megapixeles": round(self.max_pixels / 1e6, 1)}


@dataclass
class Inspection:
    original_name: str
    ok: bool = False
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    fmt: str | None = None
    size_bytes: int = 0
    sha256: str | None = None
    width: int | None = None
    height: int | None = None
    bands: int | None = None
    dtype: str | None = None
    mode: str | None = None
    is_georef: bool = False
    crs: str | None = None
    epsg: int | None = None
    resolution: list[float] | None = None
    bounds: list[float] | None = None
    nodata: float | None = None
    nodata_pct: float | None = None
    dhash: str | None = None
    exif_datetime: str | None = None
    reader: str | None = None

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}


_MODE_DTYPE = {"1": "bool", "L": "uint8", "P": "uint8", "RGB": "uint8", "RGBA": "uint8", "LA": "uint8", "CMYK": "uint8",
               "I;16": "uint16", "I;16B": "uint16", "I": "int32", "F": "float32"}


def sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def dhash_from_array(gray: np.ndarray) -> str:
    """Huella perceptual (difference hash 8×8) para detectar imágenes *posiblemente* redundantes."""
    img = Image.fromarray(np.ascontiguousarray(np.nan_to_num(gray).astype(np.float32))).resize((9, 8), Image.BILINEAR)
    a = np.asarray(img)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return f"{int(''.join('1' if b else '0' for b in bits), 2):016x}"


def hamming(h1: str, h2: str) -> int:
    return bin(int(h1, 16) ^ int(h2, 16)).count("1")


def _gray(arr: np.ndarray) -> np.ndarray:
    a = arr.astype(np.float32)
    return a[:3].mean(axis=0) if a.shape[0] >= 3 else a[0]


def inspect(name: str, content: bytes, limits: Limits, allowed: dict[str, dict] | None = None) -> Inspection:
    """Prevalida un archivo sin guardarlo. Nunca lanza excepciones: los problemas van a ``errors``."""
    r = Inspection(original_name=name, size_bytes=len(content))
    allowed = allowed or enabled_formats()
    if not content:
        r.errors.append("Archivo vacío")
        return r
    if len(content) > limits.max_file_bytes:
        r.errors.append(f"Supera el tamaño máximo por archivo ({limits.max_file_bytes / 1048576:.0f} MB)")
        return r
    r.sha256 = sha256_bytes(content)
    fmt = sniff(content[:16])
    if fmt is None:
        r.errors.append("El contenido no corresponde a JPEG, PNG, TIFF/GeoTIFF ni JPEG 2000 (se valida el contenido, no la extensión)")
        return r
    r.fmt = fmt
    ext = Path(name).suffix.lower()
    if ext not in FORMATS[fmt]["ext"]:
        r.errors.append(f"La extensión «{ext or 'sin extensión'}» no coincide con el contenido real ({fmt})")
        return r
    if not allowed.get(fmt, {}).get("habilitado"):
        r.errors.append(f"Formato {fmt} no habilitado en este entorno: {allowed.get(fmt, {}).get('motivo', '')}")
        return r
    try:
        if fmt in ("JPEG", "PNG"):
            _inspect_pillow(r, content, limits)
        else:
            _inspect_rasterio(r, content, limits)
    except _LimitError as e:
        r.errors.append(str(e))
    except Exception as e:  # noqa: BLE001 – archivo corrupto o truncado
        r.errors.append(f"No se pudo leer la imagen (archivo dañado o truncado): {type(e).__name__}")
    r.ok = not r.errors
    return r


class _LimitError(Exception):
    pass


def _check_pixels(r: Inspection, limits: Limits) -> None:
    if r.width is None or r.height is None or r.width <= 0 or r.height <= 0:
        raise ValueError("dimensiones inválidas")
    if r.width * r.height > limits.max_pixels:
        raise _LimitError(f"Dimensiones {r.width}×{r.height} superan el máximo configurado ({limits.max_pixels / 1e6:.0f} MP)")


def _inspect_pillow(r: Inspection, content: bytes, limits: Limits) -> None:
    r.reader = "Pillow"
    with Image.open(io.BytesIO(content)) as im:      # sólo cabecera: no decodifica
        r.width, r.height = im.size
        r.mode = im.mode
        r.bands = len(im.getbands())
        r.dtype = _MODE_DTYPE.get(im.mode, im.mode)
        _check_pixels(r, limits)
        exif = im.getexif() if hasattr(im, "getexif") else None
        if exif:
            dt = exif.get(306)
            try:
                dt = im.getexif().get_ifd(0x8769).get(36867) or dt
            except Exception:  # noqa: BLE001
                pass
            if dt:
                r.exif_datetime = str(dt).strip()
    with Image.open(io.BytesIO(content)) as im:
        im.verify()                                     # integridad estructural
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with Image.open(io.BytesIO(content)) as im:
            if im.format == "JPEG":
                im.draft("RGB", (512, 512))             # decodificación reducida
            im.load()
            small = im.copy()
            small.thumbnail((256, 256), Image.NEAREST)
            arr = _pil_to_array(small)
    if r.mode in ("RGBA", "LA"):
        alpha = arr[-1]
        r.nodata_pct = round(float((alpha == 0).mean() * 100), 2)
        arr = arr[:-1]
    r.dhash = dhash_from_array(_gray(arr))


def _pil_to_array(im: Image.Image) -> np.ndarray:
    if im.mode == "P":
        im = im.convert("RGBA" if "transparency" in im.info else "RGB")
    if im.mode == "1":
        im = im.convert("L")
    a = np.asarray(im)
    return a[np.newaxis] if a.ndim == 2 else np.moveaxis(a, -1, 0)


def _inspect_rasterio(r: Inspection, content: bytes, limits: Limits) -> None:
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.io import MemoryFile
    r.reader = "Rasterio"
    with MemoryFile(content) as mf, mf.open() as ds:
        r.width, r.height, r.bands = ds.width, ds.height, ds.count
        r.dtype = ds.dtypes[0] if ds.dtypes else None
        _check_pixels(r, limits)
        if len(set(ds.dtypes)) > 1:
            r.warnings.append(f"Bandas con tipos de dato distintos: {sorted(set(ds.dtypes))}")
        r.nodata = ds.nodata
        if ds.crs is not None:
            r.is_georef = True
            r.crs = ds.crs.to_string()
            r.epsg = ds.crs.to_epsg()
            r.resolution = [round(float(x), 6) for x in ds.res]
            r.bounds = [round(float(x), 6) for x in ds.bounds]
        elif ds.transform is not None and not ds.transform.is_identity:
            r.warnings.append("Tiene transformación afín pero no sistema de referencia (CRS): la georreferenciación es incompleta")
        f = max(1, int(np.ceil(max(ds.width, ds.height) / 256)))
        shape = (ds.count, max(1, ds.height // f), max(1, ds.width // f))
        arr = ds.read(out_shape=shape, resampling=Resampling.nearest, masked=True)
        mask = np.ma.getmaskarray(arr)
        r.nodata_pct = round(float(mask.all(axis=0).mean() * 100), 2) if (ds.nodata is not None or mask.any()) else 0.0
        r.dhash = dhash_from_array(_gray(np.ma.filled(arr.astype(np.float32), np.nan)))
        tags = ds.tags()
        dt = tags.get("TIFFTAG_DATETIME") or tags.get("ACQUISITION_DATE")
        if dt:
            r.exif_datetime = dt
    _ = rasterio  # importado para dejar explícita la dependencia


def check_batch(files: list[tuple[str, int]], limits: Limits) -> list[str]:
    """Límites del lote completo (cantidad y tamaño total) antes de procesar."""
    errs = []
    if len(files) > limits.max_files:
        errs.append(f"Se recibieron {len(files)} archivos; el máximo por carga es {limits.max_files}")
    total = sum(n for _, n in files)
    if total > limits.max_total_bytes:
        errs.append(f"El tamaño total ({total / 1048576:.1f} MB) supera el máximo por carga ({limits.max_total_bytes / 1048576:.0f} MB)")
    return errs


# --------------------------------------------------------------------------- lectura de píxeles (copias reducidas)
def read_array(path: Path, fmt: str, max_side: int = 1024) -> tuple[np.ndarray, np.ndarray, dict]:
    """Lee una versión reducida (vecino más cercano) como (bandas, alto, ancho) y la máscara de no-dato.
    El archivo original no se modifica."""
    info = {"factor_reduccion": 1}
    if fmt in ("JPEG", "PNG"):
        with Image.open(path) as im:
            w, h = im.size
            f = max(1, int(np.ceil(max(w, h) / max_side)))
            if f > 1:
                im = im.resize((max(1, w // f), max(1, h // f)), Image.NEAREST)
            else:
                im.load()
            arr = _pil_to_array(im)
            mode = im.mode
        mask = np.zeros(arr.shape[1:], dtype=bool)
        if mode in ("RGBA", "LA") or (arr.shape[0] in (2, 4) and mode != "CMYK"):
            mask = arr[-1] == 0
            arr = arr[:-1]
        info["factor_reduccion"] = f
        return arr, mask, info
    from rasterio.enums import Resampling
    import rasterio
    with rasterio.open(path) as ds:
        f = max(1, int(np.ceil(max(ds.width, ds.height) / max_side)))
        shape = (ds.count, max(1, ds.height // f), max(1, ds.width // f))
        m = ds.read(out_shape=shape, resampling=Resampling.nearest, masked=True)
        info["factor_reduccion"] = f
        return np.ma.getdata(m), np.ma.getmaskarray(m).all(axis=0), info


def render_png(path: Path, fmt: str, max_side: int = 512, bands: list[int] | None = None, stretch: str = "auto") -> tuple[bytes, dict]:
    """Vista reducida segura en PNG. Devuelve la imagen y un aviso de las transformaciones aplicadas."""
    arr, mask, info = read_array(path, fmt, max_side)
    nb = arr.shape[0]
    if bands:
        idx = [b - 1 for b in bands if 1 <= b <= nb]
        if len(idx) not in (1, 3):
            raise ValueError("Seleccione 1 banda (escala de grises) o 3 bandas (composición RGB)")
        arr = arr[idx]
    elif nb >= 3:
        arr = arr[:3]
    else:
        arr = arr[:1]
    rescaled = False
    method = "ninguna"
    if arr.dtype == np.uint8 and stretch in ("auto", "none"):
        out = arr
    elif stretch == "none":
        out = np.clip(arr, 0, 255).astype(np.uint8)
        method = "recorte a 0–255"
        rescaled = True
    else:
        out = np.zeros(arr.shape, dtype=np.uint8)
        for i in range(arr.shape[0]):
            b = arr[i].astype(np.float64)
            valid = b[~mask] if mask.any() else b.ravel()
            valid = valid[np.isfinite(valid)]
            lo, hi = (np.percentile(valid, [2, 98]) if valid.size else (0, 1))
            hi = hi if hi > lo else lo + 1
            out[i] = (np.clip((b - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
        method = "estiramiento lineal por percentiles 2–98 por banda"
        rescaled = True
    img = Image.fromarray(np.ascontiguousarray(out[0] if out.shape[0] == 1 else np.moveaxis(out, 0, -1)))
    if mask.any():
        img = img.convert("RGBA")
        a = np.asarray(img).copy()
        a[..., 3] = np.where(mask, 0, 255)
        img = Image.fromarray(a)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    info.update(reescalado_valores=rescaled, normalizacion=method, reducida=info["factor_reduccion"] > 1,
                bandas_mostradas=bands or (list(range(1, min(nb, 3) + 1)) if nb >= 3 else [1]))
    return buf.getvalue(), info


def parse_datetime(value) -> datetime | None:
    if value in (None, "", SIN_DATO):
        return None
    if isinstance(value, datetime):
        return value
    s = str(value).strip().replace("/", "-")
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y:%m:%d %H:%M:%S", "%Y-%m-%d", "%Y-%m"):
        try:
            return datetime.strptime(s[:19], fmt)
        except ValueError:
            continue
    return None
