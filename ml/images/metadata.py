"""Esquema y validación de metadatos de datasets e imágenes.

Se distinguen tres orígenes: **obligatorio** (lo exige la plataforma), **opcional** (lo proporciona la
fuente o el usuario si existe) y **calculado** (lo obtiene la aplicación del archivo). Un valor ausente
se representa como «no proporcionado»; nunca se inventa.
"""
from __future__ import annotations

import re
from datetime import date, datetime

DATASET_STATUS = ("borrador", "validado", "activo", "archivado")
PARTITIONS = ("entrenamiento", "validacion", "prueba")
SIN_GRUPO = "SIN_GRUPO"
DOI_RE = re.compile(r"^10\.\d{4,9}/\S+$")
URL_RE = re.compile(r"^https?://[^\s/$.?#].[^\s]*$", re.I)

# (campo, etiqueta, origen, tipo)
DATASET_FIELDS: list[tuple[str, str, str, str]] = [
    ("name", "Nombre del dataset", "obligatorio", "texto"),
    ("organization", "Organización, portal o autor responsable", "obligatorio", "texto"),
    ("license", "Licencia", "obligatorio", "texto"),
    ("acquired_on", "Fecha de descarga o adquisición", "obligatorio", "fecha"),
    ("url", "URL pública", "opcional", "url"),
    ("doi", "DOI", "opcional", "doi"),
    ("license_terms", "Condiciones de reutilización", "opcional", "texto"),
    ("citation", "Cita recomendada", "opcional", "texto"),
    ("version", "Versión del dataset", "opcional", "texto"),
    ("country", "País", "opcional", "texto"),
    ("region", "Región", "opcional", "texto"),
    ("basin", "Cuenca o zona geográfica", "opcional", "texto"),
    ("purpose", "Propósito analítico", "opcional", "texto"),
    ("description", "Descripción", "opcional", "texto"),
    ("limitations", "Limitaciones conocidas", "opcional", "texto"),
    ("notes", "Observaciones", "opcional", "texto"),
    ("group_criterion", "Criterio de agrupación (qué significa «grupo»)", "opcional", "texto"),
]
DATASET_COMPUTED = ["code", "status", "package_sha256", "created_by", "created_at", "updated_at", "n_imagenes"]

# Metadatos por imagen proporcionados por la fuente o el usuario
IMAGE_FIELDS: list[tuple[str, str, str]] = [
    ("acquired_at", "Fecha/hora de adquisición", "fecha"),
    ("site", "Estación, zona o identificador del sitio", "texto"),
    ("basin", "Cuenca", "texto"),
    ("source", "Fuente específica (si difiere del dataset)", "texto"),
    ("license", "Licencia específica (si difiere del dataset)", "texto"),
    ("platform", "Plataforma o satélite", "texto"),
    ("sensor", "Sensor o cámara", "texto"),
    ("image_type", "Tipo de imagen", "texto"),
    ("cloud_pct", "Nubosidad (%) – sólo si la fuente la proporciona", "porcentaje"),
    ("label_source", "Fuente de la etiqueta", "texto"),
    ("annotation_method", "Procedimiento de anotación", "texto"),
    ("notes", "Notas", "texto"),
]
# Campos con columna propia (filtrables)
IMAGE_COLUMNS: list[tuple[str, str, str]] = [
    ("group_id", "Grupo", "texto"),
    ("label", "Clase o etiqueta", "texto"),
    ("partition", "Partición", "particion"),
]
IMAGE_COMPUTED = ["uid", "original_name", "internal_name", "sha256", "size_bytes", "fmt", "width", "height", "bands",
                  "dtype", "is_georef", "crs", "epsg", "resolution", "bounds", "nodata", "nodata_pct", "dhash",
                  "exif_datetime", "reader", "uploaded_by", "uploaded_at"]


def _blank(v) -> bool:
    return v is None or (isinstance(v, str) and not v.strip())


def _date(v):
    if isinstance(v, (date, datetime)):
        return v
    try:
        return date.fromisoformat(str(v)[:10])
    except ValueError:
        return None


def validate_dataset(d: dict, partial: bool = False) -> list[dict]:
    """Devuelve una lista de errores ``{campo, mensaje}``; vacía si es válido."""
    errs = []
    for f, label, origin, kind in DATASET_FIELDS:
        if f not in d:
            if origin == "obligatorio" and not partial:
                errs.append({"campo": f, "mensaje": f"«{label}» es obligatorio"})
            continue
        v = d[f]
        if origin == "obligatorio" and _blank(v):
            errs.append({"campo": f, "mensaje": f"«{label}» es obligatorio"})
            continue
        if _blank(v):
            continue
        if kind == "url" and not URL_RE.match(str(v).strip()):
            errs.append({"campo": f, "mensaje": "La URL debe comenzar con http:// o https://"})
        if kind == "doi" and not DOI_RE.match(str(v).strip().removeprefix("https://doi.org/")):
            errs.append({"campo": f, "mensaje": "DOI inválido (formato esperado: 10.xxxx/identificador)"})
        if kind == "fecha":
            dt = _date(v)
            if dt is None:
                errs.append({"campo": f, "mensaje": "Fecha inválida (use AAAA-MM-DD)"})
            elif dt > date.today():
                errs.append({"campo": f, "mensaje": "La fecha de descarga no puede ser futura"})
        if kind == "texto" and len(str(v)) > 5000:
            errs.append({"campo": f, "mensaje": "Texto demasiado largo (máx. 5000 caracteres)"})
    if not _blank(d.get("name")) and len(str(d["name"]).strip()) < 3:
        errs.append({"campo": "name", "mensaje": "El nombre debe tener al menos 3 caracteres"})
    return errs


def provenance_gaps(d: dict) -> list[str]:
    """Faltas de procedencia que impiden marcar el dataset como validado/activo."""
    gaps = []
    if _blank(d.get("url")) and _blank(d.get("doi")):
        gaps.append("Indique la URL pública o el DOI de la fuente")
    for f in ("license", "organization", "acquired_on"):
        if _blank(d.get(f)):
            gaps.append(f"Falta «{dict((x[0], x[1]) for x in DATASET_FIELDS)[f]}»")
    return gaps


def validate_image(d: dict) -> list[dict]:
    errs = []
    known = {f for f, _, _ in IMAGE_FIELDS} | {f for f, _, _ in IMAGE_COLUMNS}
    for f in d:
        if f not in known:
            errs.append({"campo": f, "mensaje": "Campo no editable o desconocido (los calculados no se modifican manualmente)"})
    v = d.get("acquired_at")
    if not _blank(v):
        from ml.images.ingest import parse_datetime
        dt = parse_datetime(v)
        if dt is None:
            errs.append({"campo": "acquired_at", "mensaje": "Fecha/hora inválida (use AAAA-MM-DD o AAAA-MM-DD HH:MM:SS)"})
        elif dt > datetime.now():
            errs.append({"campo": "acquired_at", "mensaje": "La fecha de adquisición no puede ser futura"})
    v = d.get("cloud_pct")
    if not _blank(v):
        try:
            x = float(v)
            if not 0 <= x <= 100:
                raise ValueError
        except (TypeError, ValueError):
            errs.append({"campo": "cloud_pct", "mensaje": "La nubosidad debe ser un número entre 0 y 100"})
    v = d.get("partition")
    if not _blank(v) and v not in PARTITIONS:
        errs.append({"campo": "partition", "mensaje": f"Partición inválida; use {', '.join(PARTITIONS)}"})
    if not _blank(d.get("label")) and _blank(d.get("label_source")) and "label_source" in d:
        errs.append({"campo": "label_source", "mensaje": "Indique la fuente de la etiqueta"})
    for f in ("group_id", "label", "site", "sensor", "platform"):
        if not _blank(d.get(f)) and len(str(d[f])) > 120:
            errs.append({"campo": f, "mensaje": "Máximo 120 caracteres"})
    return errs


def clean(v):
    """Normaliza un valor de formulario: vacío → None."""
    if _blank(v):
        return None
    return v.strip() if isinstance(v, str) else v
