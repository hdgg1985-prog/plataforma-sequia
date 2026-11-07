"""Estadística descriptiva del dataset de imágenes, a nivel de ARCHIVO y a nivel de PÍXEL.

Cada bloque incluye una nota de 7 elementos: qué representa, unidad de análisis, tamaño (n), resumen
estadístico, conclusión descriptiva, limitación y relevancia operativa (sin afirmar causalidad).
Los píxeles NO se tratan como observaciones independientes y los valores digitales NO se interpretan
como reflectancia física sin metadatos de calibración.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from ml.images.metadata import IMAGE_FIELDS

PIXEL_SAMPLE = 50_000     # píxeles por imagen y banda (muestreo reproducible)
SEED = 42
META_FIELDS = ["acquired_at", "site", "basin", "platform", "sensor", "image_type", "source", "license", "group_id", "label",
               "label_source", "partition", "cloud_pct"]
LABELS = {f: lab for f, lab, _ in IMAGE_FIELDS} | {"group_id": "Grupo", "label": "Etiqueta", "partition": "Partición"}


def nota(que: str, unidad: str, n: str, resumen: str, conclusion: str, limitacion: str, relevancia: str) -> dict:
    return {"interpretacion": (f"Qué representa: {que} Unidad de análisis: {unidad}. Tamaño: {n}. Resumen empleado: {resumen}. "
                               f"Conclusión descriptiva: {conclusion} Relevancia operativa: {relevancia}"),
            "limitaciones": limitacion}


def _filled(s: pd.Series) -> pd.Series:
    return s.notna() & (s.astype(str).str.strip() != "") & (s.astype(str) != "no proporcionado")


def image_table(items: list[dict]) -> pd.DataFrame:
    """Aplana los ítems (columnas propias + proporcionados + calculados)."""
    rows = []
    for it in items:
        p, c = it.get("provided") or {}, it.get("computed") or {}
        rows.append({"uid": it["uid"], "original_name": it["original_name"], "fmt": it["fmt"], "width": it["width"],
                     "height": it["height"], "bands": it["bands"], "dtype": it.get("dtype"), "size_bytes": it["size_bytes"],
                     "is_georef": it.get("is_georef", False), "crs": it.get("crs"), "epsg": it.get("epsg"), "sha256": it["sha256"],
                     "group_id": it.get("group_id"), "label": it.get("label"), "partition": it.get("partition"),
                     "status": it.get("status", "activa"), "dhash": c.get("dhash"), "nodata_pct": c.get("nodata_pct"),
                     "bounds": c.get("bounds"), "resolution": c.get("resolution"),
                     **{f: p.get(f) for f, _, _ in IMAGE_FIELDS}})
    return pd.DataFrame(rows)


def image_level(df: pd.DataFrame) -> dict:
    d = df[df["status"] == "activa"].copy() if len(df) else df
    out: dict = {"n_imagenes": int(len(d))}
    if d.empty:
        return out
    n = len(d)
    d["megapixeles"] = d["width"] * d["height"] / 1e6
    d["tamano_mb"] = d["size_bytes"] / 1048576
    # 1) Metadatos y cobertura
    dt = pd.to_datetime(d["acquired_at"], errors="coerce")
    cov = pd.DataFrame([
        {"indicador": "Imágenes activas", "valor": n},
        {"indicador": "Formatos", "valor": ", ".join(f"{k} ({v})" for k, v in d["fmt"].value_counts().items())},
        {"indicador": "Grupos distintos", "valor": int(d["group_id"].dropna().nunique())},
        {"indicador": "Etiquetas distintas", "valor": int(d["label"].dropna().nunique())},
        {"indicador": "Sensores distintos", "valor": int(d["sensor"].dropna().nunique()) if "sensor" in d else 0},
        {"indicador": "Fecha inicial", "valor": dt.min().date().isoformat() if dt.notna().any() else "no proporcionado"},
        {"indicador": "Fecha final", "valor": dt.max().date().isoformat() if dt.notna().any() else "no proporcionado"},
        {"indicador": "Imágenes con fecha", "valor": f"{int(dt.notna().sum())} de {n}"},
        {"indicador": "Imágenes georreferenciadas", "valor": f"{int(d['is_georef'].sum())} de {n}"},
    ])
    out["cobertura"] = {"titulo": "Metadatos y cobertura del dataset", "unidades": "conteos; fechas AAAA-MM-DD",
                        "datos": cov.astype(str).to_dict("records"),
                        **nota("resumen general del dataset activo.", "imagen (archivo)", f"{n} imágenes", "conteos y rango de fechas",
                               f"El dataset contiene {n} imágenes en {d['fmt'].nunique()} formato(s); "
                               f"{int(dt.notna().sum())} tienen fecha de adquisición registrada.",
                               "Las fechas y sensores dependen de lo declarado por la fuente o el usuario; los ausentes se informan como «no proporcionado».",
                               "Permite verificar si el dataset cubre el periodo y la zona de interés antes de usarlo en análisis de sequía.")}
    # 2) Tamaños, dimensiones y bandas
    dims = []
    for col, lab, unit in (("width", "Ancho", "px"), ("height", "Alto", "px"), ("megapixeles", "Megapíxeles", "MP"),
                           ("tamano_mb", "Tamaño de archivo", "MB"), ("bands", "Bandas/canales", "n")):
        s = d[col].astype(float)
        nd = 3 if col in ("megapixeles", "tamano_mb") else 2
        dims.append({"variable": lab, "unidad": unit, "minimo": round(s.min(), nd), "mediana": round(s.median(), nd),
                     "media": round(s.mean(), nd), "maximo": round(s.max(), nd)})
    out["dimensiones"] = {"titulo": "Tamaños, dimensiones y bandas", "unidades": "px, MP, MB, número de bandas",
                          "datos": dims, "dispersion": d[["original_name", "width", "height", "tamano_mb", "fmt"]].round(3).to_dict("records"),
                          **nota("distribución de las dimensiones y tamaños de archivo.", "imagen (archivo)", f"{n} imágenes",
                                 "mínimo, mediana, media y máximo",
                                 f"Las dimensiones van de {int(d['width'].min())}×{int(d['height'].min())} a {int(d['width'].max())}×{int(d['height'].max())} px."
                                 + (" Hay tamaños heterogéneos: un modelo futuro requeriría remuestreo documentado." if d["megapixeles"].max() > 2 * d["megapixeles"].min() else ""),
                                 "El tamaño en píxeles no equivale a resolución espacial: ésta sólo se conoce en archivos georreferenciados.",
                                 "Ayuda a planificar almacenamiento y preprocesamiento homogéneo.")}
    # 3) Faltantes, no-dato y duplicados
    miss = []
    present = {}
    for f in META_FIELDS:
        if f in d:
            ok = _filled(d[f])
            present[LABELS.get(f, f)] = ok.astype(int).tolist()
            miss.append({"campo": LABELS.get(f, f), "con_valor": int(ok.sum()), "faltantes": int((~ok).sum()), "faltantes_pct": round((~ok).mean() * 100, 1)})
    nod = d["nodata_pct"].dropna().astype(float)
    dup = d[d.duplicated("sha256", keep=False)]
    miss.append({"campo": "No-dato / transparencia (media % por imagen)", "con_valor": int(nod.size), "faltantes": "—",
                 "faltantes_pct": round(nod.mean(), 2) if nod.size else "no disponible"})
    miss.append({"campo": "Duplicados exactos (SHA-256)", "con_valor": int(len(dup)), "faltantes": "—", "faltantes_pct": "—"})
    out["faltantes"] = {"titulo": "Metadatos faltantes, no-dato y duplicados", "unidades": "conteos y %", "datos": miss,
                        "mapa": {"campos": list(present), "imagenes": d["original_name"].tolist()[:200],
                                 "matriz": [present[k][:200] for k in present]},
                        **nota("disponibilidad de cada metadato, área sin dato y duplicados.", "imagen (archivo) × campo de metadato",
                               f"{n} imágenes × {len(present)} campos", "conteo y porcentaje de faltantes; media del % de no-dato",
                               "Los campos con mayor porcentaje de faltantes limitan los filtros y la validación de grupos.",
                               "El % de no-dato se estima sobre una versión reducida de cada imagen; la nubosidad sólo se informa si la fuente la proporciona.",
                               "Indica qué metadatos completar antes de activar el dataset.")}
    # 4) Conteos por grupo y etiqueta
    cnt = (d.assign(grupo=d["group_id"].fillna("sin grupo"), etiqueta=d["label"].fillna("sin etiqueta"))
           .groupby(["grupo", "etiqueta"]).size().reset_index(name="imagenes"))
    out["grupos_etiquetas"] = {"titulo": "Conteo de imágenes por grupo y etiqueta", "unidades": "imágenes", "datos": cnt.to_dict("records"),
                               **nota("cuántas imágenes hay en cada combinación de grupo y etiqueta.", "imagen (archivo)",
                                      f"{n} imágenes en {d['group_id'].dropna().nunique()} grupo(s)", "conteo",
                                      "Grupos o clases con muy pocas imágenes dificultan una partición sin fuga y una evaluación estable.",
                                      "Las etiquetas son las declaradas por la fuente o el usuario; no se validan automáticamente.",
                                      "Orienta la recolección de imágenes adicionales para grupos o clases subrepresentados.")}
    # 5) Barras por grupo, clase y fecha
    by_month = dt.dropna().dt.to_period("M").astype(str).value_counts().sort_index()
    out["barras"] = {"grupo": d["group_id"].fillna("sin grupo").value_counts().to_dict(),
                     "etiqueta": d["label"].fillna("sin etiqueta").value_counts().to_dict(),
                     "mes": by_month.to_dict(), "formato": d["fmt"].value_counts().to_dict(),
                     "sensor": d["sensor"].fillna("no proporcionado").value_counts().to_dict() if "sensor" in d else {}}
    # 6) Cobertura geográfica (sólo georreferenciadas, por CRS)
    geo = d[d["is_georef"] & d["bounds"].notna()]
    if len(geo):
        rows = []
        for crs, sub in geo.groupby(geo["crs"].fillna("desconocido")):
            b = np.array(sub["bounds"].tolist(), dtype=float)
            res = sub["resolution"].dropna().tolist()
            rows.append({"crs": crs, "epsg": sub["epsg"].dropna().astype(int).iloc[0] if sub["epsg"].notna().any() else "no disponible",
                         "imagenes": len(sub), "x_min": b[:, 0].min(), "y_min": b[:, 1].min(), "x_max": b[:, 2].max(), "y_max": b[:, 3].max(),
                         "resolucion_media": round(float(np.mean([r[0] for r in res])), 4) if res else "no disponible"})
        out["geografia"] = {"titulo": "Cobertura geográfica de las imágenes georreferenciadas", "unidades": "unidades del CRS de cada grupo",
                            "datos": rows, "extensiones": [{"nombre": r["original_name"], "crs": r["crs"], "bounds": r["bounds"]}
                                                          for r in geo[["original_name", "crs", "bounds"]].to_dict("records")][:200],
                            **nota("extensión espacial conjunta por sistema de referencia.", "imagen georreferenciada",
                                   f"{len(geo)} de {n} imágenes", "envolvente (mínimos y máximos) y resolución media",
                                   "Sólo se combinan extensiones con el mismo CRS; no se reproyecta ni se afirma una precisión que el dato no declare.",
                                   "La extensión proviene de la georreferenciación del archivo; su exactitud no se verifica con puntos de control.",
                                   "Permite comprobar si las imágenes cubren las cuencas de interés.")}
    return out


def pixel_level(items: list[dict], loader: Callable[[dict], tuple[np.ndarray, np.ndarray, dict]], max_images: int = 60,
                sample: int = PIXEL_SAMPLE, seed: int = SEED) -> dict:
    """Estadísticos por banda con muestreo reproducible. Sólo se agregan imágenes con el mismo
    «perfil radiométrico» (formato, tipo de dato, número de bandas y sensor)."""
    rng = np.random.default_rng(seed)
    per_image, hist = [], {}
    used = [it for it in items if it.get("status", "activa") == "activa"][:max_images]
    skipped = []
    for it in used:
        try:
            arr, mask, info = loader(it)
        except Exception as e:  # noqa: BLE001
            skipped.append(f"{it['original_name']}: {type(e).__name__}")
            continue
        sensor = (it.get("provided") or {}).get("sensor") or "sensor no proporcionado"
        profile = f"{it['fmt']} · {arr.dtype} · {arr.shape[0]} banda(s) · {sensor}"
        for b in range(arr.shape[0]):
            v = arr[b][~mask] if mask.any() else arr[b].ravel()
            v = v[np.isfinite(v.astype(np.float64))] if v.dtype.kind == "f" else v
            if v.size == 0:
                continue
            s = rng.choice(v, size=min(sample, v.size), replace=False).astype(np.float64)
            q = np.percentile(s, [2, 25, 50, 75, 98])
            per_image.append({"imagen": it["original_name"], "perfil": profile, "banda": b + 1, "pixeles_validos_reducida": int(v.size),
                              "pixeles_muestreados": int(s.size), "factor_reduccion": info.get("factor_reduccion", 1),
                              "minimo": float(s.min()), "p02": float(q[0]), "p25": float(q[1]), "mediana": float(q[2]), "media": float(s.mean()),
                              "p75": float(q[3]), "p98": float(q[4]), "maximo": float(s.max()), "desv_estandar": float(s.std(ddof=1)) if s.size > 1 else 0.0})
            key = (profile, b + 1)
            hist.setdefault(key, []).append(s)
    hists = []
    for (profile, band), arrays in hist.items():
        allv = np.concatenate(arrays)
        lo, hi = (0, 255) if "uint8" in profile else (float(allv.min()), float(allv.max()) if allv.max() > allv.min() else float(allv.min()) + 1)
        counts, edges = np.histogram(allv, bins=64, range=(lo, hi))
        hists.append({"perfil": profile, "banda": band, "conteos": counts.tolist(), "bordes": edges.round(4).tolist(), "n_imagenes": len(arrays)})
    n_img = len({r["imagen"] for r in per_image})
    return {"por_banda": per_image, "histogramas": hists, "omitidas": skipped,
            "metodo": {"semilla": seed, "muestra_por_banda": sample, "max_imagenes": max_images,
                       "lectura": "versión reducida (lado ≤ 1024 px, vecino más cercano), excluyendo no-dato/transparencia"},
            **nota("distribución de los valores digitales por banda, agrupada por perfil radiométrico.", "píxel muestreado dentro de cada imagen y banda",
                   f"{n_img} imagen(es); hasta {sample:,} píxeles por banda (semilla {seed})".replace(",", " "),
                   "mínimo, percentiles 2/25/50/75/98, media, máximo y desviación estándar",
                   "Describe el rango y la forma de los valores de cada banda; perfiles distintos no se mezclan.",
                   "Los píxeles vecinos están autocorrelacionados (no son observaciones independientes) y los valores digitales no son reflectancia "
                   "sin metadatos de calibración; no se infiere sequía, caudal ni disponibilidad hídrica del color.",
                   "Ayuda a detectar imágenes saturadas, vacías o con escalas incompatibles antes de cualquier análisis.")}
