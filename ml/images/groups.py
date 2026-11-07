"""Validación de grupos de imágenes y prevención de fuga entre particiones.

«Grupo» = conjunto explícito de imágenes relacionadas (mismo sitio, escena, campaña, fecha de vuelo,
sensor o evento). El criterio lo documenta el usuario en el dataset (``group_criterion``).
Las particiones se preparan o diagnostican por grupo (``GroupShuffleSplit``/``GroupKFold``): ninguna
imagen de un mismo grupo debe quedar en dos particiones si se busca evaluar generalización a grupos nuevos.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ml.images.ingest import hamming
from ml.images.metadata import PARTITIONS, SIN_GRUPO

HETEROGENEOUS_FIELDS = {"license": "licencia", "source": "fuente", "sensor": "sensor", "platform": "plataforma",
                        "site": "sitio", "basin": "cuenca"}
NEAR_DUP_BITS = 5      # distancia de Hamming máxima del dHash para «posible redundancia» (aproximado)
MIN_PER_CLASS = 2


def _active(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["status"].fillna("activa") == "activa"].copy() if "status" in df else df.copy()


def _has(df, col) -> bool:
    return col in df and df[col].notna().any() and (df[col].astype(str).str.strip() != "").any()


def validate_groups(df: pd.DataFrame, max_span_days: int = 366) -> dict:
    """Integridad de grupos. ``df``: una fila por imagen (uid, original_name, group_id, label, partition,
    sha256, dhash, acquired_at y metadatos opcionales)."""
    d = _active(df)
    block, warn, info = [], [], []
    if d.empty:
        return {"bloqueantes": ["El dataset no tiene imágenes activas"], "advertencias": [], "informacion": [],
                "grupos": [], "clases_por_grupo": None, "duplicados_exactos": [], "posibles_redundantes": [],
                "valido": False, "n_imagenes": 0, "n_grupos": 0}
    g = d["group_id"].fillna("").astype(str).str.strip()
    no_group = d[g == ""]
    if len(no_group):
        block.append(f"{len(no_group)} imagen(es) activas sin grupo; asigne un grupo o márquelas como «{SIN_GRUPO}»: "
                     + ", ".join(no_group["original_name"].head(5)) + ("…" if len(no_group) > 5 else ""))
    n_sin = int((g == SIN_GRUPO).sum())
    if n_sin:
        warn.append(f"{n_sin} imagen(es) marcadas expresamente como «{SIN_GRUPO}»: no se podrá controlar su fuga entre particiones")
    d["_g"] = g.replace("", np.nan)
    rows = []
    for gid, sub in d.dropna(subset=["_g"]).groupby("_g"):
        row = {"grupo": gid, "imagenes": len(sub)}
        if "acquired_at" in sub:
            dt = pd.to_datetime(sub["acquired_at"], errors="coerce")
            row["fecha_inicial"] = dt.min().date().isoformat() if dt.notna().any() else "no proporcionado"
            row["fecha_final"] = dt.max().date().isoformat() if dt.notna().any() else "no proporcionado"
            if dt.notna().sum() >= 2 and (dt.max() - dt.min()).days > max_span_days and gid != SIN_GRUPO:
                warn.append(f"Grupo «{gid}»: las fechas abarcan {(dt.max() - dt.min()).days} días; revise si es un solo evento o campaña")
        for col, lab in HETEROGENEOUS_FIELDS.items():
            if col in sub:
                vals = sub[col].dropna().astype(str).str.strip()
                vals = vals[vals != ""]
                row[f"n_{lab}"] = int(vals.nunique())
                if vals.nunique() > 1 and gid != SIN_GRUPO:
                    warn.append(f"Grupo «{gid}»: {lab} heterogénea ({', '.join(sorted(vals.unique())[:4])})"
                                + (" – verifique que las licencias sean compatibles" if col == "license" else ""))
        if _has(sub, "label"):
            row["clases"] = int(sub["label"].dropna().nunique())
        if _has(sub, "partition"):
            parts = sorted(sub["partition"].dropna().unique())
            row["particiones"] = ", ".join(parts)
        if len(sub) == 1 and gid != SIN_GRUPO:
            info.append(f"Grupo «{gid}» tiene una sola imagen")
        rows.append(row)
    # Duplicados exactos (SHA-256) y posibles redundantes (dHash, aproximado)
    dups = []
    for sha, sub in d.groupby("sha256"):
        if len(sub) > 1:
            gs = sorted(sub["_g"].dropna().unique())
            dups.append({"sha256": sha[:16] + "…", "imagenes": ", ".join(sub["original_name"]), "grupos": ", ".join(gs),
                         "comprobacion": "exacta (SHA-256)"})
            (block if len(gs) > 1 else warn).append(
                f"Duplicado exacto en {'grupos distintos (fuga)' if len(gs) > 1 else 'el mismo grupo'}: {', '.join(sub['original_name'])}")
    near = []
    hashes = d.dropna(subset=["dhash"])[["uid", "original_name", "dhash", "_g", "sha256"]].to_dict("records")
    if len(hashes) <= 3000:   # O(n²) acotado
        for i in range(len(hashes)):
            for j in range(i + 1, len(hashes)):
                a, b = hashes[i], hashes[j]
                if a["sha256"] == b["sha256"]:
                    continue
                dist = hamming(a["dhash"], b["dhash"])
                if dist <= NEAR_DUP_BITS:
                    cross = a["_g"] != b["_g"]
                    near.append({"imagen_a": a["original_name"], "imagen_b": b["original_name"], "distancia_dhash": dist,
                                 "grupos": f"{a['_g']} / {b['_g']}", "entre_grupos": bool(cross), "comprobacion": "aproximada (dHash 64 bits)"})
        n_cross = sum(1 for x in near if x["entre_grupos"])
        if n_cross:
            warn.append(f"{n_cross} par(es) de imágenes muy similares en grupos distintos (comprobación aproximada): posible fuga")
    else:
        info.append("Más de 3000 imágenes: la búsqueda de redundancia aproximada se omitió")
    # Clases por grupo
    cls = None
    if _has(d, "label"):
        cls = (d.dropna(subset=["_g"]).assign(label=d["label"].fillna("sin etiqueta"))
               .pivot_table(index="_g", columns="label", values="uid", aggfunc="count", fill_value=0)
               .reset_index().rename(columns={"_g": "grupo"}))
        cls.columns = [str(c) for c in cls.columns]
        missing_lab = int(d["label"].isna().sum())
        if missing_lab:
            warn.append(f"{missing_lab} imagen(es) sin etiqueta")
    else:
        info.append("No hay etiquetas asignadas: la validación de clases NO se realizó")
    # Partición: grupos en más de una partición
    if _has(d, "partition"):
        span = d.dropna(subset=["_g", "partition"]).groupby("_g")["partition"].nunique()
        leak = span[span > 1]
        for gid in leak.index:
            if gid != SIN_GRUPO:
                block.append(f"Fuga: el grupo «{gid}» aparece en varias particiones")
        nopart = int(d["partition"].isna().sum())
        if nopart:
            warn.append(f"{nopart} imagen(es) sin partición asignada")
    return {"bloqueantes": block, "advertencias": warn, "informacion": info, "grupos": rows,
            "clases_por_grupo": cls.to_dict("records") if cls is not None else None,
            "duplicados_exactos": dups, "posibles_redundantes": near[:200], "valido": not block,
            "n_imagenes": int(len(d)), "n_grupos": int(d["_g"].nunique())}


def propose_partition(df: pd.DataFrame, proportions=(0.7, 0.15, 0.15), seed: int = 42) -> pd.Series:
    """Asigna entrenamiento/validación/prueba por GRUPO con dos ``GroupShuffleSplit`` sucesivos.
    Las imágenes «SIN_GRUPO» se tratan cada una como su propio grupo (no se garantiza ausencia de fuga)."""
    from sklearn.model_selection import GroupShuffleSplit
    d = _active(df).reset_index(drop=True)
    g = d["group_id"].fillna("").astype(str).str.strip()
    groups = np.where((g == "") | (g == SIN_GRUPO), "__img__" + d["uid"].astype(str), g)
    n_groups = len(set(groups))
    if n_groups < 3:
        raise ValueError(f"Se necesitan al menos 3 grupos para una partición en tres conjuntos (hay {n_groups})")
    tr, va, te = proportions
    if min(tr, va, te) <= 0 or abs(tr + va + te - 1) > 1e-6:
        raise ValueError("Las proporciones deben ser positivas y sumar 1")
    idx = np.arange(len(d))
    gss = GroupShuffleSplit(n_splits=1, test_size=te, random_state=seed)
    rest, test = next(gss.split(idx, groups=groups))
    gss2 = GroupShuffleSplit(n_splits=1, test_size=va / (tr + va), random_state=seed)
    tr_i, va_i = next(gss2.split(rest, groups=groups[rest]))
    out = pd.Series("entrenamiento", index=d["uid"].values)
    out.iloc[rest[va_i]] = "validacion"
    out.iloc[test] = "prueba"
    return out


def group_kfold_diagnostic(df: pd.DataFrame, n_splits: int = 5) -> list[dict]:
    """Diagnóstico de validación cruzada por grupos (no modifica las particiones)."""
    from sklearn.model_selection import GroupKFold
    d = _active(df).reset_index(drop=True)
    g = d["group_id"].fillna("").astype(str).str.strip()
    groups = np.where((g == "") | (g == SIN_GRUPO), "__img__" + d["uid"].astype(str), g)
    k = min(n_splits, len(set(groups)))
    if k < 2:
        raise ValueError("Se necesitan al menos 2 grupos para GroupKFold")
    rows = []
    for i, (_, te) in enumerate(GroupKFold(n_splits=k).split(np.arange(len(d)), groups=groups), 1):
        sub = d.iloc[te]
        row = {"pliegue": i, "imagenes_prueba": len(te), "grupos_prueba": int(len(set(groups[te])))}
        if _has(sub, "label"):
            row["clases_prueba"] = int(sub["label"].dropna().nunique())
        rows.append(row)
    return rows


def diagnose_partition(df: pd.DataFrame, partition: pd.Series | None = None) -> dict:
    """Resume una partición (propuesta o guardada) y decide si permite una evaluación válida."""
    d = _active(df).copy()
    if partition is not None:
        d["partition"] = d["uid"].map(partition)
    if not _has(d, "partition"):
        return {"estado": "sin partición", "valida": False, "motivos": ["No hay particiones asignadas"], "tabla": [], "clases": None,
                "grupos_en_varias": []}
    g = d["group_id"].fillna("").astype(str).str.strip().replace("", SIN_GRUPO)
    d["_g"] = g
    motives = []
    tab = []
    total = len(d)
    for p in PARTITIONS:
        sub = d[d["partition"] == p]
        tab.append({"particion": p, "imagenes": len(sub), "proporcion_pct": round(len(sub) / total * 100, 1) if total else 0,
                    "grupos": int(sub.loc[sub["_g"] != SIN_GRUPO, "_g"].nunique())})
        if len(sub) == 0:
            motives.append(f"La partición «{p}» está vacía")
    span = d[d["_g"] != SIN_GRUPO].groupby("_g")["partition"].nunique()
    leak = sorted(span[span > 1].index)
    if leak:
        motives.append(f"{len(leak)} grupo(s) aparecen en más de una partición (fuga)")
    test_groups = next(t["grupos"] for t in tab if t["particion"] == "prueba")
    if 0 < test_groups < 2:
        motives.append("La partición de prueba tiene un solo grupo: la estimación de generalización es muy inestable")
    if int((g == SIN_GRUPO).sum()):
        motives.append("Hay imágenes «SIN_GRUPO»: no se puede descartar fuga por imágenes correlacionadas")
    cls = None
    if _has(d, "label"):
        ct = pd.crosstab(d["label"].fillna("sin etiqueta"), d["partition"]).reindex(columns=list(PARTITIONS), fill_value=0)
        cls = ct.reset_index().rename(columns={"label": "clase"}).to_dict("records")
        for lab, row in ct.iterrows():
            for p in PARTITIONS:
                if row[p] < MIN_PER_CLASS:
                    motives.append(f"Clase «{lab}» con {int(row[p])} imagen(es) en «{p}» (< {MIN_PER_CLASS})")
    else:
        motives.append("Sin etiquetas: no se verificó la representación de clases")
    blocking = bool(leak) or any("vacía" in m for m in motives)
    valid = not blocking and not any(("un solo grupo" in m) or ("Clase" in m) or ("SIN_GRUPO" in m) for m in motives) and cls is not None
    return {"estado": "válida para evaluar generalización a grupos nuevos" if valid else ("inválida (fuga o partición vacía)" if blocking else "exploratoria"),
            "valida": valid, "motivos": motives, "tabla": tab, "clases": cls, "grupos_en_varias": leak}
