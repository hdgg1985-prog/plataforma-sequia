"""Compara, en el MISMO periodo no visto por ninguno (2022–2024), el modelo en producción (entrenado hasta 2014) con
el ganador del reentrenamiento (entrenado hasta 2021). No publica ni cambia ningún modelo.

  python scripts/comparar_reentreno.py [--desde 2022-01-01]

* Cada modelo construye sus variables con su propio FeatureBuilder (como operaría en producción) y se califica:
  - contra su propio objetivo (SPI-3 calibrado en su periodo de referencia), y
  - contra un objetivo COMÚN: SPI-3 calibrado 1981–2021 (el del reentrenamiento), para comparar en la misma escala.
* Diebold–Mariano (HAC + HLN) y bootstrap de bloques sobre la pérdida por fecha contra el objetivo común.
* Artefactos cargados sólo tras verificar su SHA-256 contra el registro (load_bundle).
Salida: artifacts/reentreno/comparacion.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402

TASKS = [("regresion", 1), ("regresion", 3), ("clasificacion", 1)]
PREFIX = "reentrenamiento-1981-2021-"


def _versions(db, task, h):
    from sqlalchemy import select

    from backend.models.entities import Experiment, MLModel, ModelVersion
    prod = db.execute(select(ModelVersion).join(MLModel).where(MLModel.task == task, MLModel.horizon == h,
                                                               ModelVersion.stage == "produccion")).scalar()
    exp = db.execute(select(Experiment).where(Experiment.name == f"{PREFIX}{task}-h{h}", Experiment.status == "FINALIZADO")
                     .order_by(Experiment.id.desc())).scalars().first()
    new = None if exp is None else db.execute(select(ModelVersion).where(ModelVersion.experiment_id == exp.id,
                                                                          ModelVersion.is_winner.is_(True))).scalar()
    return prod, new, exp


def _predict(bundle, obs, desde):
    tab = bundle["feature_builder"].transform(obs)
    tab = tab[(tab["date"] >= pd.Timestamp(desde))].dropna(subset=["y_spi3", "spi3"]).reset_index(drop=True)
    X = tab[bundle["features"]]
    if bundle["task"] == "regresion":
        tab["pred"] = bundle["model"].predict(X)
    else:
        tab["pred"] = bundle["model"].predict_proba(X)[:, 1]
    return tab[["station_code", "date", "y_spi3", "y_drought", "pred"]]


def _metrics(task, y_spi, y_bin, p, thr):
    ok = np.isfinite(p) & np.isfinite(y_spi)
    y_spi, y_bin, p = y_spi[ok], y_bin[ok], p[ok]
    if task == "regresion":
        yb, pb = y_spi <= -1, p <= -1
        h, mi, fa = (yb & pb).sum(), (yb & ~pb).sum(), (~yb & pb).sum()
        return {"n": int(len(p)), "rmse": float(np.sqrt(np.mean((p - y_spi) ** 2))), "mae": float(np.mean(np.abs(p - y_spi))),
                "r": float(np.corrcoef(p, y_spi)[0, 1]), "pod_sequia": float(h / (h + mi)) if h + mi else None,
                "far_sequia": float(fa / (h + fa)) if h + fa else None, "meses_sequia": int(h + mi)}
    pr = p >= (thr if thr is not None else 0.5)
    yb = y_bin.astype(bool)
    h, mi, fa = (yb & pr).sum(), (yb & ~pr).sum(), (~yb & pr).sum()
    two = len(np.unique(yb)) == 2
    return {"n": int(len(p)), "average_precision": float(average_precision_score(yb, p)) if two else None,
            "roc_auc": float(roc_auc_score(yb, p)) if two else None, "prevalencia": float(yb.mean()),
            "pod_sequia": float(h / (h + mi)) if h + mi else None, "far_sequia": float(fa / (h + fa)) if h + fa else None,
            "meses_sequia": int(h + mi)}


def main(desde: str) -> int:
    from backend.core.database import session_scope
    from backend.services.datasets import active_version, load_observations
    from ml.algorithms.individual import LABELS
    from ml.evaluation.nested_eval import block_bootstrap_ci, diebold_mariano
    from ml.inference.predictor import load_bundle
    out = {"periodo_comparacion_desde": desde, "objetivo_comun": "SPI-3 calibrado 1981–2021 (reentrenamiento)", "tareas": []}
    with session_scope() as db:
        dv = active_version(db)
        obs = load_observations(db, dv.id)
        out["dataset"] = f"{dv.dataset.name} v{dv.version}"
        jobs = [(t, h, *_versions(db, t, h)) for t, h in TASKS]
        jobs = [(t, h, (p.id, p.artifact_path, p.sha256, p.model.algorithm, p.version, p.experiment_id) if p else None,
                 (n.id, n.artifact_path, n.sha256, n.model.algorithm, n.version, n.experiment_id) if n else None) for t, h, p, n, _ in jobs]
    for task, h, prod, new in jobs:
        row = {"tarea": task, "horizonte": h}
        if not prod or not new:
            row["estado"] = "falta el modelo en producción o el reentrenado"
            out["tareas"].append(row)
            continue
        bp, bn = load_bundle(prod[1], prod[2]), load_bundle(new[1], new[2])
        pp, pn = _predict(bp, obs, desde), _predict(bn, obs, desde)
        m = pp.merge(pn, on=["station_code", "date"], suffixes=("_prod", "_new"))
        ys, yb = m["y_spi3_new"].to_numpy(float), m["y_drought_new"].to_numpy(float)       # objetivo común
        row.update({
            "produccion": {"version_id": prod[0], "algoritmo": LABELS.get(prod[3], prod[3]), "version": prod[4], "experimento": prod[5],
                           "entrenado_hasta": bp.get("test_start"),
                           "objetivo_propio": _metrics(task, pp["y_spi3"].to_numpy(float), pp["y_drought"].to_numpy(float), pp["pred"].to_numpy(float), bp.get("threshold")),
                           "objetivo_comun": _metrics(task, ys, yb, m["pred_prod"].to_numpy(float), bp.get("threshold"))},
            "reentrenado": {"version_id": new[0], "algoritmo": LABELS.get(new[3], new[3]), "version": new[4], "experimento": new[5],
                            "entrenado_hasta": bn.get("test_start"),
                            "objetivo_comun": _metrics(task, ys, yb, m["pred_new"].to_numpy(float), bn.get("threshold"))},
            "filas_comunes": int(len(m)), "periodo": [str(m["date"].min().date()), str(m["date"].max().date())]})
        if task == "regresion":
            la, lb = (m["pred_prod"] - ys) ** 2, (m["pred_new"] - ys) ** 2
        else:
            la, lb = (m["pred_prod"] - yb) ** 2, (m["pred_new"] - yb) ** 2                  # Brier
        la, lb = la.groupby(m["date"]).mean(), lb.groupby(m["date"]).mean()
        dm, bs = diebold_mariano(la, lb, h), block_bootstrap_ci(la - lb, h)
        row["prueba"] = {"perdida": "error cuadrático" if task == "regresion" else "Brier", "perdida_produccion": float(la.mean()),
                         "perdida_reentrenado": float(lb.mean()), "dif_media_prod_menos_nuevo": bs.get("media"), "ic95": bs.get("ic95"),
                         "dm": dm.get("estadistico"), "p": dm.get("p"), "n_fechas": dm.get("n_fechas"),
                         "conclusion": ("sin diferencia significativa" if dm.get("p") is None or dm["p"] >= 0.05 else
                                        "el reentrenado pronostica mejor" if la.mean() > lb.mean() else "el de producción pronostica mejor")}
        out["tareas"].append(row)
        print(json.dumps(row, ensure_ascii=False, default=str, indent=1))
    d = ROOT / "artifacts" / "reentreno"
    d.mkdir(parents=True, exist_ok=True)
    (d / "comparacion.json").write_text(json.dumps(out, ensure_ascii=False, default=str, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--desde", default="2022-01-01")
    sys.exit(main(ap.parse_args().desde))
