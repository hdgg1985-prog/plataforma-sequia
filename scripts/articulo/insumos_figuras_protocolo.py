"""Prepara los insumos con que figs_v2.py vuelve a dibujar las figuras 3, 4, II.2, II.3 y II.4 con los resultados del
protocolo 70/15/15 (sin tocar los análisis que no cambiaron: fuentes, terciles y caudal).

Uso: .venv/Scripts/python.exe scripts/articulo/insumos_figuras_protocolo.py <carpeta_insumos>
Crea <carpeta_insumos>/artifacts/articulo/{resultados_articulo.json, serie_prueba_h1.csv, confiabilidad_prob_D_h1.csv,
roc_prob_D_h1.csv}, con la misma estructura que esperaba figs_v2.py.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "articulo"))
from resumir_protocolo import cargar_ejecuciones  # noqa: E402

from ml.preprocessing.features import FEATURE_LABELS  # noqa: E402
from ml.protocolo import estadistica as E  # noqa: E402
from ml.protocolo import metricas as M  # noqa: E402
from ml.protocolo.particion import ConfigParticion, particion_temporal  # noqa: E402


def main(dest: Path):
    out = dest / "artifacts" / "articulo"
    out.mkdir(parents=True, exist_ok=True)
    viejo = json.loads((ROOT / "artifacts/articulo/resultados_articulo.json").read_text(encoding="utf-8"))
    ej = cargar_ejecuciones()
    R = json.loads(json.dumps(viejo))
    for h in (1, 3):
        for s in ("NASA", "B", "D"):
            Re = ej[f"sistema_{s}_h{h}"]["R"]
            g = Re["ganador"]
            dst = R["sistemas"][f"h{h}"]["sistemas"][s]
            dst.update({"ganador": g, "propio_skill_mse_clim": Re["metricas_prueba"][g]["ss_climatologia"],
                        "propio_r2": Re["metricas_prueba"][g]["r2"],
                        "skill_mse_clim": Re["metricas_prueba_juez"][g]["ss_climatologia"],
                        "skill_mse_clim_ic95": Re["metricas_prueba_juez"][g]["ss_ic95"],
                        "n": Re.get("n_pares_juez")})
    eD, eN = ej["sistema_D_h1"], ej["sistema_NASA_h1"]
    RD = eD["R"]
    g = RD["ganador"]
    cal = RD["calibracion"][g]
    imp = pd.read_csv(eD["dir"] / "shap_importancia.csv", index_col=0).iloc[:, 0].head(12)
    R["modelos_D_h1"]["ganador"] = g
    R["modelos_D_h1"]["conformal"]["q80"] = cal["q80"]
    R["modelos_D_h1"]["shap"] = [{"variable": v, "etiqueta": FEATURE_LABELS.get(v, v), "media_abs_shap": float(x)}
                                 for v, x in imp.items()]
    # series de prueba (D y NASA contra el juez)
    pD = pd.read_csv(eD["dir"] / "predicciones_prueba.csv", parse_dates=["date", "target_date"])
    pN = pd.read_csv(eN["dir"] / "predicciones_prueba.csv", parse_dates=["date", "target_date"])
    gN = eN["R"]["ganador"]
    ser = pD[["_grupo", "date", "target_date", "y_juez", f"pred_{g}"]].rename(
        columns={"_grupo": "station_code", "y_juez": "y_ref", f"pred_{g}": "pred_D"})
    ser = ser.merge(pN[["_grupo", "date", f"pred_{gN}"]].rename(columns={"_grupo": "station_code", f"pred_{gN}": "pred_NASA"}),
                    on=["station_code", "date"], how="inner")
    ser.to_csv(out / "serie_prueba_h1.csv", index=False)
    # probabilidad de sequía del sistema D a 1 mes (contra el juez)
    d = pD.dropna(subset=["y_juez"]).reset_index(drop=True)
    p = M.prob_sequia(d[f"pred_{g}"], cal["sigma"])
    o = (d["y_juez"] <= -1).astype(int).to_numpy()
    tabla = pd.read_csv(eD["dir"].parent / "tabla_modelado.csv", parse_dates=["date", "target_date"])
    part = particion_temporal(tabla, ConfigParticion(horizonte=1))
    tr = tabla.iloc[part.entrenamiento].assign(_grupo=lambda x: x["station_code"])
    pref = M.frecuencia_climatologica(tr, d, "_grupo", col_obj="y_juez")
    d = d.assign(_p=p, _o=o, _pref=pref)
    bss = M.bss(p, o, pref)
    ic = E.bootstrap_bloques(d, lambda x: M.bss(x["_p"], x["_o"], x["_pref"]), 1000, 12, semilla=42)
    clases = pd.qcut(pd.Series(p).rank(method="first"), 8, labels=False)
    rel = pd.DataFrame({"p": p, "o": o, "c": clases}).groupby("c").agg(p_media=("p", "mean"), frecuencia=("o", "mean"),
                                                                       n=("o", "size"))
    rel.to_csv(out / "confiabilidad_prob_D_h1.csv", index=False)
    fpr, tpr, _ = roc_curve(o, p)
    pd.DataFrame({"fpr": fpr, "tpr": tpr}).to_csv(out / "roc_prob_D_h1.csv", index=False)
    pj = RD["metricas_prueba_juez"][g]
    R["probabilidad_D_h1"].update({"sigma": cal["sigma"], "q80": cal["q80"], "bss": bss, "bss_ic95": list(ic),
                                   "auc": pj["auc"], "brier": pj["brier"], "prevalencia": float(o.mean()),
                                   "clases_p_media": rel["p_media"].round(3).tolist(),
                                   "clases_frecuencia": rel["frecuencia"].round(3).tolist()})
    R["nota"] = "Resultados del protocolo 70/15/15 (28 nov 2026) para sistemas y modelos; fuentes, terciles y caudal sin cambios."
    (out / "resultados_articulo.json").write_text(json.dumps(R, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print(json.dumps({"bss": bss, "bss_ic95": ic, "auc": pj["auc"], "clases_p": R["probabilidad_D_h1"]["clases_p_media"],
                      "clases_o": R["probabilidad_D_h1"]["clases_frecuencia"], "q80": cal["q80"], "sigma": cal["sigma"],
                      "filas_serie": len(ser)}, ensure_ascii=False, default=float))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
