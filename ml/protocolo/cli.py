"""Ejecución del protocolo 70/15/15 en un proceso aparte (lo lanza ``backend.services.protocolo``).

    python -m ml.protocolo.cli ejecutar --run-id <uuid> --dir artifacts/protocolo/<uuid>

Lee ``config.json`` de la carpeta, carga las versiones de datos por su ID (sin datos ni credenciales en la línea de
comandos), construye la tabla del sistema D, ejecuta el protocolo y deja:
    events.jsonl         progreso (una línea JSON por evento)
    tabla_modelado.csv   tabla usada (con su .meta.json)
    resultados/          artefactos del protocolo (resumen.json, CSV, modelos)
    bundles/<m>.joblib   artefactos en el formato de la plataforma (Predicción y Monitoreo)
    resultado.json       estado final y resumen compacto
Códigos de salida: 0 completado · 1 fallido · 3 cancelado (archivo CANCELAR en la carpeta).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import joblib
import numpy as np


class Cancelado(Exception):
    pass


def _evento(d: Path, **e) -> None:
    e["t"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    with open(d / "events.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(e, ensure_ascii=False, default=str) + "\n")


def config_protocolo(cfg: dict, carpeta: Path, predictores: list[str]):
    from .espacios import espacios_desde_tabla, espacios_por_defecto
    from .flujo import ConfigProtocolo
    from .particion import ConfigParticion
    from .validacion import ConfigCV
    p = ConfigParticion(**{k: v for k, v in (cfg.get("particion") or {}).items() if k in ConfigParticion.__dataclass_fields__})
    cv = ConfigCV(**{k: v for k, v in (cfg.get("cv") or {}).items() if k in ConfigCV.__dataclass_fields__})
    esp = espacios_desde_tabla(cfg["tabla_espacios"]) if cfg.get("tabla_espacios") else espacios_por_defecto()
    c = ConfigProtocolo(predictores=predictores, particion=p, cv=cv, espacios=esp)
    for k in ("modelos", "ensayos", "semilla", "seleccion", "n_bootstrap", "bloque_bootstrap", "shap", "sensibilidad_loso",
              "semillas_extra", "reentrenar_con_validacion", "etiqueta"):
        if k in cfg:
            setattr(c, k, cfg[k])
    c.carpeta_fija = str(carpeta)
    return c


def bundle_plataforma(nombre: str, modelo, fb, X: "pd.DataFrame", calib: dict, resumen: dict, cfg: dict) -> dict:
    """Artefacto con las claves que usan ``ml.inference.predictor`` y ``ml.monitoring.drift``."""
    from ml.preprocessing.features import FEATURES
    from .espacios import ETIQUETAS
    semilla = int(cfg.get("semilla", 42))
    ref = {f: {"q": np.nanquantile(X[f], np.linspace(0, 1, 11)).tolist(), "media": float(np.nanmean(X[f])),
               "sd": float(np.nanstd(X[f]))} for f in FEATURES}
    mv = resumen["metricas_validacion"][nombre]
    return {"model": modelo, "algorithm": f"protocolo_{nombre}", "etiqueta": f"Protocolo 70/15/15 – {ETIQUETAS[nombre]}",
            "task": "regresion", "horizon": int(resumen["particion"]["config"]["horizonte"]), "features": FEATURES,
            "feature_builder": fb, "threshold": None, "conformal": {"q80": calib["q80"], "q95": calib["q95"]},
            "background": X.sample(min(200, len(X)), random_state=semilla),
            "train_sample": X.sample(min(1000, len(X)), random_state=semilla), "reference_stats": ref,
            "cv_primary": float(np.mean(resumen["modelos"][nombre]["rmse_cv_pliegues"])), "cv_mae": mv.get("mae"),
            "primary": "rmse", "test_start": resumen["particion"]["prueba"]["inicio"],
            "protocolo": {"run_id": cfg.get("run_id"), "fin_ajuste_spi": cfg.get("_fin_ajuste_spi"),
                          "sigma": calib["sigma"], "metricas_validacion": mv,
                          "metricas_prueba": resumen["metricas_prueba"][nombre]}}


def resumen_compacto(R: dict) -> dict:
    g = R["ganador"]
    filas = []
    for m in R["modelos"]:
        pt = R["metricas_prueba"][m]
        fila = {"modelo": m, "rmse_cv": float(np.mean(R["modelos"][m]["rmse_cv_pliegues"])),
                "rmse_validacion": R["metricas_validacion"][m]["rmse"], "rmse_prueba": pt["rmse"], "r2_propio": pt.get("r2"),
                "ss_prueba": pt["ss_climatologia"], "ss_ic95": pt.get("ss_ic95"), "auc": pt.get("auc"),
                "bss": pt.get("bss"), "adoptable": R["adopcion"][m]["cumple_regla"]}
        pj = (R.get("metricas_prueba_juez") or {}).get(m)
        if pj:   # habilidad real (contra el juez)
            fila.update({"rmse_juez": pj["rmse"], "r_juez": pj.get("r_pearson"), "ss_juez": pj["ss_climatologia"],
                         "ss_juez_ic95": pj.get("ss_ic95")})
        filas.append(fila)
    return {"ganador": g, "criterio": R["criterio_seleccion"], "notas": R.get("notas_seleccion", []), "tabla": filas,
            "adopcion_base": R.get("adopcion_base"), "n_pares_juez": R.get("n_pares_juez"),
            "particion": {k: R["particion"][k] for k in ("entrenamiento", "validacion", "prueba", "brecha_meses")},
            "friedman_cv": R.get("friedman_cv"), "duracion_min": R.get("duracion_min")}


def ejecutar(run_id: str, d: Path) -> int:
    from ml.preprocessing.features import FEATURES
    from .flujo import ejecutar as ejecutar_protocolo
    from .particion import ConfigParticion
    from .registro import guardar_json, sha256_archivo
    from .sistema import cargar_desde_bd, preparar_tabla
    cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
    cfg["run_id"] = run_id

    def progreso(f, msg):
        if (d / "CANCELAR").exists():
            raise Cancelado("cancelado por el usuario")
        _evento(d, tipo="progreso", fraccion=round(float(f), 4), mensaje=msg)

    try:
        _evento(d, tipo="inicio", run_id=run_id)
        progreso(0.0, "Cargando las versiones de datos")
        obs = cargar_desde_bd(int(cfg["version_entrada"]), cfg.get("version_objetivo"), cfg.get("fin_periodo"),
                              cfg.get("version_juez"))
        cp = ConfigParticion(**{k: v for k, v in cfg["particion"].items() if k in ConfigParticion.__dataclass_fields__})
        progreso(0.005, "Construyendo la tabla del sistema (SPI ajustado solo con el entrenamiento)")
        tabla, fb, meta = preparar_tabla(obs, cp)
        cfg["_fin_ajuste_spi"] = meta["fin_ajuste_spi"]
        tabla.to_csv(d / "tabla_modelado.csv", index=False, date_format="%Y-%m-%d")
        meta["sha256_tabla"] = sha256_archivo(d / "tabla_modelado.csv")
        guardar_json(meta, d / "tabla_modelado.meta.json")
        _evento(d, tipo="tabla", **{k: meta[k] for k in ("fin_ajuste_spi", "filas", "puntos")})
        c = config_protocolo(cfg, d / "resultados", FEATURES)
        r = ejecutar_protocolo(tabla, c, progreso=progreso)
        R = r["resumen"]
        progreso(0.99, "Preparando los artefactos para Predicción y Monitoreo")
        (d / "bundles").mkdir(exist_ok=True)
        bundles = {}
        for m, mod in r["modelos"].items():
            p = d / "bundles" / f"{m}.joblib"
            joblib.dump(bundle_plataforma(m, mod, fb, r["X_ajuste"], R["calibracion"][m], R, cfg), p, compress=3)
            bundles[m] = {"ruta": str(p), "sha256": sha256_archivo(p)}
        out = {"estado": "completado", "run_id": run_id, "resumen": resumen_compacto(R), "bundles": bundles,
               "carpeta_resultados": str(d / "resultados"), "fin_ajuste_spi": meta["fin_ajuste_spi"],
               "sha256_tabla": meta["sha256_tabla"], "versiones": R["versiones"]}
        guardar_json(out, d / "resultado.json")
        _evento(d, tipo="fin", estado="completado", ganador=R["ganador"])
        return 0
    except Cancelado as e:
        guardar_json({"estado": "cancelado", "run_id": run_id, "motivo": str(e)}, d / "resultado.json")
        _evento(d, tipo="fin", estado="cancelado")
        return 3
    except Exception as e:  # noqa: BLE001 – el detalle queda en stderr.log
        traceback.print_exc()
        guardar_json({"estado": "fallido", "run_id": run_id, "error": f"{type(e).__name__}: {e}"[:2000]}, d / "resultado.json")
        _evento(d, tipo="fin", estado="fallido", error=f"{type(e).__name__}: {e}"[:500])
        return 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="ml.protocolo.cli")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("ejecutar")
    e.add_argument("--run-id", required=True)
    e.add_argument("--dir", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "ejecutar":
        return ejecutar(a.run_id, Path(a.dir))
    return 2


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    import warnings
    warnings.filterwarnings("ignore")
    sys.exit(main())
