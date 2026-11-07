"""Genera tablas Markdown con los resultados REALES de los experimentos finalizados (lee resultados.json).

Uso: python scripts/resumen_resultados.py > docs/_resultados_experimentos.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sqlalchemy import select  # noqa: E402

from backend.core.database import session_scope  # noqa: E402
from backend.models.entities import Experiment  # noqa: E402
from ml.algorithms.individual import LABELS  # noqa: E402
from ml.preprocessing.features import FEATURE_LABELS  # noqa: E402


def f(v, d=3):
    return "—" if v is None else (f"{v:.{d}f}" if isinstance(v, float) else str(v))


def main():
    with session_scope() as db:
        exps = db.execute(select(Experiment).where(Experiment.status == "FINALIZADO").order_by(Experiment.id)).scalars().all()
        exps = [(e.id, e.name, e.results_path, e.dataset_version_id) for e in exps]
    for eid, name, path, dv in exps:
        r = json.loads(Path(path).read_text(encoding="utf-8"))
        m, sec, win = r["metrica_principal"], r["metrica_secundaria"], r["seleccion"]["ganador"]
        d = r["datos"]
        print(f"\n### Experimento {eid} – {name} ({r['tarea']}, horizonte {r['horizonte_meses']} mes(es); dataset versión {dv})\n")
        print(f"Entrenamiento {d['periodo_entrenamiento'][0]}–{d['periodo_entrenamiento'][1]} ({d['filas_entrenamiento']} filas); "
              f"prueba {d['periodo_prueba'][0]}–{d['periodo_prueba'][1]} ({d['filas_prueba']} filas); estaciones: {', '.join(d['estaciones'])}; "
              f"prevalencia de sequía en prueba {d['prevalencia_sequia_prueba']:.1%}; Optuna {r['configuracion']['n_trials']} ensayos; "
              f"{len(d['pliegues_cv'])} pliegues; duración {r['duracion_total_s'] / 60:.1f} min.\n")
        keys = ["rmse", "mae", "sesgo", "r2", "skill_vs_persistencia", "skill_vs_climatologia"] if r["tarea"] == "regresion" else \
            ["average_precision", "auc_roc", "mcc", "f1", "recall", "especificidad", "balanced_accuracy", "brier", "ece"]
        print(f"| Modelo | {m} CV (media ± de) | " + " | ".join(f"{k} prueba" for k in keys) + f" | IC95 {m} prueba | Entren. (s) |")
        print("|" + "---|" * (len(keys) + 4))
        for n, x in r["modelos"].items():
            ci = x["prueba_ic95"][m]
            mark = " **(ganador)**" if n == win else ""
            print(f"| {LABELS[n]}{mark} | {x['cv_media']:.3f} ± {x['cv_desv']:.3f} | " + " | ".join(f(x["prueba_metricas"].get(k)) for k in keys)
                  + f" | [{f(ci[0])}, {f(ci[1])}] | {x['train_time_s']:.1f} |")
        for b in ("persistencia", "climatologia"):
            x = r["referencias"].get(f"{b}_prueba", {})
            ci = (r["referencias"].get(f"{b}_prueba_ic95") or {}).get(m) or [None, None]
            print(f"| {LABELS[b]} | — | " + " | ".join(f(x.get(k)) for k in keys) + f" | [{f(ci[0])}, {f(ci[1])}] | — |")
        print(f"\n**Selección:** {r['seleccion']['etiqueta_ganador']}. " + " ".join(r["seleccion"]["notas"]))
        crit = sorted(r["seleccion"]["criterios"], key=lambda c: -c["puntaje"])
        print("Puntajes multicriterio (CV): " + "; ".join(f"{LABELS[c['modelo']]} {c['puntaje']:.3f}" for c in crit) + ".")
        fr = r["pruebas_estadisticas"]["friedman"].get("friedman", {})
        print(f"\n**Friedman** (pliegues): χ² = {f(fr.get('estadistico'), 2)}, p = {f(fr.get('p_valor'), 4)}.")
        dm = r["pruebas_estadisticas"]["diebold_mariano_cv"]
        sig = [k for k, v in dm.items() if v["p_ajustado_holm"] < 0.05]
        print(f"**Diebold–Mariano (CV, Holm):** {len(sig)} de {len(dm)} pares significativos: " + (", ".join(sig) if sig else "ninguno") + ".")
        wv = dm.get(f"{win} vs persistencia")
        if wv:
            print(f"Ganador vs. persistencia (CV): DM = {f(wv['estadistico'], 2)}, p Holm = {f(wv['p_ajustado_holm'], 4)}.")
        dmt = r["pruebas_estadisticas"]["diebold_mariano_prueba"].get(f"{win} vs persistencia")
        if dmt:
            print(f"Ganador vs. persistencia (prueba): DM = {f(dmt['estadistico'], 2)}, p Holm = {f(dmt['p_ajustado_holm'], 4)}.")
        if "mcnemar_cv" in r["pruebas_estadisticas"]:
            mc = r["pruebas_estadisticas"]["mcnemar_cv"]
            print(f"**McNemar (CV, Holm):** {sum(v['p_ajustado_holm'] < 0.05 for v in mc.values())} de {len(mc)} pares con tasas de error distintas.")
        of = r["sobreajuste"][win]
        print(f"\n**Sobreajuste ({LABELS[win]}):** entrenamiento {f(of['entrenamiento'])}, CV {f(of['cv'])}, prueba {f(of['prueba'])}.")
        rb = r["robustez"]
        print("**Robustez (" + m + " del ganador):** " + "; ".join(f"{k}: {f(v[win])}" for k, v in rb.items()) + ".")
        ex = r["explicabilidad"]
        top = ", ".join(f"{FEATURE_LABELS.get(i['variable'], i['variable'])} ({i['media_abs_shap']:.3f})" for i in ex["shap_global"]["importancia"][:5])
        es = ex["estabilidad_shap"]
        print(f"\n**Explicabilidad ({ex['shap_global']['metodo']}):** variables principales: {top}. "
              f"Estabilidad: τ Kendall = {es['kendall_tau_media']:.2f}, Jaccard top-10 = {es['jaccard_top10_media']:.2f}; "
              f"Jaccard LIME top-5 entre semillas = {ex['ejemplo_local']['estabilidad_lime_jaccard_top5']:.2f}.")
        if r.get("intervalos_conformales"):
            ic = r["intervalos_conformales"]
            print(f"**Incertidumbre:** intervalo 80 % = ±{ic['q80']:.2f}, 95 % = ±{ic['q95']:.2f} (SPI); cobertura en prueba "
                  f"{ic['cobertura_prueba_80']:.1%} y {ic['cobertura_prueba_95']:.1%}.")
        if r.get("transferencia_loso"):
            lo = r["transferencia_loso"]
            print("**Transferencia LOSO (" + m + "):** " + "; ".join(f"{x['estacion_excluida']} {x[m]:.3f}" for x in lo) + ".")
        est = r["errores"]["por_estacion"]
        k = "rmse" if r["tarea"] == "regresion" else "exactitud"
        print("**Desempeño por estación (prueba, " + k + "):** " + "; ".join(f"{x['station_code']} {x[k]:.3f}" for x in est) + ".")


if __name__ == "__main__":
    main()
