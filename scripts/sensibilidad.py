"""Análisis de sensibilidad a la fuente de datos (5 pasos).

  python scripts/sensibilidad.py entrenar --escenario A --tarea regresion [--ensayos 20]
  python scripts/sensibilidad.py todo [--ensayos 20]        # 3 escenarios × 2 tareas en paralelo y luego «evaluar»
  python scripts/sensibilidad.py evaluar

Comparar un dataset NUEVO con los actuales (o reemplazar escenarios): --dataset LETRA="Nombre del dataset" (repetible), p. ej.
  python scripts/sensibilidad.py --dataset D="SENAMHI + ONI – La Libertad" todo --ensayos 10
  python scripts/sensibilidad.py --dataset A="" todo     # un nombre vacío quita el escenario
  python scripts/sensibilidad.py agregar --version-id 7 --ensayos 10   # lo que hace el botón de la app:
      registra el dataset como escenario PERSISTENTE (artifacts/sensibilidad/escenarios_extra.json), entrena sólo
      lo que falta (omite escenarios ya completos con los mismos puntos y ensayos) y vuelve a evaluar todos.
      Estado en artifacts/sensibilidad/ejecucion.json.
El dataset debe estar importado en la plataforma (se usa su última versión) y compartir puntos con los demás.

Paso 1 – configuración fija: misma CV anidada 5×3, modelos, ensayos de Optuna, semilla, horizonte (1 mes), umbral de
         sequía (SPI-3 ≤ −1), regla de umbral y PUNTOS (intersección de las estaciones de los 3 datasets).
Paso 2 – un entrenamiento por escenario y tarea (A: CHIRPS + ERA5 + ONI · B: NASA POWER + ONI · C: ERA5 + ONI).
Paso 3 – referencia común: SPI-3 observado en el pluviómetro de ANA más cercano (≤ 25 km) a cada punto.
Paso 4 – métricas contra el objetivo propio y contra ANA; Diebold–Mariano y bootstrap de bloques entre escenarios.
Paso 5 – orden de los modelos (τ de Kendall), variables más importantes (Jaccard) y detección de sequías observadas.

Salidas en artifacts/sensibilidad/. No modifica la base de datos ni el dataset activo.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = ROOT / "artifacts" / "sensibilidad"
SCENARIOS = {"A": ("CHIRPS + ERA5 + ONI – La Libertad", "principal"),
             "B": ("NASA POWER + ONI – La Libertad", "sensibilidad"),
             "C": ("ERA5 + ONI – La Libertad", "sensibilidad")}
TASKS = {"regresion": ("spi3", "rmse"), "clasificacion": ("riesgo_sequia", "roc_auc")}
FIXED = {"horizon": 1, "seed": 42, "outer_splits": 5, "inner_splits": 3, "model": "comparativo",
         "threshold_rule": "balanced_accuracy", "sampler": "tpe", "pruner": "none", "umbral_sequia": -1.0}
MAX_KM = 50.0          # el SPI (anomalía estandarizada) es espacialmente más coherente que la lluvia cruda
STRICT_KM = 25.0       # control: sólo pares a ≤ 25 km


def _versions() -> dict:
    """Última versión de cada dataset de los escenarios (por nombre, no por id fijo)."""
    from backend.core.database import session_scope
    from backend.models.entities import Dataset, DatasetVersion
    out = {}
    with session_scope() as db:
        for k, (name, _) in SCENARIOS.items():
            ds = db.query(Dataset).filter(Dataset.name == name).one()
            dv = db.query(DatasetVersion).filter(DatasetVersion.dataset_id == ds.id).order_by(DatasetVersion.version.desc()).first()
            out[k] = {"version_id": dv.id, "nombre": f"{name} v{dv.version}", "sha256": dv.sha256}
    return out


def _obs(version_id: int) -> pd.DataFrame:
    from backend.core.database import session_scope
    from backend.services.datasets import load_observations
    with session_scope() as db:
        return load_observations(db, version_id)


def common_stations(vers: dict) -> list[str]:
    sets = [set(_obs(v["version_id"])["station_code"].unique()) for v in vers.values()]
    return sorted(set.intersection(*sets))


def apply_datasets(specs: list[str] | None) -> None:
    """Agrega, reemplaza o quita escenarios: ``LETRA=Nombre`` (nombre vacío = quitar)."""
    for spec in specs or []:
        if "=" not in spec:
            raise SystemExit(f"--dataset espera LETRA=Nombre, recibido: {spec!r}")
        k, name = (x.strip() for x in spec.split("=", 1))
        if not k.isalpha() or len(k) > 2:
            raise SystemExit(f"Letra de escenario no válida: {k!r}")
        if name:
            SCENARIOS[k.upper()] = (name, "sensibilidad")
        else:
            SCENARIOS.pop(k.upper(), None)
    if len(SCENARIOS) < 2:
        raise SystemExit("Se necesitan al menos 2 escenarios para comparar")


_SPECS: list[str] = []


EXTRA = OUT / "escenarios_extra.json"
STATUS = OUT / "ejecucion.json"


def load_extra() -> dict:
    try:
        return json.loads(EXTRA.read_text(encoding="utf-8")) if EXTRA.exists() else {}
    except (OSError, ValueError):
        return {}


def write_status(**kw) -> None:
    cur = {}
    if STATUS.exists():
        try:
            cur = json.loads(STATUS.read_text(encoding="utf-8"))
        except ValueError:
            cur = {}
    cur.update(kw)
    OUT.mkdir(parents=True, exist_ok=True)
    STATUS.write_text(json.dumps(cur, ensure_ascii=False, indent=1, default=str), encoding="utf-8")


def _dataset_args() -> list[str]:
    return [x for s in _SPECS for x in ("--dataset", s)]


def run_dir(esc: str, task: str) -> Path:
    return OUT / f"{esc}_{task}"


def entrenar(a) -> int:
    from ml.nested.cli import parser, train_nested
    vers = _versions()
    st = common_stations(vers)
    v = vers[a.escenario]
    obs = _obs(v["version_id"])
    obs = obs[obs["station_code"].isin(st)].reset_index(drop=True)
    sha = hashlib.sha256(obs.to_csv(index=False).encode()).hexdigest()
    target, metric = TASKS[a.tarea]
    rid = str(uuid.uuid5(uuid.NAMESPACE_URL, f"sensibilidad|{a.escenario}|{a.tarea}|{a.ensayos}|{sha}"))
    args = parser().parse_args(["train-nested", "--source", "spi", "--dataset-id", str(v["version_id"]), "--task", a.tarea, "--target", target,
                                "--horizon", str(FIXED["horizon"]), "--model", FIXED["model"], "--trials", str(a.ensayos),
                                "--seed", str(FIXED["seed"]), "--threshold-rule", FIXED["threshold_rule"]])
    args.primary_metric, args.run_id = metric, rid
    d = run_dir(a.escenario, a.tarea)
    d.mkdir(parents=True, exist_ok=True)
    args.out_dir = str(d)
    (d / "escenario.json").write_text(json.dumps({"escenario": a.escenario, "dataset": v, "estaciones": st, "sha256_filtrado": sha,
                                                  "ensayos": a.ensayos, "fijo": FIXED, "run_id": rid}, ensure_ascii=False, indent=1), encoding="utf-8")
    t0 = time.time()
    code = train_nested(args, obs=obs, sha=sha, freq="MS", synthetic=False, name=f"{v['nombre']} (puntos comunes)")
    print(f"[{a.escenario}/{a.tarea}] código {code} en {(time.time() - t0) / 60:.1f} min", file=sys.stderr)
    return code


def _complete(esc: str, task: str, stations: list[str], ensayos: int) -> bool:
    """¿Existe ya una ejecución completa de este escenario con los mismos puntos y ensayos?"""
    d = run_dir(esc, task)
    if _load_run(esc, task) is None or not (d / "escenario.json").exists():
        return False
    meta = json.loads((d / "escenario.json").read_text(encoding="utf-8"))
    return meta.get("estaciones") == stations and int(meta.get("ensayos", -1)) == int(ensayos)


def todo(a) -> int:
    procs = []
    stations = common_stations(_versions()) if getattr(a, "omitir_completados", False) else None
    for esc in SCENARIOS:
        for task in TASKS:
            if stations is not None and _complete(esc, task, stations, a.ensayos):
                print(f"[{esc}/{task}] ya completo: se reutiliza", flush=True)
                continue
            log = open(OUT / f"log_{esc}_{task}.txt", "w", encoding="utf-8")
            procs.append((esc, task, subprocess.Popen([sys.executable, __file__, *_dataset_args(), "entrenar", "--escenario", esc, "--tarea", task,
                                                       "--ensayos", str(a.ensayos)], stdout=subprocess.DEVNULL, stderr=log)))
    bad = [(e, t, p.wait()) for e, t, p in procs]
    print("Entrenamientos:", bad)
    if any(c != 0 for *_, c in bad):
        return 1
    return evaluar(a)


def agregar(a) -> int:
    """Botón de la app: agrega un dataset REAL como escenario nuevo y compara contra todos los actuales."""
    from datetime import datetime, timezone

    from backend.core.database import session_scope
    from backend.models.entities import DatasetVersion
    t0 = datetime.now(timezone.utc)
    try:
        with session_scope() as db:
            dv = db.get(DatasetVersion, a.version_id)
            if dv is None:
                raise SystemExit("Versión de dataset no encontrada")
            if dv.dataset.is_synthetic:
                raise SystemExit("Los datasets SINTÉTICOS no se usan en el análisis de sensibilidad")
            name = dv.dataset.name
        if name in {n for n, _ in SCENARIOS.values()}:
            letter = next(k for k, (n, _) in SCENARIOS.items() if n == name)
        else:
            letter = next(c for c in "DEFGHIJKLMNOPQRSTUVWXYZ" if c not in SCENARIOS)
            SCENARIOS[letter] = (name, "sensibilidad")
        stations = common_stations(_versions())
        if len(stations) < 3:
            SCENARIOS.pop(letter, None)
            raise SystemExit(f"El dataset comparte sólo {len(stations)} punto(s) con los actuales; se necesitan al menos 3")
        extra = load_extra()
        extra[letter] = name
        EXTRA.write_text(json.dumps(extra, ensure_ascii=False, indent=1), encoding="utf-8")
        write_status(estado="en_curso", escenario=letter, dataset=name, version_id=a.version_id, ensayos=a.ensayos,
                     puntos=stations, inicio=t0, fin=None, mensaje="Entrenando escenarios faltantes")
        a.omitir_completados = True
        code = todo(a)
        write_status(estado="completado" if code == 0 else "error", fin=datetime.now(timezone.utc),
                     mensaje="Análisis completado" if code == 0 else f"Falló algún entrenamiento (código {code}); revise los registros log_*.txt")
        return code
    except SystemExit as e:
        write_status(estado="error", fin=datetime.now(timezone.utc), mensaje=str(e), version_id=a.version_id)
        return 2
    except Exception as e:  # noqa: BLE001
        write_status(estado="error", fin=datetime.now(timezone.utc), mensaje=f"{type(e).__name__}: {e}", version_id=a.version_id)
        raise


def _load_run(esc: str, task: str) -> dict | None:
    d = run_dir(esc, task)
    meta = json.loads((d / "escenario.json").read_text(encoding="utf-8")) if (d / "escenario.json").exists() else None
    if meta is None or not (d / meta["run_id"] / "results.json").exists():
        return None
    res = json.loads((d / meta["run_id"] / "results.json").read_text(encoding="utf-8"))
    return res if res.get("estado") == "completado" else None


def ana_reference():
    from ml.data.ana import catalog, monthly
    from ml.data.stations import STATIONS
    from ml.evaluation import sensitivity as S
    from scripts.validar_fuentes import slug
    cat, series = catalog(ROOT / "datasets" / "raw" / "ana")
    cat = cat[cat["duplicado_de"].isna() & cat["error"].isna() & (cat["tipo_variable"] == "precipitacion")]
    period = pd.date_range("1981-01-01", "2024-12-01", freq="MS")
    gauges, mon = [], []
    for _, m in cat.dropna(subset=["latitud"]).iterrows():
        mo = monthly(series[m["archivo"]], "precipitacion").set_index("date")["valor"].reindex(period)
        if mo.notna().sum() < 120:
            continue
        code = slug(m["estacion"])
        if code in {g["codigo"] for g in gauges}:
            continue
        gauges.append({"codigo": code, "estacion": m["estacion"], "lat": m["latitud"], "lon": m["longitud"], "meses_validos": int(mo.notna().sum())})
        mon.append(pd.DataFrame({"codigo": code, "date": period, "precip_mm": mo.to_numpy()}))
    G = pd.DataFrame(gauges)
    pairs = S.match_gauges(STATIONS, G, MAX_KM)
    ref = S.reference_spi(pd.concat(mon, ignore_index=True))
    return pairs, ref


def evaluar(a=None) -> int:
    from ml.evaluation import sensitivity as S
    OUT.mkdir(parents=True, exist_ok=True)
    pairs, ref = ana_reference()
    pairs.to_csv(OUT / "pareo_puntos_pluviometros.csv", index=False, encoding="utf-8")
    summary = {"escenarios_nombres": {k: v[0] for k, v in SCENARIOS.items()}, "configuracion_fija": FIXED, "referencia": {"fuente": "SPI-3 observado ANA", "max_km": MAX_KM,
                                                          "pareo": pairs.to_dict("records")}, "tareas": {}}
    for task, (_, metric) in TASKS.items():
        runs = {e: _load_run(e, task) for e in SCENARIOS}
        runs = {e: r for e, r in runs.items() if r is not None}
        if len(runs) < 2:
            summary["tareas"][task] = {"estado": f"faltan ejecuciones completas (hay {sorted(runs)})"}
            continue
        df = pd.concat([S.attach_reference(S.tidy_run(r, e), pairs, ref) for e, r in runs.items()], ignore_index=True)
        df.to_csv(OUT / f"predicciones_{task}.csv", index=False, encoding="utf-8", date_format="%Y-%m-%d")
        scores = S.score_table(df, task)
        scores.to_csv(OUT / f"metricas_{task}.csv", index=False, encoding="utf-8")
        near = set(pairs.loc[pairs["aceptado"] & (pairs["distancia_km"] <= STRICT_KM), "punto"])
        strict = S.score_table(df.assign(y_ref=df["y_ref"].where(df["estacion"].isin(near))), task)
        strict.to_csv(OUT / f"metricas_{task}_25km.csv", index=False, encoding="utf-8")
        cv = {e: {m: rec.get("resumen", {}).get(metric, {}).get("media") for m, rec in r["modelos"].items()} for e, r in runs.items()}
        scores["cv_" + metric] = [cv[r.escenario].get(r.modelo) for r in scores.itertuples()]
        tests = S.compare_scenarios(df, task, FIXED["horizon"], list(runs))
        pd.DataFrame(tests).to_csv(OUT / f"pruebas_{task}.csv", index=False, encoding="utf-8")
        rk_own = S.rankings(scores, task, "cv_" + metric)
        rk_ana = S.rankings(scores, task, "ana_rmse" if task == "regresion" else "ana_roc_auc")
        best = {e: rk_own["orden"][e][0] for e in rk_own["orden"]}
        feats = {e: S.top_features(runs[e], best[e]) for e in runs}
        feats_same = {e: S.top_features(runs[e], "random_forest") for e in runs}
        jac = [{"par": f"{a_} vs {b_}", "jaccard_ganador": S.jaccard(feats[a_], feats[b_]),
                "jaccard_random_forest": S.jaccard(feats_same[a_], feats_same[b_])}
               for i, a_ in enumerate(runs) for b_ in list(runs)[i + 1:]]
        ev = S.drought_events(df, task)
        ev.to_csv(OUT / f"eventos_sequia_{task}.csv", index=False, encoding="utf-8", date_format="%Y-%m-%d")
        ev_sum = (ev.groupby(["escenario", "modelo"])["fraccion_detectada"].mean().round(3).reset_index().to_dict("records")
                  if not ev.empty else [])
        cover = df[df["y_ref"].notna()].drop_duplicates(["estacion", "fecha_objetivo"])
        summary["tareas"][task] = {
            "escenarios": {e: {"dataset": r["datos"]["nombre"], "sha256": r["datos"]["sha256"], "filas": r["datos"]["filas"],
                               "estaciones": r["datos"]["estaciones"], "ensayos": r["configuracion"]["trials"],
                               "duracion_min": round(r.get("duracion_s", 0) / 60, 1)} for e, r in runs.items()},
            "filas_con_referencia_ana": int(len(cover)), "periodo_con_referencia": [str(cover["fecha_objetivo"].min().date()), str(cover["fecha_objetivo"].max().date())] if len(cover) else None,
            "puntos_con_referencia": sorted(cover["estacion"].unique().tolist()),
            "metricas": scores.replace({np.nan: None}).to_dict("records"),
            "metricas_control_25km": {"puntos": sorted(near & set(cover["estacion"])), "filas": strict.replace({np.nan: None}).to_dict("records")},
            "pruebas_entre_escenarios": tests,
            "orden_cv_propio": rk_own, "orden_contra_ana": rk_ana, "variables_top5_ganador": feats, "variables_top5_random_forest": feats_same,
            "jaccard_variables": jac, "meses_evento_sequia_ana": int(ev["fecha_objetivo"].nunique()) if not ev.empty else 0,
            "deteccion_eventos": ev_sum}
        print(f"\n=== {task} ===")
        cols = ["escenario", "modelo", "cv_" + metric] + [c for c in scores.columns if c.startswith("ana_")]
        print(scores[cols].round(3).to_string(index=False))
        print(pd.DataFrame(tests)[["modelo", "par", "n_fechas", "dif_media", "p_holm", "conclusion"]].to_string(index=False) if tests else "")
        print("Orden CV:", rk_own["orden"], rk_own["concordancia"])
        print("Variables top-5 (ganador):", feats)
    (OUT / "resumen.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print("\nResumen:", OUT / "resumen.json")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", action="append", default=[], help='LETRA="Nombre del dataset" (repetible)')
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("entrenar")
    p.add_argument("--escenario", required=True)
    p.add_argument("--tarea", choices=list(TASKS), required=True)
    p.add_argument("--ensayos", type=int, default=20)
    p = sp.add_parser("todo")
    p.add_argument("--ensayos", type=int, default=20)
    p.add_argument("--omitir-completados", action="store_true", help="reutiliza escenarios ya completos con los mismos puntos y ensayos")
    p = sp.add_parser("agregar")
    p.add_argument("--version-id", type=int, required=True)
    p.add_argument("--ensayos", type=int, default=10)
    sp.add_parser("evaluar")
    a = ap.parse_args()
    for k, n in load_extra().items():          # escenarios agregados desde la app (persistentes)
        SCENARIOS.setdefault(k, (n, "sensibilidad"))
    _SPECS.extend(a.dataset)
    apply_datasets(a.dataset)
    if a.cmd == "entrenar" and a.escenario not in SCENARIOS:
        raise SystemExit(f"Escenario desconocido: {a.escenario} (disponibles: {sorted(SCENARIOS)})")
    OUT.mkdir(parents=True, exist_ok=True)
    sys.exit({"entrenar": entrenar, "todo": todo, "evaluar": evaluar, "agregar": agregar}[a.cmd](a))
