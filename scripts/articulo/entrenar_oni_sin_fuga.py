"""Reentrena, FUERA de la plataforma (sin registrar modelos ni MLflow), los sistemas NASA, B y D a 1 y 3 meses con el
ONI alineado a la estación que TERMINA en el mes de emisión t.

Motivo: el ONI de NOAA CPC es una media móvil de 3 meses CENTRADA; la plataforma asigna la estación (t−1, t, t+1) al
mes t, de modo que «ONI actual» y «tendencia ONI 3 meses» usan el mes t+1 (fuga de 1 mes). Aquí la columna ONI se
desplaza un mes por punto: el valor del mes t pasa a ser la estación (t−2, t−1, t), publicada a inicios de t+1, es
decir, disponible al emitir el pronóstico. Todo lo demás es idéntico a los experimentos 5, 7, 14–17 (misma semilla,
15 ensayos Optuna, 5 pliegues de origen móvil, prueba desde 2015-01-01).

  .venv/Scripts/python.exe scripts/articulo/entrenar_oni_sin_fuga.py
Salida: artifacts/articulo/oni_sin_fuga/<sistema>_h<h>/ (resultados.json, predicciones OOF y de prueba)
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
import warnings; warnings.filterwarnings("ignore")

from backend.core.database import session_scope
from backend.services.datasets import load_observations
from ml.training.experiment import Experiment

V_NASA, V_CHIRPS, V_PISCOP = 3, 6, 7
CFG = {"loso": True, "seed": 42, "n_trials": 15, "cv_splits": 5, "test_start": "2015-01-01"}
PLAN = [("D", 1), ("NASA", 1), ("B", 1), ("D", 3), ("NASA", 3), ("B", 3)]
OUT = ROOT / "artifacts/articulo/oni_sin_fuga"


def oni_sin_fuga(obs):
    obs = obs.sort_values(["station_code", "date"]).copy()
    obs["oni"] = obs.groupby("station_code")["oni"].shift(1)   # estación que termina en t
    return obs


def main():
    with session_scope() as db:
        nasa = load_observations(db, V_NASA)
        chirps = load_observations(db, V_CHIRPS)
        tgt = load_observations(db, V_PISCOP)[["station_code", "date", "precip_mm"]].rename(columns={"precip_mm": "precip_obj_mm"})
    data = {"NASA": oni_sin_fuga(nasa), "B": oni_sin_fuga(chirps),
            "D": oni_sin_fuga(chirps.merge(tgt, on=["station_code", "date"], how="left"))}
    for sistema, h in PLAN:
        out = OUT / f"{sistema}_h{h}"
        if (out / "resultados.json").exists():
            print(f"{sistema} h={h}: ya existe"); continue
        t0 = time.time()
        print(f"[{time.strftime('%H:%M')}] {sistema} h={h} …")
        s = Experiment(data[sistema], "regresion", h, out, {**CFG, "oni_alineado": "estacion_que_termina_en_t"}, mlflow_uri=None).run()
        w = s["seleccion"]["ganador"]
        print(f"   ganador {w}: RMSE CV {s['modelos'][w]['cv_media']:.3f}, prueba {s['modelos'][w]['prueba_metricas']['rmse']:.3f} "
              f"({(time.time() - t0) / 60:.1f} min)")
    print("listo")


if __name__ == "__main__":
    main()
