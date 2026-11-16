"""Disponibilidad hídrica – Fase 1: control de calidad de las series de caudal observado de ANA.

Por estación: meses válidos, vacíos, régimen mensual, valores atípicos (|z| > 4 del log-caudal por mes calendario),
homogeneidad del caudal medio anual (prueba de Pettitt) y tendencia (Mann-Kendall con pendiente de Sen).
Sólo lectura; la serie es la registrada en la plataforma («ANA – caudal observado mensual…»).

  .venv/Scripts/python.exe scripts/disponibilidad/fase1_calidad.py
Salidas en artifacts/disponibilidad/fase1/ (datos derivados de ANA: uso interno).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import pandas as pd
from scipy import stats
from sqlalchemy import select

from backend.core.database import session_scope
from backend.models.entities import HydroDataset

OUT = ROOT / "artifacts/disponibilidad/fase1"; OUT.mkdir(parents=True, exist_ok=True)


def pettitt(x: np.ndarray):
    n = len(x); U = np.array([sum(np.sign(x[j] - x[i]) for i in range(t + 1) for j in range(t + 1, n)) for t in range(n - 1)])
    k = int(np.argmax(np.abs(U))); K = abs(U[k])
    return k, float(min(1.0, 2 * np.exp(-6 * K ** 2 / (n ** 3 + n ** 2))))


def mann_kendall(x: np.ndarray):
    tau, p = stats.kendalltau(np.arange(len(x)), x)
    slope = stats.theilslopes(x)[0]
    return float(tau), float(p), float(slope)


with session_scope() as db:
    h = db.execute(select(HydroDataset).where(HydroDataset.organization.like("Autoridad Nacional del Agua%"))).scalars().first()
    path, meta = Path(h.file_path), {"nombre": h.name, "id": h.id, "procedencia": (h.quality or {}).get("procedencia")}
from backend.core.config import get_settings
q = pd.read_csv(path if path.is_absolute() else get_settings().datasets_dir / path, parse_dates=["date"])   # ruta relativa a DATASETS_DIR
rows, regimen = [], {}
for st, g in q.groupby("station_code"):
    g = g.set_index("date")["caudal_m3s"].asfreq("MS")
    v = g.dropna(); first, last = v.index.min(), v.index.max(); g = g[first:last]
    miss = g.isna()
    runs = (miss != miss.shift()).cumsum()[miss]; longest = int(runs.value_counts().max()) if len(runs) else 0
    lg = np.log1p(v); z = (lg - lg.groupby(lg.index.month).transform("mean")) / lg.groupby(lg.index.month).transform("std")
    yearly = v.groupby(v.index.year).agg(["mean", "count"]); yearly = yearly[yearly["count"] >= 10]["mean"]
    k, p_pet = pettitt(yearly.to_numpy()) if len(yearly) >= 10 else (None, np.nan)
    tau, p_mk, sen = mann_kendall(yearly.to_numpy()) if len(yearly) >= 10 else (np.nan, np.nan, np.nan)
    clim = v.groupby(v.index.month).mean()
    regimen[st] = clim.round(2).to_dict()
    rows.append({"estacion": st, "desde": str(first.date()), "hasta": str(last.date()), "meses_validos": int(len(v)),
                 "faltantes_pct": round(float(miss.mean() * 100), 1), "vacio_mas_largo_meses": longest,
                 "caudal_medio_m3s": round(float(v.mean()), 2), "mes_mas_caudaloso": int(clim.idxmax()), "mes_mas_seco": int(clim.idxmin()),
                 "razon_max_min_mensual": round(float(clim.max() / max(clim.min(), 1e-3)), 1), "atipicos_z4": int((z.abs() > 4).sum()),
                 "anios_completos": int(len(yearly)), "pettitt_anio_cambio": int(yearly.index[k]) if k is not None else None,
                 "pettitt_p": round(p_pet, 4), "mk_tau": round(tau, 3), "mk_p": round(p_mk, 4), "sen_m3s_por_anio": round(sen, 3),
                 "meses_desde_2015": int((v.index >= "2015-01-01").sum())})
R = pd.DataFrame(rows)
R.to_csv(OUT / "calidad_caudales.csv", index=False, encoding="utf-8")
json.dump({"serie": meta, "regimen_mensual_m3s": regimen}, open(OUT / "resumen.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
pd.set_option("display.width", 250)
print(R.to_string(index=False))
print("\nRégimen mensual (m³/s):"); print(pd.DataFrame(regimen).round(1).to_string())
