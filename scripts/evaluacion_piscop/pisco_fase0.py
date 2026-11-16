"""Fase 0: PISCOp v3.0 en la celda de cada pluviómetro ANA, con las mismas métricas de scripts/validar_fuentes.py.
Sólo lectura: escribe en el directorio de salida que se le indique."""
import sys
from pathlib import Path

ROOT = Path(sys.argv[1]).resolve(); OUT = Path(sys.argv[2])
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import pandas as pd
import validar_fuentes as V

prev = pd.read_csv(ROOT / "artifacts/validacion_fuentes/lluvia_por_pluviometro.csv")
gauges = prev.drop_duplicates("codigo")[["codigo", "estacion", "cuenca", "lat", "lon", "meses_obs", "lluvia_anual_obs_mm"]]
ana = pd.read_csv(ROOT / "artifacts/validacion_fuentes/ana_mensual.csv", parse_dates=["date"])
ana = ana[ana.variable == "precipitacion"]
pis = pd.read_csv(ROOT / "datasets/PISCOp.csv", parse_dates=["month"]).dropna()
cells = pis[["grid_latitude", "grid_longitude"]].drop_duplicates().reset_index(drop=True)
period = pd.date_range(f"{V.START}-01-01", f"{V.END}-12-01", freq="MS")

rows = []
for g in gauges.itertuples():
    d = cells.apply(lambda c: V.haversine_km(g.lat, g.lon, c.grid_latitude, c.grid_longitude) if hasattr(V, "haversine_km") else
                    np.hypot((c.grid_latitude - g.lat) * 111, (c.grid_longitude - g.lon) * 111 * np.cos(np.radians(g.lat))), axis=1)
    c = cells.loc[d.idxmin()]
    sim = pis[(pis.grid_latitude == c.grid_latitude) & (pis.grid_longitude == c.grid_longitude)].set_index("month")["precipitation_mm_month"].reindex(period)
    obs = ana[ana.codigo == g.codigo].set_index("date")["valor"].reindex(period)
    spi_o = V.spi3(pd.DataFrame({"date": period, "precip_mm": obs.to_numpy()}))
    spi_s = V.spi3(pd.DataFrame({"date": period, "precip_mm": sim.to_numpy()}))
    ok = obs.notna() & sim.notna()
    ann_s = sim[ok].groupby(sim[ok].index.year).sum().mean()
    # ¿la celda reproduce al pluviómetro sólo cuando éste reporta? (huella de asimilación)
    rows.append({"codigo": g.codigo, "estacion": g.estacion, "cuenca": g.cuenca, "lat": g.lat, "lon": g.lon, "fuente": "PISCOp_v3",
                 "meses_obs": g.meses_obs, "lluvia_anual_obs_mm": g.lluvia_anual_obs_mm, "lluvia_anual_fuente_mm": round(float(ann_s), 0),
                 "dist_celda_km": round(float(d.min()), 1), **V.metrics(obs, sim), **V.drought_skill(spi_o, spi_s)})
P = pd.DataFrame(rows)
allp = pd.concat([prev, P], ignore_index=True)
OUT.mkdir(parents=True, exist_ok=True)
allp.to_csv(OUT / "lluvia_por_pluviometro_con_pisco.csv", index=False, encoding="utf-8")
cols = ["r", "kge", "pbias_pct", "nse", "spi_r", "pod", "far"]
common = allp.groupby("codigo")["fuente"].nunique(); allc = allp[allp.codigo.isin(common[common == 4].index)]
print("Pluviómetros con las 4 fuentes:", int((common == 4).sum()))
print(allc.groupby("fuente")[cols].median().round(3).to_string())
print("\nPISCOp por pluviómetro:")
print(P[["estacion", "dist_celda_km", "n", "r", "pbias_pct", "kge", "nse", "spi_r", "pod", "far"]].to_string(index=False))
print("\nTodas las fuentes, todos los pluviómetros (mediana):")
print(allp.groupby("fuente")[cols].median().round(3).to_string())
