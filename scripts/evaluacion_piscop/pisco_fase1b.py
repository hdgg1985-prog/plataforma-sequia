"""Fase 1b: ¿PISCOp asimiló cada pluviómetro? Compara la correlación de ANOMALÍAS mensuales (sin ciclo estacional)
PISCOp–pluviómetro con la que tienen entre sí pluviómetros vecinos y con CHIRPS / NASA POWER en el mismo punto.
Sólo lectura; escribe en el directorio de salida."""
import json
import sys
from pathlib import Path

ROOT = Path(sys.argv[1]).resolve(); OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
sys.stdout.reconfigure(encoding="utf-8")
import warnings; warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import validar_fuentes as V
from ml.data.ana import catalog

period = pd.date_range("1981-01-01", "2024-12-01", freq="MS")
cat, _ = catalog(ROOT / "datasets/raw/ana")
cat = cat[(cat.tipo_variable == "precipitacion") & cat.duplicado_de.isna()].dropna(subset=["latitud"])
ana = pd.read_csv(ROOT / "artifacts/validacion_fuentes/ana_mensual.csv", parse_dates=["date"])
ana = ana[ana.variable == "precipitacion"]
codes = {c: g.set_index("date")["valor"].reindex(period) for c, g in ana.groupby("codigo")}
meta = {}
for _, m in cat.iterrows():
    code = V.slug(m["estacion"]) + ("_" + m["archivo"].split("(")[-1].rstrip(").xlsx") if "(" in m["archivo"] else "")
    if code in codes:
        meta[code] = (m["estacion"], m["latitud"], m["longitud"])
ref = pd.read_csv(ROOT / "artifacts/sensibilidad_pluviometros/pluviometros.csv")["codigo"].tolist()

pis = pd.read_csv(ROOT / "datasets/PISCOp.csv", parse_dates=["month"]).dropna()
cells = pis[["grid_latitude", "grid_longitude"]].drop_duplicates().to_numpy()


def km(a, b, c, d):
    return float(np.hypot((a - c) * 111.2, (b - d) * 111.2 * np.cos(np.radians((a + c) / 2))))


def pisco_at(lat, lon):
    i = int(np.argmin([km(lat, lon, *c) for c in cells])); la, lo = cells[i]
    return pis[(pis.grid_latitude == la) & (pis.grid_longitude == lo)].set_index("month")["precipitation_mm_month"].reindex(period)


def anom(s):
    """Anomalía estandarizada por mes calendario sobre log1p (quita el ciclo estacional y la asimetría)."""
    x = np.log1p(s.clip(lower=0))
    g = x.groupby(x.index.month)
    return (x - g.transform("mean")) / g.transform("std")


def r_(a, b, n_min=60):
    m = a.notna() & b.notna()
    return (round(float(np.corrcoef(a[m], b[m])[0, 1]), 3), int(m.sum())) if m.sum() >= n_min else (np.nan, int(m.sum()))


A = {c: anom(s) for c, s in codes.items() if c in meta}
# 1) decaimiento de la correlación de anomalías entre pares de pluviómetros con la distancia
pairs = []
ks = list(A)
for i, a in enumerate(ks):
    for b in ks[i + 1:]:
        r, n = r_(A[a], A[b])
        if not np.isnan(r):
            pairs.append({"a": a, "b": b, "dist_km": round(km(*meta[a][1:], *meta[b][1:]), 1), "r_anom": r, "n": n})
P = pd.DataFrame(pairs)
# ajuste r(d) = r0 * exp(-d / L) en pares a <= 100 km
Q = P[P.dist_km <= 100]
from scipy.optimize import curve_fit
(r0, L), _ = curve_fit(lambda d, r0, L: r0 * np.exp(-d / L), Q.dist_km, Q.r_anom, p0=(0.9, 100), maxfev=10000)
P.to_csv(OUT / "pares_pluviometros.csv", index=False, encoding="utf-8")

# 2) por pluviómetro de referencia: PISCOp, CHIRPS y NASA POWER en el punto vs vecinos
rows = []
for c in ref:
    name, la, lo = meta[c]
    o = A[c]
    rp, n = r_(pisco_at(la, lo).pipe(anom), o)
    ch = V.chirps_at(la, lo); rc, _ = r_(anom(ch.reindex(period)), o) if ch is not None else (np.nan, 0)
    na = V.nasa_precip_at(c, la, lo).reindex(period); rn, _ = r_(anom(na), o)
    nb = P[(P.a == c) | (P.b == c)].copy(); nb["vecino"] = np.where(nb.a == c, nb.b, nb.a)
    best = nb.sort_values("r_anom", ascending=False).iloc[0]
    near = nb.sort_values("dist_km").iloc[0]
    rows.append({"pluviometro": name, "n_meses": n, "r_PISCOp": rp, "r_CHIRPS": rc, "r_NASA": rn,
                 "vecino_mas_cercano": meta[near.vecino][0], "dist_km": near.dist_km, "r_vecino_cercano": near.r_anom,
                 "mejor_vecino": meta[best.vecino][0], "r_mejor_vecino": best.r_anom,
                 "r_esperada_a_5km": round(float(r0 * np.exp(-5 / L)), 3)})
R = pd.DataFrame(rows)
R["exceso_PISCOp"] = (R.r_PISCOp - R[["r_mejor_vecino", "r_esperada_a_5km"]].max(axis=1)).round(3)
R["sospecha_asimilacion"] = np.where(R.exceso_PISCOp > 0.10, "alta", np.where(R.exceso_PISCOp > 0.0, "media", "baja"))
R.to_csv(OUT / "circularidad_por_pluviometro.csv", index=False, encoding="utf-8")
json.dump({"ajuste_decaimiento": {"r0": round(float(r0), 3), "L_km": round(float(L), 1), "pares": int(len(Q))}},
          open(OUT / "circularidad_resumen.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"Decaimiento entre pluviómetros: r(d) = {r0:.3f}·exp(−d/{L:.0f} km), {len(Q)} pares ≤ 100 km")
print(P.sort_values("dist_km").head(12).to_string(index=False))
print()
print(R.to_string(index=False))
print("\nMedianas:", R[["r_PISCOp", "r_CHIRPS", "r_NASA", "r_vecino_cercano", "r_mejor_vecino"]].median().round(3).to_dict())
