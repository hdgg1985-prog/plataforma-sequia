"""Prueba del relleno: se oculta PISCOp 2020–2024, se rellena con CHIRPS o NASA POWER corregidos por mapeo de cuantiles
(ajustado en 1981–2019, por punto y mes calendario) y se compara con el PISCOp real. Sólo caché local, sin red."""
import json
import sys
from pathlib import Path

ROOT = Path(sys.argv[1]).resolve(); OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
sys.stdout.reconfigure(encoding="utf-8")
import warnings; warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from ml.data.stations import STATIONS
from ml.preprocessing.spi import SPICalculator
import validar_fuentes as V   # sólo se usa chirps_at (lee la caché .npy)

PERIOD = pd.date_range("1981-01-01", "2024-12-01", freq="MS")
TRAIN_END, TEST_START = "2019-12-01", "2020-01-01"
pis = pd.read_csv(ROOT / "datasets/PISCOp.csv", parse_dates=["month"]).dropna()
cells = pis[["grid_latitude", "grid_longitude"]].drop_duplicates().to_numpy()


def km(a, b, c, d):
    return float(np.hypot((a - c) * 111.2, (b - d) * 111.2 * np.cos(np.radians((a + c) / 2))))


def pisco_at(lat, lon):
    i = int(np.argmin([km(lat, lon, *c) for c in cells])); la, lo = cells[i]
    return pis[(pis.grid_latitude == la) & (pis.grid_longitude == lo)].set_index("month")["precipitation_mm_month"].reindex(PERIOD)


def nasa_cached(code):
    p = json.loads((ROOT / f"datasets/raw/nasa_power/power_{code}.json").read_text(encoding="utf-8"))
    d = p["properties"]["parameter"]["PRECTOTCORR"]
    s = pd.Series({pd.Timestamp(int(k[:4]), int(k[4:]), 1): v for k, v in d.items() if not k.endswith("13")}, dtype=float)
    s = s.where(s != p["header"].get("fill_value", -999.0))
    return (s * s.index.days_in_month).reindex(PERIOD)


def qmap(src, ref, train_end=TRAIN_END):
    """Mapeo empírico de cuantiles por mes calendario. Posición de Weibull; los ceros toman el centro de su masa;
    fuera del rango de entrenamiento se aplica el cociente de los máximos."""
    out = pd.Series(np.nan, index=src.index)
    for m in range(1, 13):
        tr = (src.index <= train_end) & (src.index.month == m)
        s_tr, r_tr = np.sort(src[tr].dropna().to_numpy()), np.sort(ref[tr].dropna().to_numpy())
        if len(s_tr) < 10 or len(r_tr) < 10:
            continue
        n = len(s_tr); ps = (np.arange(1, n + 1)) / (n + 1)
        rq = lambda p: np.quantile(r_tr, np.clip(p, 0, 1))
        idx = src.index.month == m
        for t, x in src[idx].items():
            if np.isnan(x):
                continue
            if x > s_tr[-1]:
                out[t] = r_tr[-1] * (x / s_tr[-1]) if s_tr[-1] > 0 else r_tr[-1]
            else:
                lo, hi = np.searchsorted(s_tr, x, "left"), np.searchsorted(s_tr, x, "right")
                p = (lo + hi + 1) / 2 / (n + 1)   # rango medio (empates y ceros)
                out[t] = float(rq(p))
    return out


def spi3(series, fit_until=TRAIN_END):
    d = pd.DataFrame({"station_code": "X", "date": PERIOD, "precip_mm": series.to_numpy()})
    calc = SPICalculator(scales=(3,)).fit(d[d.date <= fit_until])
    return calc.transform(d).set_index("date")["spi3"]


rows, per_pt = [], []
for st in STATIONS:
    code, la, lo = st["code"], st["latitude"], st["longitude"]
    p = pisco_at(la, lo); ch = V.chirps_at(la, lo).reindex(PERIOD); na = nasa_cached(code)
    cand = {"CHIRPS corregido": qmap(ch, p), "CHIRPS sin corregir": ch, "NASA POWER corregido": qmap(na, p)}
    spi_true = spi3(p)
    test = PERIOD >= pd.Timestamp(TEST_START)
    for name, c in cand.items():
        filled = p.where(~test, c)            # PISCOp hasta 2019 + relleno 2020–2024
        s_fill = spi3(filled)
        a, b = p[test], c[test]; sa, sb = spi_true[test], s_fill[test]
        ob, sbool = sa <= -1, sb <= -1
        hits, miss, fa = int((ob & sbool).sum()), int((ob & ~sbool).sum()), int((~ob & sbool).sum())
        per_pt.append({"punto": code, "region": st.get("region_type"), "relleno": name,
                       "r_lluvia": np.corrcoef(a, b)[0, 1], "sesgo_pct": (b.sum() - a.sum()) / a.sum() * 100,
                       "mae_mm": float((b - a).abs().mean()), "r_spi3": np.corrcoef(sa, sb)[0, 1],
                       "rmse_spi3": float(np.sqrt(((sb - sa) ** 2).mean())),
                       "acuerdo_categoria": float(((sa <= -1) == (sb <= -1)).mean()),
                       "hits": hits, "miss": miss, "fa": fa})
P = pd.DataFrame(per_pt)
agg = P.groupby("relleno").agg(r_lluvia=("r_lluvia", "median"), sesgo_pct=("sesgo_pct", "median"), mae_mm=("mae_mm", "median"),
                               r_spi3=("r_spi3", "median"), rmse_spi3=("rmse_spi3", "median"),
                               acuerdo=("acuerdo_categoria", "median"), hits=("hits", "sum"), miss=("miss", "sum"), fa=("fa", "sum"))
agg["pod_sequia"] = agg.hits / (agg.hits + agg.miss); agg["far_sequia"] = agg.fa / (agg.hits + agg.fa)
agg = agg.round(3)
P.round(3).to_csv(OUT / "relleno_por_punto.csv", index=False, encoding="utf-8")
agg.to_csv(OUT / "relleno_resumen.csv", encoding="utf-8")
print("Prueba 2020–2024 (60 meses × 10 puntos), PISCOp real como referencia:")
print(agg.to_string())
print()
print(P.pivot_table(index="punto", columns="relleno", values="r_spi3").round(3).to_string())
