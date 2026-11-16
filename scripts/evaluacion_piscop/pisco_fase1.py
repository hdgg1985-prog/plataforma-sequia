"""Fase 1: validación independiente con caudales. Lluvia media de cada cuenca (PISCOp, CHIRPS, NASA POWER) → SPI-n,
comparada con el índice estandarizado de caudal (SSI) observado aguas abajo. Ningún producto de lluvia usa caudales.

  python pisco_fase1.py <raiz_app> <salida> [--descargar]
Sin --descargar sólo usa caché (celdas NASA POWER que falten se reportan y se omiten)."""
import json
import sys
from pathlib import Path

ROOT = Path(sys.argv[1]).resolve(); OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
DOWNLOAD = "--descargar" in sys.argv
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
sys.stdout.reconfigure(encoding="utf-8")
import warnings; warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from matplotlib.path import Path as MPath
from scipy.stats import norm, spearmanr
from ml.data.public_sources import fetch_power_point
from ml.preprocessing.spi import SPICalculator

RAW = ROOT / "datasets/raw"
CUENCAS = {"SALINAR_5": "Chicama (Salinar)", "YONAN_GORE_36": "Jequetepeque (Yonán)", "HUACAPONGO_22": "Virú (Huacapongo)"}
PERIOD = pd.date_range("1981-01-01", "2024-12-01", freq="MS")
RNG = np.random.default_rng(42)


def polygon(code):
    g = json.loads((RAW / f"validacion/cuencas/cuenca_{code}.geojson").read_text(encoding="utf-8"))
    f = g["features"][0]
    return MPath(np.array(f["geometry"]["coordinates"][0])), float(str(f["properties"]["area_km2"]).replace(",", ""))


# ---------------------------------------------------------------- lluvia media por cuenca
pis = pd.read_csv(ROOT / "datasets/PISCOp.csv", parse_dates=["month"]).dropna()
pcells = pis[["grid_latitude", "grid_longitude"]].drop_duplicates().to_numpy()
pw = pis.pivot_table(index="month", columns=["grid_latitude", "grid_longitude"], values="precipitation_mm_month")

win = json.loads((RAW / "chirps/ventana.json").read_text(encoding="utf-8"))
a0, _, c0, _, e0, f0 = win["transform"]; H, W = win["shape"]
clat = f0 + (np.arange(H) + 0.5) * e0; clon = c0 + (np.arange(W) + 0.5) * a0
CLON, CLAT = np.meshgrid(clon, clat)
chirps_stack = {pd.Timestamp(y, m, 1): np.load(RAW / f"chirps/chirps_{y}_{m:02d}.npy") for y in range(1981, 2025) for m in range(1, 13)}


def nasa_cell(lat, lon):
    """Celda MERRA-2 (0,5° × 0,625°) de NASA POWER PRECTOTCORR: centros en múltiplos de 0,5 y 0,625."""
    return round(round(lat / 0.5) * 0.5, 3), round(round(lon / 0.625) * 0.625, 3)


def nasa_cache_index():
    idx = {}
    for d in (RAW / "validacion/nasa", RAW / "nasa_power"):
        for f in d.glob("power_*.json"):
            lo, la = json.loads(f.read_text(encoding="utf-8"))["geometry"]["coordinates"][:2]
            idx.setdefault(nasa_cell(la, lo), f)
    return idx


def nasa_series(f):
    p = json.loads(f.read_text(encoding="utf-8"))
    d = p["properties"]["parameter"]["PRECTOTCORR"]
    s = pd.Series({pd.Timestamp(int(k[:4]), int(k[4:]), 1): v for k, v in d.items() if not k.endswith("13")}, dtype=float)
    s = s.where(s != p["header"].get("fill_value", -999.0))
    return (s * s.index.days_in_month).reindex(PERIOD)


rain, info = {}, []
cache = nasa_cache_index(); missing = set()
for code, name in CUENCAS.items():
    poly, area = polygon(code)
    inP = poly.contains_points(pcells[:, ::-1])
    cells_in = [tuple(c) for c in pcells[inP]]
    p_series = pw[cells_in].mean(axis=1).reindex(PERIOD)
    inC = poly.contains_points(np.c_[CLON.ravel(), CLAT.ravel()]).reshape(H, W)
    c_series = pd.Series({t: float(a[inC].mean()) for t, a in chirps_stack.items()}).reindex(PERIOD)
    # NASA: peso de cada celda = fracción de celdas PISCOp de la cuenca que caen en ella
    wts = pd.Series([nasa_cell(la, lo) for la, lo in cells_in]).value_counts(normalize=True)
    parts = []
    for cell, w in wts.items():
        if cell not in cache:
            if DOWNLOAD:
                code_c = f"CELDA_{cell[0]:+.2f}_{cell[1]:+.3f}".replace(".", "p")
                fetch_power_point(cell[0], cell[1], 1981, 2024, RAW / "validacion/nasa", code_c)
                cache = nasa_cache_index()
            else:
                missing.add(cell); continue
        parts.append((nasa_series(cache[cell]), w))
    if parts and abs(sum(w for _, w in parts) - 1) < 1e-6:
        n_series = sum(s * w for s, w in parts)
    else:
        n_series = pd.Series(np.nan, index=PERIOD)
    rain[code] = {"PISCOp": p_series, "CHIRPS": c_series, "NASA_POWER": n_series}
    info.append({"cuenca": name, "area_km2": area, "celdas_PISCOp": int(inP.sum()), "celdas_CHIRPS": int(inC.sum()),
                 "celdas_NASA": {f"{k[0]},{k[1]}": round(float(v), 3) for k, v in wts.items()}})
if missing:
    print("Faltan celdas NASA POWER (use --descargar):", sorted(missing)); sys.exit(2)

# ---------------------------------------------------------------- caudal e índices estandarizados
ana = pd.read_csv(ROOT / "artifacts/validacion_fuentes/ana_mensual.csv", parse_dates=["date"])
flow = {c: ana[(ana.codigo == c) & (ana.variable == "caudal")].set_index("date")["valor"].reindex(PERIOD) for c in CUENCAS}


def spi(s, k):
    d = pd.DataFrame({"station_code": "X", "date": PERIOD, "precip_mm": s.to_numpy()})
    calc = SPICalculator(scales=(k,)).fit(d)
    return calc.transform(d).set_index("date")[f"spi{k}"].reindex(PERIOD)


def ssi(q, k=1):
    """Índice estandarizado de caudal no paramétrico: media móvil k meses, posición de Gringorten por mes calendario."""
    x = q.rolling(k, min_periods=k).mean()
    out = pd.Series(np.nan, index=x.index)
    for m in range(1, 13):
        v = x[x.index.month == m].dropna()
        if len(v) >= 10:
            r = v.rank(method="average")
            out[v.index] = norm.ppf((r - 0.44) / (len(v) + 0.12))
    return out


def block_boot_diff(y, a, b, n=2000, block=12):
    """IC95 y p bilateral de r(a,y) − r(b,y) con bootstrap de bloques móviles (misma muestra para ambos)."""
    m = y.notna() & a.notna() & b.notna(); y, a, b = y[m].to_numpy(), a[m].to_numpy(), b[m].to_numpy()
    N = len(y); starts = np.arange(N - block + 1); d = []
    for _ in range(n):
        idx = np.concatenate([np.arange(s, s + block) for s in RNG.choice(starts, int(np.ceil(N / block)))])[:N]
        d.append(np.corrcoef(a[idx], y[idx])[0, 1] - np.corrcoef(b[idx], y[idx])[0, 1])
    d = np.array(d); obs = np.corrcoef(a, y)[0, 1] - np.corrcoef(b, y)[0, 1]
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return round(float(obs), 3), [round(float(np.percentile(d, 2.5)), 3), round(float(np.percentile(d, 97.5)), 3)], max(float(p), 1 / n), int(N)


rows, tests, scan = [], [], []
for code, name in CUENCAS.items():
    q1 = ssi(flow[code], 1)
    S3 = {src: spi(s, 3) for src, s in rain[code].items()}
    common = q1.notna() & pd.concat(S3, axis=1).notna().all(axis=1)
    for src, s3 in S3.items():
        y, x = q1[common], s3[common]
        ob, sb = y <= -1, x <= -1
        hits, miss, fa = int((ob & sb).sum()), int((ob & ~sb).sum()), int((~ob & sb).sum())
        rows.append({"cuenca": name, "fuente": src, "n_meses": int(common.sum()), "desde": str(y.index.min().date()),
                     "hasta": str(y.index.max().date()), "r_pearson": round(float(np.corrcoef(x, y)[0, 1]), 3),
                     "r_spearman": round(float(spearmanr(x, y).correlation), 3),
                     "pod_sequia": round(hits / (hits + miss), 3) if hits + miss else None,
                     "far_sequia": round(fa / (hits + fa), 3) if hits + fa else None, "meses_sequia_caudal": hits + miss})
        for k in (1, 2, 3, 4, 6):   # sensibilidad: escala del SPI frente a SSI-1
            sk = S3[src] if k == 3 else spi(rain[code][src], k)
            mm = q1.notna() & sk.notna() & common
            scan.append({"cuenca": name, "fuente": src, "escala_spi": k, "r": round(float(np.corrcoef(sk[mm], q1[mm])[0, 1]), 3)})
    for a, b in (("PISCOp", "NASA_POWER"), ("PISCOp", "CHIRPS"), ("CHIRPS", "NASA_POWER")):
        diff, ci, p, n = block_boot_diff(q1[common], S3[a][common], S3[b][common])
        tests.append({"cuenca": name, "comparacion": f"{a} − {b}", "diferencia_r": diff, "ic95": ci, "p": round(p, 4), "n": n})

T = pd.DataFrame(tests).sort_values("p").reset_index(drop=True)
m = len(T); adj = []; run = 0.0
for i, p in enumerate(T.p):     # Holm
    run = max(run, min(1.0, (m - i) * p)); adj.append(round(run, 4))
T["p_holm"] = adj
T["significativa"] = T.p_holm < 0.05
R, Sc = pd.DataFrame(rows), pd.DataFrame(scan)
R.to_csv(OUT / "caudal_vs_spi3.csv", index=False, encoding="utf-8")
T.to_csv(OUT / "pruebas_bootstrap_holm.csv", index=False, encoding="utf-8")
Sc.pivot_table(index=["cuenca", "fuente"], columns="escala_spi", values="r").to_csv(OUT / "escalas_spi_vs_ssi1.csv", encoding="utf-8")
# lluvia anual media por cuenca (escala de cada fuente)
ann = pd.DataFrame({(CUENCAS[c], s): v.groupby(v.index.year).sum(min_count=12).mean() for c, d in rain.items() for s, v in d.items()}, index=[0]).T
json.dump({"cuencas": info, "lluvia_anual_media_mm": {f"{k[0]} | {k[1]}": round(float(v), 0) for k, v in ann[0].items()}},
          open(OUT / "resumen_fase1.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
pd.DataFrame({f"{c}|{s}": v for c, d in rain.items() for s, v in d.items()}).to_csv(OUT / "lluvia_media_cuencas.csv", encoding="utf-8")
print(json.dumps(info, ensure_ascii=False, indent=1))
print(ann[0].round(0).to_string())
print("\nSPI-3 de la cuenca vs SSI-1 observado:"); print(R.to_string(index=False))
print("\nDiferencias de correlación (bootstrap de bloques 12 meses, Holm):"); print(T.to_string(index=False))
print("\nr según escala del SPI (vs SSI-1):"); print(Sc.pivot_table(index=["cuenca", "fuente"], columns="escala_spi", values="r").to_string())
