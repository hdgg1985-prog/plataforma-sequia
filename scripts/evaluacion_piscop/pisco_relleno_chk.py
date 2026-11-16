import sys, runpy
from pathlib import Path
sys.argv = [sys.argv[0], sys.argv[1], sys.argv[2]]
ROOT = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(Path(__file__).parent))
import importlib.util, numpy as np, pandas as pd
spec = importlib.util.spec_from_file_location("R", str(Path(__file__).parent / "pisco_relleno.py"))
# reuse functions without rerunning the main loop: exec only definitions
src = (Path(__file__).parent / "pisco_relleno.py").read_text(encoding="utf-8").split("rows, per_pt = [], []")[0]
g = {"__file__": str(Path(__file__).parent / "pisco_relleno.py")}; exec(src, g)
out = []
for st in g["STATIONS"]:
    p = g["pisco_at"](st["latitude"], st["longitude"]); ch = g["V"].chirps_at(st["latitude"], st["longitude"]).reindex(g["PERIOD"])
    na = g["nasa_cached"](st["code"])
    sp = g["spi3"](p, "2024-12-01"); sc = g["spi3"](ch, "2024-12-01"); sn = g["spi3"](na, "2024-12-01")
    for per, sl in (("1981-2019", slice("1981", "2019")), ("2020-2024", slice("2020", "2024"))):
        out.append({"punto": st["code"], "periodo": per, "r_spi3_CHIRPS_vs_PISCOp": np.corrcoef(sp[sl].dropna(), sc[sl].reindex(sp[sl].dropna().index))[0, 1],
                    "r_spi3_NASA_vs_PISCOp": np.corrcoef(sp[sl].dropna(), sn[sl].reindex(sp[sl].dropna().index))[0, 1],
                    "meses_lluvia_cero_PISCOp_pct": float((p[sl] < 1).mean() * 100)})
O = pd.DataFrame(out).round(3)
print(O.pivot_table(index="punto", columns="periodo", values=["r_spi3_CHIRPS_vs_PISCOp", "r_spi3_NASA_vs_PISCOp", "meses_lluvia_cero_PISCOp_pct"]).round(2).to_string())
print(O.groupby("periodo")[["r_spi3_CHIRPS_vs_PISCOp", "r_spi3_NASA_vs_PISCOp"]].median().round(3).to_string())
