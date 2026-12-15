"""Comprueba que la línea base de regresión lineal reproduce los valores publicados en el artículo."""
import subprocess
import sys
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]


def test_linea_base_regresion(tmp_path):
    salida = tmp_path / "rl"
    subprocess.run([sys.executable, str(RAIZ / "scripts" / "articulo" / "linea_base_regresion.py"), str(salida)],
                   check=True, cwd=RAIZ)
    t = pd.read_csv(salida / "linea_base_regresion.csv").set_index(["sistema", "h", "modelo"])
    # los cinco modelos reproducen la Tabla 1 (habilidad del modelo elegido frente al SPI-3 de PISCOp)
    assert round(t.loc[("D", 1, "stacking"), "ss_juez"], 3) == 0.078
    assert round(t.loc[("NASA", 1, "xgboost"), "ss_juez"], 3) == -0.334
    assert round(t.loc[("B", 1, "xgboost"), "ss_juez"], 3) == -0.355
    assert round(t.loc[("D", 3, "random_forest"), "ss_juez"], 3) == -0.286
    # regresión lineal del sistema D a 1 mes (Tabla A4)
    rl = t.loc[("D", 1, "lineal")]
    assert round(rl["ss_juez"], 3) == 0.109
    assert round(rl["rmse_validacion"], 3) == 0.950
    assert round(rl["rmse_prueba_juez"], 3) == 0.969
