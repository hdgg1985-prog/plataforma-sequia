"""Comprueba que el script del artículo reproduce los valores publicados a 1 mes."""
import importlib.util
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]


def _modulo():
    ruta = RAIZ / "scripts" / "articulo" / "regenerar_tablas.py"
    spec = importlib.util.spec_from_file_location("regenerar_tablas", ruta)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_tabla1_y_entradas(tmp_path):
    mod = _modulo()
    datos = {s: mod.cargar(s) for s in mod.SISTEMAS}
    t1 = mod.tabla1(datos).set_index("Sistema o referencia")
    assert t1.loc["CHIRPS → PISCOp", "SS [IC95]"].startswith("0,078")
    assert t1.loc["CHIRPS → CHIRPS", "p de Holm"] == "0,023"
    assert t1.loc["NASA POWER → NASA POWER", "p de Holm"] == "0,110"
    assert "distintos: ninguno" in mod.verificar_entradas(datos)
