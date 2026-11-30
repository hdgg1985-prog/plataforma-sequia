"""Validación cruzada temporal de ventana expansiva (origen móvil) con brecha.

Sobre las N fechas de emisión del ENTRENAMIENTO:
    ventana inicial  n0 = ⌊frac_inicial · N⌋ fechas            (manuscrito: frac_inicial = 0,4)
    k bloques de validación contiguos de tamaño ≈ (N − n0) / k  (manuscrito: k = 5)
    pliegue j: entrena con las fechas anteriores al bloque j cuyo objetivo cumple
               fecha_objetivo < inicio_bloque_j − embargo   (brecha de h + embargo meses de emisión)
               valida con todas las filas del bloque j.
Opcionalmente los bloques se redondean a años completos (múltiplos de 12 meses), para que cada bloque contenga el
mismo número de temporadas lluviosas y la métrica no dependa de la estación del año.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd


@dataclass
class ConfigCV:
    n_pliegues: int = 5
    frac_inicial: float = 0.40
    horizonte: int = 1
    embargo: int = 2
    alinear_anios: bool = False


class VentanaExpansiva:
    def __init__(self, fechas, fechas_objetivo, cfg: ConfigCV):
        self.f = pd.to_datetime(pd.Series(fechas)).to_numpy()
        self.fo = pd.to_datetime(pd.Series(fechas_objetivo)).to_numpy()
        self.cfg = cfg
        self.pliegues_ = self._construir()

    def _construir(self):
        c = self.cfg
        meses = np.sort(np.unique(self.f))
        n = len(meses)
        n0 = int(np.floor(n * c.frac_inicial))
        tam = (n - n0) / c.n_pliegues
        if c.alinear_anios:
            tam = max(12, int(np.floor(tam / 12)) * 12)
            n0 = n - tam * c.n_pliegues
        if n0 < 24 or tam < 6:
            raise ValueError(f"Ventanas demasiado cortas: inicial {n0} meses, bloques de {tam:.1f} meses")
        bordes = np.round(n0 + np.arange(c.n_pliegues + 1) * tam).astype(int)
        bordes[-1] = n
        out = []
        for j in range(c.n_pliegues):
            ini, fin = meses[bordes[j]], meses[bordes[j + 1] - 1]
            lim = np.datetime64(pd.Timestamp(ini) - pd.DateOffset(months=c.embargo))
            tr = np.where((self.f < ini) & (self.fo < lim))[0]
            va = np.where((self.f >= ini) & (self.f <= fin))[0]
            out.append((tr, va))
        return out

    def get_n_splits(self, X=None, y=None, groups=None):
        return len(self.pliegues_)

    def split(self, X=None, y=None, groups=None):
        yield from self.pliegues_

    def resumen(self) -> list[dict]:
        r = []
        for j, (tr, va) in enumerate(self.pliegues_, 1):
            r.append({"pliegue": j,
                      "entrena_desde": str(pd.Timestamp(self.f[tr].min()).date()),
                      "entrena_hasta": str(pd.Timestamp(self.f[tr].max()).date()),
                      "valida_desde": str(pd.Timestamp(self.f[va].min()).date()),
                      "valida_hasta": str(pd.Timestamp(self.f[va].max()).date()),
                      "meses_entrenamiento": int(len(np.unique(self.f[tr]))),
                      "meses_validacion": int(len(np.unique(self.f[va]))),
                      "filas_entrenamiento": int(len(tr)), "filas_validacion": int(len(va))})
        return r

    def config(self) -> dict:
        return asdict(self.cfg)


def subpliegues_internos(fechas, fechas_objetivo, n: int, horizonte: int, embargo: int,
                         frac_inicial: float = 0.5) -> list[tuple[np.ndarray, np.ndarray]]:
    """Pliegues internos (para las predicciones fuera de muestra de los híbridos) dentro de una ventana."""
    v = VentanaExpansiva(fechas, fechas_objetivo, ConfigCV(n_pliegues=n, frac_inicial=frac_inicial,
                                                           horizonte=horizonte, embargo=embargo))
    return v.pliegues_


def separar_parada(fechas, fechas_objetivo, frac: float, embargo: int) -> tuple[np.ndarray, np.ndarray]:
    """Separa el último `frac` de las fechas de una ventana como conjunto de parada temprana, con purga."""
    f = pd.to_datetime(pd.Series(fechas)).to_numpy()
    fo = pd.to_datetime(pd.Series(fechas_objetivo)).to_numpy()
    meses = np.sort(np.unique(f))
    corte = meses[int(np.floor(len(meses) * (1 - frac)))]
    lim = np.datetime64(pd.Timestamp(corte) - pd.DateOffset(months=embargo))
    ajuste = np.where((f < corte) & (fo < lim))[0]
    parada = np.where(f >= corte)[0]
    return ajuste, parada
