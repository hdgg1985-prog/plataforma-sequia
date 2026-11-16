# 17. Evaluación de PISCOp v3.0 y opción D (CHIRPS → objetivo PISCOp)

## Resumen

PISCOp v3.0 (SENAMHI; Gutierrez y Lavado-Casimiro, 2026, doi:10.6084/m9.figshare.32411886.v2, GPL 3.0+) se evaluó
como fuente de lluvia frente a CHIRPS, NASA POWER y ERA5:

1. **Circularidad:** los 10 pluviómetros de referencia del portal de ANA los opera SENAMHI; al menos 5 parecen
   incorporados en PISCOp, por lo que contra ellos su ventaja está inflada.
2. **Juez independiente (caudales de Chavimochic y PEJEZA):** PISCOp ≥ CHIRPS ≫ NASA POWER.
3. **Relleno de los meses sin PISCOp con CHIRPS corregido (mapeo de cuantiles):** insuficiente (opción A descartada).
4. **Modelos B (CHIRPS) y D (CHIRPS → objetivo PISCOp)** frente a producción, contra el SPI-3 de PISCOp: sólo D a 1 mes
   supera a la climatología; a 3 y 6 meses ningún sistema la supera.

Los resultados (con datos derivados de ANA, sólo uso interno) están en `artifacts/evaluacion_piscop/`.

## Reproducción (scripts/evaluacion_piscop/)

| Paso | Script | Salida |
|---|---|---|
| Fase 0: PISCOp en cada pluviómetro | `pisco_fase0.py <raíz> <salida>` | `fase0/` |
| Fase 1b: circularidad con vecinos | `pisco_fase1b.py <raíz> <salida>` | `fase1b/` |
| Fase 1: caudales (requiere los contornos de cuenca en `datasets/raw/validacion/cuencas/`) | `pisco_fase1.py <raíz> <salida>` | `fase1/` |
| Prueba del relleno | `pisco_relleno.py`, `pisco_relleno_chk.py` | `relleno/` |
| Datasets B y objetivo D (registra versiones 6 y 7, sin activar) | `construir_datasets.py` | BD |
| Entrenamiento B y D (8 experimentos, configuración de producción) | `entrenar_b_d.py` | experimentos 14–21 |
| Comparación contra SPI-3 PISCOp, DM + Holm | `comparar_b_d.py`, `complemento_h1.py` | `comparacion/` |

## Único pronóstico en producción: SPI-3 a 1 mes (decisión del 2026-11-16)

| Tarea | Experimento | Versión de modelo | Algoritmo ganador | Reemplaza a (archivada) |
|---|---|---|---|---|
| Regresión SPI-3, h = 1 | 15 | 70 | Votación ponderada | versión 18 (SVM, NASA POWER) |

La **probabilidad de sequía** se deriva del pronóstico: P(SPI-3 ≤ −1) = Φ((−1 − ŷ)/σ), σ = q80 conformal / 1,2816
(≈ 0,85). En la prueba rinde igual que el clasificador aparte (Brier 0,111, AUC 0,66) y, como él, no supera a la
climatología con significancia (p ≈ 0,1): se presenta como **indicativa**.

Retirados de producción sin reemplazo (archivados, reactivables promoviéndolos de nuevo):

| Tarea | Versión | Motivo |
|---|---|---|
| Clasificación de sequía, h = 1 | 88 (D, SVM) | la probabilidad se deriva del SPI-3; un solo modelo |
| Regresión SPI-3, h = 3 | 28 (NASA POWER) | no supera a la climatología (docs 17 y 18) |
| Clasificación de sequía, h = 6 | 58 (NASA POWER) | no supera a la climatología (docs 17 y 18) |

Release vigente para «Inferencia individual trazable»: `REL-REG-H1-5C3FFC` (versión 70, experimental). Los demás
(`REL-REG-H1-41C1C2`, `REL-CLA-H1-9DC0A5`, `REL-CLA-H1-32E59A`, `REL-REG-H3-48C6F3`) están obsoletos: se conservan
con sus inferencias, pero ya no se ofrecen.

Entrada = versión 6 «CHIRPS + NASA POWER + ONI – La Libertad»; objetivo = versión 7
«PISCOp v3.0 + NASA POWER + ONI – La Libertad». Ninguna es el dataset activo.

## Cambios en la plataforma

* `ml/preprocessing/features.py`: columna opcional `precip_obj_mm` → el SPI-3 objetivo se calcula con otra lluvia.
* `backend/services/mlops.py`: cada modelo predice y se monitorea con **la última versión de su propio dataset**; el
  SPI-3 observado se mide contra su objetivo; `backend/api/ml.py`: el reentrenamiento copia sus fuentes.
* `ml/data/chirps_nasa.py` y `scripts/cli.py`: actualización mensual y anual (abajo).
* `frontend/views/prediccion.py`: muestra datos de entrada, objetivo y último mes.

## Rutina

Cada mes (CHIRPS final sale unas 3 semanas después de cerrar el mes):

```
.venv/Scripts/python.exe scripts/cli.py actualizar-chirps-nasa --descargar --simular
.venv/Scripts/python.exe scripts/cli.py actualizar-chirps-nasa --descargar
```

Cada año, con el nuevo recorte mensual de PISCOp en CSV (`month, grid_latitude, grid_longitude, precipitation_mm_month`):

```
.venv/Scripts/python.exe scripts/cli.py importar-piscop --archivo datasets/PISCOp.csv --simular
.venv/Scripts/python.exe scripts/cli.py importar-piscop --archivo datasets/PISCOp.csv
.venv/Scripts/python.exe scripts/cli.py entrenar --tarea regresion --horizonte 1 --version-id <entrada> --objetivo-version-id <objetivo>
.venv/Scripts/python.exe scripts/cli.py entrenar --tarea clasificacion --horizonte 1 --version-id <entrada> --objetivo-version-id <objetivo>
```

## Pendiente de decisión

* Tras revisión, aprobar el release `REL-REG-H1-5C3FFC` (hoy experimental: sus resultados salen como demostración).
* Dataset activo: ningún modelo en producción usa ya NASA POWER; decidir si el dashboard pasa a CHIRPS + NASA POWER.
* Para 3–6 meses, enlazar el pronóstico estacional oficial de SENAMHI y el comunicado de ENFEN.
* Actualizar el artículo con esta evaluación (alcance: pronóstico a 1 mes).
* Descargar los meses de 2025 de CHIRPS y NASA POWER.
