# 15. Validación de las fuentes contra observaciones de ANA y elección del dataset principal

## 15.1 Datos de ANA cargados

- **Origen:** 68 archivos «DatosSerie*.xlsx» exportados por el usuario desde su acceso a ANA (SNIRH/ANDREA). Están en `datasets/raw/ana/` y no se modifican.
- **Contenido:** 34 series de precipitación diaria y 34 de caudal promedio diario, de las cuales 1 es un duplicado exacto (Chancos).
- **Operador:** la mayoría son estaciones de SENAMHI.
- **Lector:** `ml/data/ana.py`. Lee la cabecera y la matriz Año × Día × Mes, no imputa datos y descarta los duplicados por SHA-256.
- **Caudal observado registrado:** `python scripts/cli.py importar-ana`. Crea la serie «ANA – caudal observado mensual, La Libertad (1981–2026)», id 3, con 1 772 filas y 20,9 % de faltantes.
  - Estaciones: Salinar (Chicama), Yonán Gore (Jequetepeque), Condorcerro (Santa) y Huacapongo (Virú).
  - Se usa la serie **convencional** más larga de cada estación; no se mezcla con registros automáticos ni con puntos de monitoreo.
- **No hay caudal del río Moche.** Quirihuac no está entre los archivos.
- **Uso:** los datos se descargaron con la cuenta del usuario. Deben usarse según los términos de ANA y no publicarse por el enlace de invitado.

## 15.2 Método

Script: `python scripts/validar_fuentes.py`. Las salidas quedan en `artifacts/validacion_fuentes/`.

- **Pluviómetros incluidos:** los que tienen al menos 120 meses completos en 1981–2024; son 14. En sus coordenadas exactas se extraen:
  - NASA POWER, desde su API;
  - CHIRPS, desde la caché 0,05°, que sólo cubre la ventana de La Libertad;
  - ERA5, por Open-Meteo, sólo la variable de precipitación.
- **Métricas sobre los meses comunes:**
  - lluvia mensual: r de Pearson, PBIAS y KGE (Gupta et al., 2009);
  - SPI-3, con un ajuste gamma propio para cada serie: r, POD y FAR de sequía, definida como SPI-3 ≤ −1.
- **Comparación justa:** sólo en los **10 pluviómetros** donde existen las tres fuentes. Los 4 de Áncash (Huaraz, Laguna Ututo, Milpo y Santiago Antúnez de Mayolo) quedan fuera de la ventana CHIRPS descargada.
- **Caudal:** GloFAS v4, en la celda de mayor caudal medio dentro de ±0,05° de cada estación, frente al caudal medio mensual de ANA en 1997–2024.

## 15.3 Resultados — precipitación (mediana de 10 pluviómetros comunes)

| Fuente | r mensual | KGE | PBIAS | r SPI-3 | POD sequía | FAR sequía |
|---|---|---|---|---|---|---|
| **CHIRPS** | **0,82** | **0,35** | **−15 %** | **0,58** | **0,51** | **0,61** |
| ERA5 | 0,75 | −1,20 | +206 % | 0,51 | 0,34 | 0,69 |
| NASA POWER | 0,54 | −0,04 | −55 % | 0,21 | 0,29 | 0,75 |

**CHIRPS es la mejor de las tres fuentes en todas las métricas.** En los 14 pluviómetros, incluidos los de Áncash, el orden entre ERA5 y NASA POWER se mantiene.

**Detalle por pluviómetro (lluvia anual en mm/año y r del SPI-3):**
- **Mejor caso:** San Juan (Jequetepeque). La observación da 939 mm; CHIRPS 720, ERA5 2 776 y NASA POWER 325. El r del SPI-3 es 0,76 / 0,52 / 0,46 respectivamente.
- **ERA5 sobrestima en todas las estaciones de sierra**, entre 2 y 7 veces.
- **NASA POWER subestima** la sierra, entre 0,3 y 0,9 veces, y su SPI-3 apenas se relaciona con el observado (r mediana 0,21).
- **Peores casos de CHIRPS:**
  - Sayapullo: 619 frente a 1 394 mm observados;
  - Laredo, valle costero: 157 frente a 24 mm, con r 0,33.

## 15.4 Resultados — caudal (GloFAS frente a ANA, 1997–2024)

| Estación | Caudal medio ANA (m³/s) | Caudal medio GloFAS (m³/s) | r | PBIAS | KGE |
|---|---|---|---|---|---|
| Salinar (Chicama) | 28,6 | 59,7 | 0,80 | +109 % | −0,11 |
| Yonán Gore (Jequetepeque) | 29,6 | 133,1 | 0,82 | +350 % | −2,77 |
| Condorcerro (Santa) | 143,1 | 310,8 | 0,89 | +117 % | −0,39 |
| Huacapongo (Virú) | 2,3 | 20,8 | 0,76 | +827 % | −7,41 |

- **GloFAS sigue bien la variación temporal** del caudal (r de 0,76 a 0,89).
- **Pero sobrestima mucho el volumen**, entre 2 y 9 veces. La causa probable es que no representa la regulación y las derivaciones para riego, como Gallito Ciego o Chavimochic.
- **Uso recomendado:** sirve como índice de anomalías, pero no para pronosticar caudal en m³/s.

## 15.5 Recomendación de dataset principal

1. **Para el SPI-3 y el riesgo de sequía:** el dataset principal debería ser **«CHIRPS + ERA5 + ONI – La Libertad»** (id 4). Su lluvia CHIRPS es la que mejor reproduce la lluvia y el SPI-3 observados por ANA.
   - Conviene conservar NASA POWER + ONI como análisis de sensibilidad.
   - Cambiar el dataset activo obliga a **reentrenar y volver a evaluar** todos los modelos. Los releases actuales se entrenaron con NASA POWER.
2. **Para el caudal:** la fuente principal debería ser la **serie observada de ANA** (id 3). GloFAS queda como referencia o covariable de anomalías, no como objetivo.
3. **Limitaciones que deben declararse en el artículo:**
   - **Validación no independiente:** CHIRPS incorpora pluviómetros, entre ellos estaciones de SENAMHI que pueden coincidir con las usadas aquí.
   - **Periodos de validación anteriores a 2018:** la mayoría de los registros de ANA termina antes de 2018.
   - **Costa hiperárida:** ninguna fuente es fiable en los puntos costeros. Con lluvias casi nulas, el SPI de esos puntos tiene poco significado y conviene excluirlos o declararlos.
   - **`evap_flux_mj` cambia de significado** en el dataset CHIRPS + ERA5: es ET0 de referencia, no la evapotranspiración real de NASA POWER.
   - **Muestra pequeña:** sólo 10 pluviómetros comunes, con POD y FAR estimados con pocos meses de sequía cada uno.
