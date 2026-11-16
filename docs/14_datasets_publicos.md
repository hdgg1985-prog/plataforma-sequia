# 14. Datasets públicos multifuente

Todas las fuentes de este documento se descargan **sin cuenta ni clave**. Las respuestas crudas se guardan en `datasets/raw/<fuente>/` con su URL y fecha de descarga, y la descarga se reanuda si se interrumpe.

```powershell
.\.venv\Scripts\python.exe scripts\cli.py importar-multifuente --desde 1981 --hasta 2024 [--activar]
```

Sin `--activar`, el dataset activo del estudio (NASA POWER + ONI) no cambia.

## 14.1 Qué se registra

| Producto | Dónde | Contenido |
|---|---|---|
| **CHIRPS + ERA5 + ONI – La Libertad** | Datos (esquema canónico) | `precip_mm` de CHIRPS v2.0 (0,05°); temperatura, humedad, viento, radiación y ET0 de ERA5 (0,25°); ONI. 10 puntos. |
| **ERA5 + ONI – La Libertad** | Datos (esquema canónico) | Las mismas variables, con la precipitación también de ERA5. Sirve para el análisis de sensibilidad a la fuente de lluvia. |
| **GloFAS v4 – caudal simulado mensual** | Entrenamiento anidado → fuente «caudal» | Media mensual del caudal diario simulado (m³/s) en 5 ríos: Moche, Chicama, Jequetepeque, Virú y Santa. **1997–2024**: Open-Meteo devuelve nulos antes de 1997. |
| `processed/Indices_climaticos_NOAA.csv` | Tabla auxiliar | Anomalía Niño 1+2, SOI, PDO y ONI mensuales. |
| `processed/ET0_ERA5_La_Libertad.csv` | Tabla auxiliar | ET0 FAO-56 mensual (mm/mes) por punto. |

## 14.2 Fuentes

| Fuente | Institución | Acceso | Licencia y cita |
|---|---|---|---|
| CHIRPS v2.0, mensual | Climate Hazards Center, UC Santa Barbara | COG globales en `data.chc.ucsb.edu`. Se lee sólo la ventana de La Libertad por rangos HTTP; no se descarga el archivo global de 24 MB. | CC BY 4.0. Funk et al. (2015), *Sci. Data* 2:150066 |
| ERA5 | ECMWF / Copernicus C3S, vía Open-Meteo | `archive-api.open-meteo.com`, datos diarios agregados a mensuales | CC BY 4.0. Hersbach et al. (2020), *QJRMS* 146:1999–2049; Open-Meteo |
| GloFAS v4 | Copernicus Emergency Management Service, vía Open-Meteo | `flood-api.open-meteo.com`, caudal diario | CC BY 4.0. Harrigan et al. (2020), *ESSD* 12:2043–2060 |
| Niño 1+2, SOI | NOAA Climate Prediction Center | `cpc.ncep.noaa.gov/data/indices/` | Dominio público |
| PDO (ERSSTv5) | NOAA NCEI | `ncei.noaa.gov/pub/data/cmb/ersst/v5/index/` | Dominio público |

## 14.3 Procesamiento

- **CHIRPS:** se toma la celda de 0,05° más cercana a cada punto. Los valores −9999 (océano) se tratan como faltantes. A esta resolución, OTU y SCH ya no comparten celda con TRU y HUA, así que se conservan los 10 puntos.
- **ERA5, sumas mensuales** (precipitación y ET0): sólo se calculan si el mes tiene todos sus días; si no, quedan como faltantes y no se extrapolan.
- **ERA5, viento:** se pasa de 10 m a 2 m con el perfil logarítmico FAO-56, ec. 47: u₂ = u₁₀ · 4,87 / ln(67,8·10 − 5,42) ≈ 0,748 · u₁₀.
- **ERA5, `evap_flux_mj`:** es la ET0 FAO-56 expresada como energía, ET0 (mm/día) × 2,45 MJ/kg (FAO-56, ec. 20). Es evapotranspiración **de referencia**, no la evapotranspiración real (`EVPTRNS`) de NASA POWER, así que no se mezclan datasets al comparar esta variable.
- **GloFAS:** para cada río se eligió, en una malla de ±0,1° alrededor del tramo bajo, la celda con mayor caudal medio del año 2000. Así la celda cae sobre el cauce principal y no sobre una ladera. La media mensual se calcula sólo con 25 o más días válidos.

## 14.4 Resultado de la importación (12/11/2026)

| Producto | Registro | Faltantes |
|---|---|---|
| CHIRPS + ERA5 + ONI | Dataset id 4, v1: 5 280 filas (10 puntos × 528 meses, 1981–2024), sin advertencias de validación | 0 % |
| ERA5 + ONI | Dataset id 5, v1: 5 280 filas | 0 % |
| GloFAS v4 | Serie de caudal id 2: 1 680 filas (5 ríos × 336 meses, 1997–2024) | 0 % |
| Índices NOAA | 528 meses (1981–2024) de Niño 1+2, SOI, PDO y ONI | 0 % |

**Lluvia media anual por punto (mm/año) según la fuente:**

| Punto | NASA POWER | CHIRPS | ERA5 |
|---|---|---|---|
| ASC (costa) | 158 | 45 | 161 |
| CHE (costa) | 224 | 26 | 220 |
| TRU (costa) | 189 | 161 | 206 |
| VIR (costa) | 88 | 134 | 186 |
| CAS | 351 | 271 | 581 |
| HUA | 325 | 969 | 1 261 |
| TAY | 529 | 884 | 2 158 |
| BOL | 698 | 1 115 | 2 573 |
| OTU | excluido | 533 | 2 279 |
| SCH | excluido | 806 | 2 594 |

**Lectura de la tabla:**
- En la **sierra**, CHIRPS da valores coherentes con la climatología andina conocida, del orden de 800–1 100 mm/año.
- NASA POWER **subestima** la lluvia de la sierra.
- ERA5 la **sobrestima** de 2 a 3 veces, un sesgo húmedo conocido de ERA5 sobre los Andes. Por eso el dataset ERA5 sólo debe usarse para el análisis de sensibilidad, no como fuente principal de lluvia.
- En la **costa hiperárida** las tres fuentes discrepan y su correlación mensual es baja o negativa. Con lluvias casi nulas, el SPI es poco informativo en esos puntos.
- La correlación mensual de CHIRPS con ERA5 en la sierra es de 0,80–0,89, y con NASA POWER de 0,60–0,68.

## 14.5 Limitaciones

- **No son observaciones in situ.** CHIRPS combina satélite con pluviómetros, entre ellos estaciones de SENAMHI, y representa la lluvia andina mejor que MERRA-2. Aun así puede fallar en la costa hiperárida y en eventos de El Niño costero.
- **ERA5 tiene 0,25°** y suaviza la orografía andina.
- **El caudal GloFAS es simulado**: lo produce el modelo LISFLOOD forzado con ERA5, no un aforo. En ríos regulados o con derivaciones (Gallito Ciego en el Jequetepeque, Chavimochic en el Santa y el Virú) puede sobrestimar el caudal. La celda del Santa está en el límite sur de la región. Úsese como referencia hasta tener series de ANA.
- **Niño 1+2, SOI y PDO** se guardan como tabla auxiliar, pero todavía **no son variables de los modelos**: incorporarlos exige ampliar el esquema canónico y la tabla `observations`, lo que requiere una migración.
- **PISCO (SENAMHI)** se distribuye por la IRI Data Library, que ahora exige iniciar sesión, por eso no se incluye. **ERA5 directo de Copernicus CDS** requiere una cuenta y una clave, por eso se usa la réplica de Open-Meteo.

- **Open-Meteo gratuito** pondera cada pedido por días y variables, con topes de unas 600 llamadas por minuto, 5 000 por hora y 10 000 por día. La importación completa tardó unas 11 horas, con una pausa de unas 9 horas por el tope diario. Se reanuda desde la caché.

## 14.6 Verificación

`tests/test_public_multi.py` funciona sin red, leyendo la caché cruda. Cubre:
- lectura de Niño 1+2, SOI y PDO, incluido el formato de ancho fijo de NOAA con valores pegados (`-1.7-999.9`);
- índice de celda de CHIRPS;
- agregación mensual de ERA5 con meses incompletos;
- conversión del viento a 2 m;
- equivalente energético de ET0;
- validación del esquema canónico;
- media mensual de GloFAS con el mínimo de días válidos.
