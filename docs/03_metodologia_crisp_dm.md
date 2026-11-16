# 3. Metodología CRISP-DM, datos, algoritmos y validación

## Fase 1 – Comprensión del negocio

Ver `01_analisis_y_requerimientos.md` (diagnóstico, objetivos, interesados, alcance, KPI, riesgos, criterios de éxito y casos de uso).

**Justificación.** *Científica*: evaluar si modelos multivariados (con ENSO y memoria de humedad) superan a la persistencia y la climatología en el pronóstico del SPI-3, y si transfieren entre subcuencas. *Tecnológica*: plataforma reproducible y auditable. *Económica*: la agricultura de riego de Chavimochic, Chicama y Jequetepeque depende de la oferta andina; anticipar déficits reduce pérdidas. *Ambiental*: gestión del agua bajo variabilidad ENSO y cambio climático. *Social*: alertas tempranas para comunidades altoandinas y juntas de usuarios.

**Alcance.** Pronóstico mensual de SPI-3 y probabilidad de sequía a 1–6 meses en puntos representativos. **Fuera de alcance**: caudales, balance hídrico, demanda, pronóstico diario.

## Fase 2 – Comprensión de los datos

### Datasets

| Campo | Datos semilla | NASA POWER (meteorología) | NOAA CPC ONI | SENAMHI (integración preparada) |
|---|---|---|---|---|
| Nombre | Semilla sintética La Libertad | POWER Monthly & Annual – punto | Oceanic Niño Index (ERSSTv5) | Datos hidrometeorológicos de estaciones |
| URL | — (generado: `ml/data/synthetic.py`) | https://power.larc.nasa.gov/api/temporal/monthly/point | https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt | https://www.senamhi.gob.pe/?p=descarga-datos-hidrometeorologicos |
| Institución | Plataforma | NASA Langley Research Center | NOAA Climate Prediction Center | SENAMHI (Perú) |
| Actualización | Generado al cargar | Consultado el 06/11/2026 (respuesta cruda en `datasets/raw/nasa_power/`) | Consultado el 06/11/2026 | No descargado (requiere gestión/registro) |
| Licencia | No aplica: **sintético** | Datos abiertos de la NASA, cita requerida | Dominio público (EE. UU.) | Términos de uso de SENAMHI |
| Registros × variables | 5 280 × 11 (10 puntos × 528 meses) | 4 224 × 11 tras excluir celdas duplicadas (8 puntos × 528 meses) | 1 de ONI por mes desde 1950 | Variable |
| Cobertura | 1981–2024; La Libertad | 1981-01 a 2024-12; celdas ~0,5° × 0,625° | 1950–presente; Pacífico ecuatorial | Según estación |
| Relación con el problema | Probar la plataforma | Precipitación → SPI; temperatura, humedad, viento, radiación → demanda atmosférica | Forzante principal de la variabilidad interanual en el norte del Perú | Fuente preferente in situ |

**Diccionario de datos** (`ml/data/schema.py::DICTIONARY`, endpoint `GET /api/v1/data-dictionary`): `station_code` (texto), `date` (mes), `precip_mm` (mm/mes, 0–2000), `t2m_c`, `tmax_c`, `tmin_c` (°C), `rh_pct` (%, 0–100), `wind_ms` (m/s), `radiation_mj`, `evap_flux_mj` (MJ/m²/día), `oni` (°C).

**Calidad y limitaciones (dataset público, medido por el EDA):** sin faltantes salvo radiación (6,8 % – NASA POWER no la ofrece para 1981–1983); sin duplicados de clave; **4 puntos caían en 2 celdas compartidas** (OTU=TRU, SCH=HUA), por lo que se excluyeron OTU y SCH (registrado en la procedencia de la versión); la lluvia de reanálisis subestima los totales andinos (p. ej., ~325 mm/año en la celda de Huamachuco) y no reproduce bien las lluvias costeras de El Niño: el SPI, al ser relativo a la climatología de cada celda, atenúa pero no elimina este sesgo.

**No se presentan datos sintéticos como reales:** cada dataset lleva `is_synthetic`, la fuente es `SINTETICO` y la interfaz, el dashboard y los reportes muestran advertencias.

### EDA (`ml/eda/eda.py`)
Estadística descriptiva con asimetría/curtosis; histogramas y diagramas de caja; faltantes por variable y estación; duplicados de clave y **series idénticas**; atípicos por 1,5·RIC; correlación de Spearman; climatología mensual; series temporales; tendencia Mann–Kendall/Sen; mapa por punto; comparación costa vs. sierra (Mann–Whitney); correlación ONI–SPI-3; distribución de la variable objetivo y desbalance (~16 % de meses en sequía); sesgos de representatividad.

## Fase 3 – Preparación de los datos

1. **Validación de esquema** (`schema.validate`): columnas obligatorias, fechas, estaciones del catálogo, rangos físicos, duplicados, huecos, longitud mínima.
2. **Limpieza reproducible** (`schema.clean`): elimina fechas inválidas y duplicados (conserva el primero), **anula** (no recorta) valores físicamente imposibles y completa el calendario mensual; todo queda en `quality.etl` de la versión.
3. **SPI** (`preprocessing/spi.py`): acumulación de 1, 3, 6 y 12 meses; gamma por estación y mes calendario (Thom, 1958) con distribución mixta para ceros y probabilidad de centro de masa (Stagge et al., 2015); **parámetros ajustados sólo con el periodo de entrenamiento**.
4. **Características causales** (`preprocessing/features.py`): lluvia (log1p) del mes y rezagos, acumulados 3/6/12, SPI-1/3/6/12, rezagos y cambio del SPI-3, temperatura y su anomalía, rango térmico, humedad y su anomalía, viento, radiación, evapotranspiración, ONI con rezagos 1 y 3 y tendencia, estacionalidad (seno/coseno del mes de referencia y del mes objetivo), latitud, longitud, altitud y región. **Toda variable usa información ≤ t.**
5. **Objetivos**: `y_spi3 = SPI-3(t + h)`; `y_drought = 1[y_spi3 ≤ −1]`.
6. **Pipeline sklearn** (ajustado dentro de cada pliegue): *winsorización* 0,5–99,5 % (los extremos climáticos son reales: se acotan, no se eliminan), imputación por mediana y estandarización (necesaria para SVM).
7. **Desbalance**: `class_weight="balanced"`/`scale_pos_weight` y umbral operativo que maximiza F1 en predicciones OOF (nunca en la prueba).
8. **Particiones**: prueba independiente = fechas de referencia ≥ 2015-01; entrenamiento = fechas **objetivo** < 2015-01 (ningún objetivo de entrenamiento cae en la prueba). CV de **origen móvil** (ventana creciente, 5 pliegues) con **brecha de h meses**.

## Fase 4 – Modelado

### Algoritmos individuales (`ml/algorithms/individual.py`)
| Modelo | Fundamento | Espacio de búsqueda (Optuna) |
|---|---|---|
| Random Forest | *Bagging* de árboles con submuestreo de variables (Breiman, 2001) | `n_estimators` 100–400, `max_depth` 4–14, `min_samples_leaf` 2–25, `max_features` 0,2–1 |
| XGBoost | *Gradient boosting* con regularización L2 (Chen & Guestrin, 2016) | `n_estimators` 100–600, `max_depth` 2–8, `learning_rate` 0,01–0,3 (log), `subsample`, `colsample_bytree`, `min_child_weight`, `reg_lambda` |
| SVM (RBF) | Máximo margen con *kernel* gaussiano; SVR ε-insensible / SVC con calibración de Platt | `C` 0,05–50 (log), `gamma` 10⁻³–0,5 (log), `epsilon` 0,01–0,5 |

### Híbridos (`ml/hybrid_models/hybrid.py`)
1. **Stacking temporal**: ŷ = g(f_RF, f_XGB, f_SVM), g = Ridge (regresión) o regresión logística (clasificación). Las entradas de g son predicciones **fuera de muestra en orden temporal** (TimeSeriesSplit con brecha), no predicciones optimistas dentro de muestra. Hiperparámetro: regularización α del metamodelo. *Ventaja*: aprende combinaciones y corrige sesgos. *Limitación*: costo y menor interpretabilidad.
2. **Votación ponderada por error inverso** (Bates & Granger, 1969): ŷ = Σ wᵢ fᵢ, wᵢ ∝ (1/Lᵢ)^p con Lᵢ = MSE o Brier fuera de muestra; p ∈ [0, 4] optimizado (p = 0 → promedio simple; p = 1 → combinación óptima de pronósticos insesgados independientes). *Ventaja*: robusta, pesos interpretables. *Limitación*: no explota la correlación entre errores.

Ambos son híbridos **metodológicamente justificados** (combinación de modelos heterogéneos con pesos aprendidos fuera de muestra), no simples promedios ad hoc.

### Entrenamiento y optimización
Semillas fijas (42); TPE de Optuna con poda por mediana, objetivo = media de la métrica principal en los pliegues de origen móvil; registro de cada ensayo (`optuna_<modelo>.csv`) y en MLflow; tiempos de entrenamiento e inferencia; artefacto `joblib` con el *FeatureBuilder*, umbral, intervalo conformal, muestra de fondo para SHAP y estadísticas de referencia para deriva.
Los hiperparámetros de combinación de los híbridos se optimizan con las predicciones OOF de los modelos base en orden temporal (meta-aprendizaje con bloques previos), lo que evita reentrenar las bases en cada ensayo.

### Métricas
*Regresión*: MAE, RMSE, sesgo, R², correlación, *skill* vs. persistencia y climatología, POD/FAR de sequía derivados del pronóstico continuo. *Clasificación (binaria, clase positiva = sequía)*: exactitud, precisión, sensibilidad, especificidad, F1, exactitud balanceada, MCC, matriz de confusión, ROC/AUC, PR/AP, Brier, ECE y diagrama de fiabilidad. No se reportan promedios macro/micro porque la tarea es binaria. Las métricas de clasificación no se aplican a la regresión.

### Validación estadística (`ml/evaluation/stats_tests.py`)
| Prueba | Uso y justificación |
|---|---|
| Origen móvil con brecha | Respeta la dependencia temporal (validación cruzada estándar filtraría el futuro) |
| CV anidada (opcional) | Externa: últimos 3 pliegues; interna: Optuna con origen móvil → estima el optimismo de la sintonización |
| Bootstrap de bloques móviles (12 meses) | IC95 de la métrica principal en prueba conservando autocorrelación y dependencia espacial del mismo mes |
| Friedman + Wilcoxon-Holm | k modelos sobre los mismos pliegues sin normalidad (Demšar, 2006); baja potencia con 5 pliegues (se informa) |
| Diebold–Mariano (HLN) | Comparación pareada de pronósticos con pérdidas autocorrelacionadas; serie mensual de pérdidas promediadas entre estaciones; corrección de Holm |
| McNemar (exacta si n < 25) | Errores de dos clasificadores sobre las mismas observaciones |
| Robustez | Ruido gaussiano de 5/10/20 % de la desviación estándar en variables continuas y supresión del ONI |
| Sobreajuste | Métrica en entrenamiento vs. CV vs. prueba |
| Sensibilidad de hiperparámetros | Importancia fANOVA de Optuna y dispersión del objetivo entre ensayos |
| Estabilidad | Desviación y coeficiente de variación entre pliegues |

### Selección del ganador (`Experiment.select`)
Puntaje multicriterio **sólo con CV**, usando como estimador la **media por pliegue** (el mismo objetivo que optimiza Optuna; las métricas calculadas sobre las predicciones OOF agregadas se informan, pero no deciden, porque mezclan periodos con calibración distinta): métrica principal 40 %, secundaria 15 % (MAE / MCC), estabilidad 15 %, generalización (brecha entrenamiento–CV) 10 %, interpretabilidad 10 %, costo 10 %. **Parsimonia**: si un modelo más interpretable tiene puntaje a ≤ 0,05 y no difiere significativamente (DM-Holm, p ≥ 0,05), se prefiere. Nunca se elige por Accuracy. El ganador se evalúa en la prueba independiente, que no participó en optimización ni selección.

## Fase 5 – Evaluación y explicabilidad
* **Global**: SHAP TreeExplainer (RF, XGB) o PermutationExplainer agnóstico (SVM e híbridos); importancia por permutación en prueba; dependencia SHAP de las 4 variables principales.
* **Local**: SHAP de cada predicción (se cumple la propiedad de eficiencia: base + Σ contribuciones = predicción; verificado en `test_local_explanation_sums_to_prediction`) y reglas LIME.
* **Estabilidad**: τ de Kendall y Jaccard top-10 de la jerarquía SHAP en remuestreos *bootstrap*; Jaccard top-5 de LIME entre semillas.
* **Errores**: por estación, mes objetivo y categoría de SPI; 10 mayores errores; **transferencia LOSO** (entrenar sin una estación y evaluar en ella).
* **Incertidumbre**: intervalos conformales divididos con residuos OOF (80 % y 95 %) y su cobertura empírica en prueba.
* **Causalidad**: la interfaz y los reportes distinguen asociación (correlación), contribución predictiva (SHAP/LIME) y causalidad (no evaluada).

## Fase 6 – Despliegue
API REST, frontend, PostgreSQL, registro de modelos con etapas (`candidato` → `produccion` → `archivado`), despliegue automático del primer ganador, promoción/reversión manual auditada, monitoreo de deriva (PSI, KS) y de degradación (MAE operacional vs. MAE de CV × 1,25 cuando el SPI observado del mes objetivo está disponible), reentrenamiento con el mismo diseño experimental. Ver `04_manuales.md`.
