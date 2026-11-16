# 12. Inferencia individual (Fase 6)

Menú **Predicción → «Inferencia individual trazable»**. El modo v1 (modelo en producción, individual y por lotes) se conserva.

## 12.1 Tareas y modelos realmente soportados

| Tarea | Estado | Modelo |
|---|---|---|
| Clasificación del riesgo de sequía (SPI-3 ≤ −1 en t+h) | Disponible | release `REL-CLA-H1-…`: SVM, h = 1 mes, NASA POWER + ONI (no sintético), **experimental** |
| Regresión del SPI-3 (adimensional) | Disponible | releases `REL-REG-H1-…` y `REL-REG-H3-…`: SVM, h = 1 y 3 meses, **experimentales** |
| Regresión de caudal (m³/s) | **No disponible** | No hay modelo de despliegue ni caudales observados reales |
| Inferencia de imagen | **No disponible** | No hay modelo de visión con una tarea certificada (etiquetas de referencia y validación) |

**Releases:** el usuario elige una versión registrada; la plataforma nunca usa «el último modelo» automáticamente.
- Al registrar un release se verifica el SHA-256 del artefacto contra el registrado al entrenar, se **firma con HMAC** y se guarda su certificación.
- Al cargarlo se verifican la firma y el SHA-256.
- **Aprobar** un release requiere el permiso `modelos:editar`, que tenga certificación y que **no** haya sido entrenado con datos sintéticos.
- Los tres releases reales quedaron como experimentales: su aprobación es una decisión del responsable.

## 12.2 Entrada y validaciones (`ml/inference/individual.py`)

**Modo de entrada:** se elige la estación y la fecha de emisión (mes), y los predictores se construyen con el **FeatureBuilder guardado**, usando solo observaciones ≤ t. Opcionalmente se pueden modificar algunos predictores; la modificación queda registrada como análisis exploratorio.

**La entrada se rechaza** (con explicación de qué corregir) cuando:
- trae la variable objetivo o información futura (`y_spi3`, `y_drought`, `target_date`…);
- trae variables que el modelo no espera o valores no numéricos;
- la estación no se usó en el entrenamiento («No evaluable»);
- la fecha no tiene observaciones;
- el SPI-3 no es calculable.

**Uso exclusivo del pipeline guardado:** solo se llama a `predict` o `predict_proba`, nunca a `fit` (lo verifica una prueba). Los faltantes se imputan con la mediana de entrenamiento del propio pipeline.

**Aplicabilidad:** se compara la entrada con los **deciles de entrenamiento guardados en el artefacto** (mínimo, máximo, P10 y P90), los rangos físicos, la fracción de faltantes y el periodo frente al inicio de la prueba.
- Etiquetas posibles: «Sin alertas de entrada detectadas», «Precaución: …», «No evaluable: …» y «No utilizable para operación: dataset de demostración».
- Se declara que son comprobaciones **marginales**: no demuestran que el caso pertenezca al dominio de validez del modelo.

## 12.3 Severidad

Tabla versionada `severity_rules`, que la aplicación solo puede leer. La regla inicial es **`spi_mckee_omm` v1.0**:

| Umbral | Categoría |
|---|---|
| SPI-3 pronosticado ≤ −1 | Sequía moderada |
| ≤ −1,5 | Sequía severa |
| ≤ −2 | Sequía extrema |

- Fuente: McKee et al. (1993) y OMM (2012), *Guía del usuario del SPI*, OMM-N.º 1090.
- Registra responsable, vigencia y la advertencia de que es una **categoría de visualización**, no un aviso oficial ni una severidad hidrológica.
- **Clasificación:** no hay regla configurada, así que se muestra «**Severidad no configurada**». La clase predicha usa solo el umbral guardado en el artefacto, elegido con predicciones fuera de pliegue.
- **Caudal:** sin regla.
- **Corrección del predictor v1:** sus niveles de clasificación usaban umbrales inventados (0,7 y 0,6·umbral) y había un nivel «VIGILANCIA» en SPI −0,5. Se eliminaron: la v1 ahora usa solo las categorías McKee/OMM y «score ≥ umbral».

## 12.4 Incertidumbre y explicación

- **Regresión:** intervalo de **predicción** (no de confianza) conformal dividido, con residuos fuera de pliegue de la validación de origen móvil, al 80 % y 95 %.
  - Se informa la cobertura empírica en la prueba independiente: 76,8 % y 94,9 % a h = 1.
  - Se advierte que la cobertura nominal no está garantizada.
  - La entrada individual nunca recalibra el intervalo.
- **Clasificación:** probabilidades por clase (suman 1) con su tipo, por ejemplo «calibración de Platt interna (SVC)», y el ECE en la prueba.
  - No hay conjuntos de predicción calibrados, así que no se muestra ningún intervalo.
- **Explicación:** SHAP PermutationExplainer con semilla 42 y un fondo de 40 filas de la muestra de entrenamiento guardada. Es reproducible y aditiva (valor base + Σ contribuciones ≈ score).
  - Se rotula como factores **asociados** al score, no causas ni recomendaciones.
  - Para los modelos tabulares no hay explicación visual, porque Grad-CAM++ está deshabilitado.

## 12.5 Certificación (evidencia global, reutilizada)

Del experimento que produjo el modelo se toman:
- CV de origen móvil con 5 pliegues (media, DE y valores por pliegue);
- métricas en la prueba independiente con su IC95 por bootstrap de bloques;
- las referencias;
- Friedman y Diebold–Mariano frente a la persistencia;
- la calibración.

Se presentan como evidencia del modelo en una colección de casos; **nunca** se aplica una prueba estadística a una sola predicción.

## 12.6 Registro, auditoría, ficha y permisos

- **Registro:** `inference_records` es inmutable para la aplicación y guarda inferencia_id, usuario y roles, release, tarea, horizonte, estación, fecha, **hash de la entrada** y el registro completo (entrada, resultado, severidad con su regla, incertidumbre, explicación, aplicabilidad y advertencias).
- **Bitácora:** `inferencia_individual` registra hashes resumidos, la severidad y la regla, sin secretos ni archivos.
- **Ficha:** se exporta en PDF, Word o Excel con la plantilla v2: entradas, resultado, severidad y su fuente, incertidumbre, explicación con gráfico, aplicabilidad, certificación y advertencias. Lleva el rótulo «DEMOSTRACIÓN — DATOS SINTÉTICOS» o «release experimental» cuando corresponde.
- **Permisos:**
  - Validar: `prediccion:ver`.
  - Predecir: `prediccion:ejecutar`, y exige `confirmar = true`: no hay inferencias automáticas.
  - Exportar: `prediccion:exportar`.
  - Registrar o aprobar releases: `modelos:editar`.

## 12.7 Verificación (07/11/2026)

**Pruebas automatizadas:**
- `tests/test_inference.py`: 8 pruebas que cubren las obligatorias 1 a 16:
  - contrato, rechazo de información futura y reproducibilidad;
  - uso exclusivo del pipeline y ausencia de intervalo sin calibración;
  - aplicabilidad y estación no soportada;
  - validez de probabilidades y separación entre score, umbral y clase;
  - reglas trazables y vigencia;
  - visual deshabilitada para tabulares;
  - integración por la API (releases, semilla no aprobable, imagen no disponible, confirmación, permisos, bitácora, ficha y firma alterada).

**Prueba de humo con el release real** `REL-REG-H1` (HUA, emisión 2024-06):
- SPI-3 pronosticado −0,14, categoría «Normal»;
- intervalo de predicción conformal;
- «Sin alertas de entrada detectadas»;
- estado «demostración», porque el release es experimental;
- severidad «Sin categoría de sequía según la regla».

## 12.8 Limitaciones y datos necesarios

- No hay modelo de caudal ni modelo de imagen certificados.
- Las comprobaciones de dominio son marginales; no se implementó una medida multivariada de fuera de distribución.
- Los modelos se entrenaron con reanálisis NASA POWER, no con estaciones. Para un uso operativo se necesitan:
  - validación con estaciones del SENAMHI y caudales de la ANA;
  - un modelo de despliegue entrenado con todos los datos;
  - una prueba final independiente;
  - reglas de severidad hidrológica aprobadas por la autoridad del agua.
