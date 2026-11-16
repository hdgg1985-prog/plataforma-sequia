# 8. Entrenamiento con validación cruzada anidada 5 × 3 (Fase 2)

Menú **Inteligencia artificial → Entrenamiento anidado 5×3** (`frontend/views/entrenamiento_anidado.py`). El entrenamiento previo (menú *Entrenamiento*) no se modificó.

## 8.1 Adaptación al proyecto

El prompt se escribió para «AquaRiesgo» (`aquariesgo/modeling.py`, `streamlit_app/`), pero se implementó en **plataforma_hidrica**. Además, la plataforma no tenía caudales ni datos semanales, así que se tomaron estas decisiones explícitas:

| Requisito del prompt | Implementación |
|---|---|
| Regresión del caudal en m³/s | Fuente **caudal**: series hidrométricas semanales o mensuales cargadas por el usuario (`station_code, date, caudal_m3s`; opcionales `precip_mm`, `t2m_c`). La frecuencia se infiere del paso de las fechas. |
| Clasificación del riesgo de sequía | Fuente **spi**: SPI-3(t+h) ≤ −1. Fuente **caudal**: caudal(t+h) ≤ percentil 20 de la estación y mes calendario del periodo de referencia. En ambos casos es binaria. |
| Horizontes de 1, 2 y 4 semanas | Horizonte de 1, 2 o 4 **periodos del dataset**: semanas si la serie es semanal, meses si es mensual. La interfaz muestra la unidad. |
| Datasets mensuales sin caudal | Se puede hacer regresión del **SPI-3**, rotulada como adimensional y «no es caudal». |
| `python -m aquariesgo.cli train-nested` | `python -m ml.nested.cli train-nested` (CLI versionada 1.0). |
| Roles Analista y Administrador | Permisos `anidado:*` para Superadministrador, Administrador y Científico de datos. El Analista tiene ver, crear, ejecutar y exportar; el Auditor, solo ver; Consulta, ninguno. **El invitado del enlace público**, aunque tenga rol Analista, no puede iniciar ni cancelar entrenamientos. |

## 8.2 Diseño de validación

Implementado en `ml/nested/splits.py`.

- **Fechas de emisión:** se toma `metadata` con las columnas `date` (emisión) y `target_date` (= date + h). Las fechas de emisión únicas son comunes a todas las estaciones.
- **Externo (`make_outer_splits`):**
  - El 50 % final de las fechas se divide en **5 ventanas contiguas** de validación (origen móvil).
  - El entrenamiento de cada pliegue contiene todas las filas con `target_date < inicio de la validación`. Así el entrenamiento es expansivo y la purga es de al menos h: la última emisión usada es `inicio − h`.
- **Interno (`make_inner_splits`):** se aplica la misma regla dentro de cada `outer_train`. El 40 % final se divide en **3 ventanas**, que solo usa Optuna.
- **Frontera común:** la frontera entre entrenamiento y validación es por fecha y vale para todas las estaciones a la vez.
- **Referencia sin fuga:** el SPI (gamma), las climatologías, la mediana de caudal y los umbrales P20 se ajustan solo con datos anteriores a la **primera ventana de validación**, sea externa o interna. Ninguna transformación ve un periodo de validación.
- **Datos insuficientes:** se exigen al menos 3 fechas por ventana de validación y 24 fechas de entrenamiento. Si no se cumplen, el programa lanza `InsufficientDataError` con lo que falta.
  - No se reduce el número de pliegues.
  - No se cambia a una partición aleatoria.
  - En clasificación, `check_classes` exige ambas clases en cada entrenamiento y cada validación, internos y externos. Si falta alguna, la ejecución se bloquea; no se inventa un AUC.

**Secuencia por modelo y pliegue externo** (`ml/nested/engine.py`):
1. Se crea un estudio Optuna independiente (TPE, semilla `seed + 1000·k`). Cada ensayo se ajusta en los 3 `inner_train` y se evalúa en los 3 `inner_val`; el objetivo es la media de la métrica.
2. Se guardan los mejores hiperparámetros y el historial de ensayos.
3. En clasificación, el umbral se elige con las predicciones OOF **internas**, maximizando la exactitud balanceada o con un recall mínimo.
4. Se reentrena un único pipeline en `outer_train` y se predice `outer_val` **una sola vez**.
5. Se calculan las métricas, las referencias (persistencia y climatología de `outer_train`) y, después de las métricas, la importancia por permutación como análisis explicativo.

Al final hay **5 observaciones externas por modelo**. En modo comparativo, todos los candidatos usan las mismas particiones.

Una prueba automática con un modelo espía verifica que ningún ajuste use filas de `outer_val` y que cada `outer_val` se prediga exactamente una vez, como última predicción de su pliegue.

## 8.3 Modelos y espacios de búsqueda

Los rangos se documentan también en la interfaz (`GET /nested/options`).

- **Clasificación:**
  - Regresión logística (C de 1e-4 a 1e3, en escala logarítmica; class_weight).
  - Random Forest (200–800 árboles; profundidad None, 4, 8, 12 o 20; …).
  - SVC (C de 1e-3 a 1e3; kernel lineal o RBF; gamma scale, auto o logarítmica; escalador estándar o robusto; el puntaje se toma de `decision_function`, por lo que no se reporta Brier).
  - XGBoost (100–800 árboles; profundidad 2–8; learning rate de 0,01 a 0,3; …; `scale_pos_weight` calculado con el `y` del entrenamiento recibido).
  - **Stacking temporal RF + LightGBM con metamodelo logístico.** Las metacaracterísticas son predicciones OOF de 3 ventanas cronológicas y purgadas *dentro* del entrenamiento. Si no hay datos para generarlas sin fuga, el modelo se marca como «no evaluable».
- **Regresión:**
  - Ridge (alpha de 1e-4 a 1e4).
  - Random Forest.
  - SVR (epsilon de 0,001 a 0,5 sobre el objetivo estandarizado con la media y la DE del entrenamiento; la salida queda en m³/s).
  - XGBoost (`reg:squarederror`).
  - **Híbrido persistencia + residuo LightGBM:** ŷ = valor(t) + residuo, donde el residuo es y(t+h) − valor(t). Las filas sin caudal observado en la fecha de emisión se excluyen; nunca se imputan con el futuro.
- **Ensayos:**
  - Prueba rápida: de 1 a 3 ensayos, rotulada «NO científica».
  - Evaluación: 20 por defecto, con un rango de 5 a 50.
  - El número de ensayos nunca se cambia en silencio. El presupuesto de tiempo, si se agota, **cancela** la ejecución, que no se presenta como completa.

## 8.4 Métricas

- **Clasificación:**
  - Optuna optimiza el ROC-AUC binario o, si se elige antes de ejecutar, el PR-AUC.
  - Métricas externas: ROC-AUC, PR-AUC, precisión, recall, F1, exactitud balanceada, especificidad y matriz de confusión.
  - El Brier se reporta solo para salidas logísticas (regresión logística y stacking).
- **Regresión:**
  - Optuna minimiza el RMSE.
  - Métricas externas: MAE, RMSE, sesgo y R², en las unidades del objetivo.
  - Habilidad frente a persistencia y climatología.
  - Error por estación, por mes y por magnitud (terciles de `outer_train`).
- **Agregación por pliegue externo:** media, DE, mediana, mínimo, máximo e IC95 t entre pliegues, con la advertencia de que es exploratorio. Las predicciones agrupadas se presentan solo de forma descriptiva.

## 8.5 Ejecución, monitoreo y persistencia

- **Lanzamiento:** la API lanza la CLI con `subprocess.Popen` y una lista de argumentos, sin `shell`. No pasa credenciales ni datos en la línea de comandos: el dataset se carga por su ID y se verifica su SHA-256.
- **Archivos por ejecución:**
  - `artifacts/anidado/<run_id>/events.jsonl`: eventos de progreso.
  - `stdout.jsonl`
  - `stderr.log`: log de errores.
  - `results.json`: resultados.
  - Modelos de cada pliegue externo firmados con HMAC (`*.joblib` + `*.sig`). `load_signed` solo deserializa si la firma es válida. Estos modelos no son modelos de despliegue.
- **Estados:** `queued`, `running`, `completed`, `failed` y `cancelled`.
  - Se ejecuta una sola corrida a la vez y las demás esperan en cola.
  - Una corrida idéntica que esté activa se bloquea; si ya se completó, hay que marcar «repetir».
- **Cancelación:** se hace mediante el archivo `CANCELAR` y se aplica entre ensayos o pliegues. Los pliegues completados se conservan.
- **Procesos huérfanos:** al apagar la API se terminan los procesos hijos. Al iniciarla, las corridas que habían quedado activas se marcan como fallidas.
- **Monitoreo en Streamlit:** usa `st.fragment(run_every=2)`, que solo consulta la API; el proceso trabajador nunca llama a Streamlit. Muestra:
  - estado, pliegue externo e interno, ensayo y etapa;
  - progreso y tiempo restante aproximado;
  - mejor métrica interna e hiperparámetros del pliegue actual;
  - resultados de los pliegues concluidos, separados de los provisionales.
- **Tabla `nested_runs`:**
  - run_id, usuario, roles, inicio y fin (UTC);
  - dataset, SHA-256, tarea, objetivo, horizonte, modelos, semilla, configuración y hash de configuración;
  - pliegues completados, resumen, versiones y error saneado.
- **Bitácora:**
  - Se registran el inicio, la solicitud de cancelación, la finalización, la cancelación, el fallo, la carga de series y las exportaciones.
  - El sondeo de progreso y las miniaturas no se registran petición por petición.

## 8.6 Figuras y tablas

Todas llevan un pie que indica qué muestra, la unidad, qué incluye, la interpretación admisible, las limitaciones y la relación con la vigilancia. Las figuras se descargan en PNG a 600 ppp o SVG, y las tablas en Excel.

**Figuras y tablas disponibles:**
- diagrama de la CV anidada;
- configuración y fronteras temporales;
- resultados por pliegue y resumen entre pliegues;
- historial de Optuna y estabilidad de hiperparámetros;
- curvas ROC/PR y matrices de confusión por pliegue más un agregado descriptivo;
- errores de regresión y observado frente a predicho;
- error por estación;
- comparación con persistencia y climatología;
- comparación pareada de modelos;
- importancia intrínseca y por permutación;
- duración por pliegue, que no es una métrica científica.

**Reporte Excel por ejecución:** incluye la configuración, la validación 5×3, las métricas por pliegue, el resumen, los hiperparámetros, el historial de Optuna, las advertencias y las versiones.

## 8.7 Verificación (07/11/2026)

**Pruebas automatizadas:**
- `tests/test_nested.py`: 11 pruebas que cubren las obligatorias 1 a 11 y 13 a 15.
- `tests/test_nested_api.py`: 2 pruebas que cubren la 12 y una integración completa: semilla sintética, verificación, ejecución real en subproceso, 5 pliegues, SHA-256, reporte, duplicados y bitácora.

**Comprobación con el dataset real NASA POWER v2:** con 5 × 3 resulta evaluable en clasificación y regresión con h = 1, 2 y 4.
- Referencia sin fuga: 1981–1994.
- Ventanas externas: de 2003 a 2024.
- Ningún problema de clases.

## 8.8 Limitaciones y datos necesarios

- **No hay caudales reales en la plataforma.** Antes de afirmar cualquier desempeño en cuencas de La Libertad se necesitan series de caudal observado de la ANA (SNIRH) o del SENAMHI para las estaciones de las cuencas Moche, Chicama, Virú, Jequetepeque y del Marañón.
  - Deben ser semanales o mensuales, cubrir al menos 15–20 años, tener pocos vacíos y venir con metadatos de la estación.
  - Para la clasificación del riesgo convendría además un umbral de sequía hidrológica acordado con la autoridad del agua, en lugar del P20.
- La semilla de caudal es **sintética**: solo comprueba el flujo.
- **No incluido en esta fase:**
  - el protocolo de transferencia espacial a estaciones no vistas;
  - el modelo de despliegue entrenado con todos los datos.
- El stacking y la SVM son costosos: el modo comparativo con 20 ensayos puede tardar horas en este equipo.
- El IC95 entre pliegues es descriptivo: hay solo 5 pliegues y están relacionados en el tiempo.
