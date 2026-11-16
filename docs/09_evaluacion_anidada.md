# 9. Evaluación de modelos de la CV anidada 5 × 3 (Fase 3)

Menú **Inteligencia artificial → Evaluación y explicabilidad → «Ejecuciones anidadas 5×3 (Fase 3)»**. La evaluación de experimentos holdout existente se conserva.

## 9.1 Principio

La Fase 3 **evalúa sin entrenar**:
- Lee `results.json` de ejecuciones anidadas **finalizadas**, ya sean completadas o canceladas con sus pliegues parciales.
- Recalcula las métricas a partir de las predicciones de `outer_val` guardadas por la Fase 2, que se calcularon una vez por pliegue con hiperparámetros y umbral elegidos en los pliegues internos.
- No llama a Optuna, no reajusta, no recalibra y no modifica la ejecución.
- Una prueba automática hace fallar la evaluación si intentara construir un modelo o crear un estudio de Optuna.

## 9.2 Fuentes consumidas de la Fase 2

Por cada observación externa se usan:
- `run_id`, modelo, tarea, horizonte y pliegue;
- `fecha`, `fecha_objetivo`, `estacion` e `y`;
- `puntaje` o `prediccion` (y la etiqueta predicha);
- el umbral del pliegue y su origen;
- el tipo de puntaje (probabilidad o decisión) y si la probabilidad está calibrada;
- las predicciones de **persistencia y climatología por fila**;
- los hiperparámetros por pliegue y el mejor valor interno, rotulado «Optuna, no externo».

**Migración aditiva:**
- La Fase 2 ahora también guarda por fila `persistencia`, `climatologia` y `fecha_objetivo`, y por pliegue `tipo_puntaje`, `probabilidad_calibrada` y `origen_umbral`.
- Las ejecuciones antiguas se siguen leyendo: usan las referencias agregadas guardadas y las pruebas pareadas contra referencias aparecen como «no evaluable».
- La tabla nueva `nested_evaluations` (migración `e5f6a7b8c9d0`) guarda los registros de evaluación. La aplicación solo puede leerla e insertar en ella.

## 9.3 Integridad, antes de cualquier métrica

Se comprueba:
- cuántos pliegues hay, de los 5 esperados, y si sus identificadores son únicos;
- que cada fila tenga observado y predicción;
- que las probabilidades estén en [0, 1] y que no haya clases desconocidas;
- que haya ambas clases en cada pliegue;
- las observaciones que aparezcan en más de un `outer_val`: no se eliminan ni se reponderan, se informan;
- que todos los modelos tengan las mismas filas (estación, fecha) en cada pliegue;
- que haya un solo dataset, horizonte, objetivo y tarea;
- si los datos son sintéticos.

Un pliegue no evaluable se presenta con su motivo. **No se asigna AUC = 0,5** ni se inventan clases.

## 9.4 Métricas

- **Binaria:**
  - n y prevalencia;
  - matriz de confusión en conteos y normalizada por fila;
  - accuracy, como métrica complementaria;
  - exactitud balanceada, precisión (PPV), recall de la clase de riesgo, especificidad y F1;
  - ROC-AUC, precisión promedio y área bajo la curva PR.
  - Brier y log loss solo con probabilidades calibradas documentadas en la Fase 2.
  - La clase positiva se puede elegir, y por defecto es 1 = riesgo.
- **Multiclase:** se implementa y se prueba, aunque los objetivos actuales son binarios.
  - Métricas por clase con su soporte y promedios macro, micro y ponderado.
  - ROC/PR one-vs-rest por clase, indicando las clases sin AUC calculable.
- **Regresión:**
  - MAE, RMSE, sesgo (predicción − observación) y mediana del error absoluto, en las unidades del objetivo.
  - R², que coincide con el NSE (1 − SSE/SST con la media del pliegue), con aviso cuando la varianza es baja.
  - KGE (2009) con sus componentes r, α y β.
  - RMSE, MAE y habilidad frente a persistencia y climatología en el **mismo pliegue**.
  - No se usa MAPE.
- **Umbral:** el registrado en la Fase 2 se usa por defecto. Si el usuario lo cambia, el análisis se rotula como **sensibilidad exploratoria** y la configuración original se conserva.
- **Intervalos de predicción:** no están disponibles, porque la Fase 2 no los almacenó, y no se reconstruyen con `outer_val`.

## 9.5 Pruebas estadísticas

- **Por pliegue (unidad = pliegue externo):**
  - Friedman global, que requiere al menos 3 modelos.
  - Wilcoxon signed-rank bilateral por pares, con empates tratados por «zsplit», corrección de Holm y tamaño del efecto (diferencia mediana y rango-biserial pareada).
  - Los pliegues incompletos se excluyen y se informan.
  - Con menos de 5 pliegues el resultado se rotula «exploratorio».
  - Se advierte que con n = 5 el p mínimo exacto es 0,0625: la ausencia de significancia no demuestra equivalencia.
- **Errores pareados:**
  - Diebold–Mariano sobre la serie de diferencias de pérdida **por fecha**, promediando entre estaciones, para no tratar las filas como réplicas.
  - La varianza se estima con HAC Newey–West, con L = max(h−1, ⌊n^{1/3}⌋), y corrección de Harvey–Leybourne–Newbold.
  - Se complementa con un **bootstrap de bloques móviles** sobre esa serie, con bloque de longitud max(h, n^{1/3}), 2000 réplicas y semilla 42.
  - La pérdida es cuadrática en regresión y de Brier en clasificación, esta última solo si ambos modelos dan probabilidades.
  - Los p-valores se corrigen por Holm.
- **Clasificación comparativa («ranking»):** se rotula **EXPLORATORIA** porque elegir un ganador con los mismos 5 resultados externos introduce sesgo de selección. Se recomienda una prueba final independiente o una validación externa.

## 9.6 Salidas, captions, persistencia y RBAC

- **Captions:** cada tabla y figura lleva un caption que indica:
  - qué representa, variable y unidad, alcance y muestras;
  - método, interpretación permitida y advertencia;
  - implicación para la vigilancia, sin ser una alerta oficial.
  - Las mismas funciones (`ml/evaluation/eval_outputs.py`) alimentan la interfaz y los reportes **PDF, Word y Excel**.
- **Bloque para no especialistas:** separa Resultado, Interpretación y Límite.
- **Caché determinista:** la clave combina run_id, SHA-256, modelos y configuración, tanto en la API como en Streamlit. Si cambia cualquiera de ellos, se recalcula.
- **Bitácora:** registra el inicio del análisis, el guardado, las exportaciones y los errores con un mensaje seguro.
- **Permisos:**
  - Evaluar: `anidado:ver`, que incluye al Auditor.
  - Guardar el registro: `anidado:crear`, sin acceso para el invitado.
  - Exportar: `anidado:exportar`.
  - El rol Consulta no tiene acceso.

## 9.7 Verificación (07/11/2026)

- `tests/test_nested_eval.py`: 13 pruebas que cubren las obligatorias 1 a 18. Incluye una integración Fase 2 → Fase 3 en la que la DM y el bootstrap contra la persistencia resultan evaluables.
- `tests/test_nested_api.py`: incluye la prueba 19 (permisos), el guardado, la exportación, la bitácora y que la ejecución no se modifique.
- La prueba 20 es la suite rápida completa; su resultado se registra en el informe de entrega.

## 9.8 Limitaciones y datos necesarios

- Solo hay ejecuciones con **datos sintéticos** en la base de prueba y ninguna en la base principal: todo análisis actual es demostrativo.
- Para afirmar desempeño en cuencas de La Libertad se necesitan:
  - caudales observados de la ANA (SNIRH) o del SENAMHI con 15–20 años de registro, para correr la Fase 2 con datos reales;
  - una **prueba final independiente**: un periodo posterior no usado en la CV anidada;
  - una **validación externa** en estaciones no vistas, con un protocolo espacial aparte.
- Los intervalos de predicción y las curvas de calibración no están disponibles: la Fase 2 no almacena intervalos y solo la regresión logística y el stacking dan probabilidades de salida logística.
