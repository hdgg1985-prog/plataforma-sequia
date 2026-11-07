# 5. Resultados de evaluación, validación estadística y pruebas

Todos los valores de este documento provienen de ejecuciones reales del 06/11/2026 en el equipo de
desarrollo (Windows 11, 8 hilos, Python 3.11.9). Las tablas completas se generan con
`python scripts/resumen_resultados.py` → [`_resultados_experimentos.md`](_resultados_experimentos.md); los
artefactos están en `artifacts/experimentos/exp_000N/` (`resultados.json`, predicciones OOF y de prueba,
historiales de Optuna, modelos con SHA-256) y en MLflow (`artifacts/mlflow.db`).

## 5.1 Datos utilizados

* **Dataset público** «NASA POWER + ONI – La Libertad», versión 2 (id 3): 8 celdas únicas × 528 meses (1981-01 a 2024-12) = 4 224 registros; SHA-256 `18a7de43…`. OTU y SCH se excluyeron por compartir celda con TRU y HUA (detectado por el EDA: series idénticas).
* Partición: entrenamiento hasta 2014 (≈3 240 filas), **prueba independiente 2015-01 a 2024-11** (≈950 filas). La prevalencia de sequía cae de ≈16 % (entrenamiento) a **4,8 %** (prueba): 2015–2024 fue más húmedo que la referencia 1981–2014 (sesgo de la climatología −0,56 SPI). Esto se confirma con el monitoreo de deriva (§5.6).
* Los datos semilla sintéticos (5 280 registros) se usaron sólo para el desarrollo y las pruebas automatizadas.

## 5.2 Experimentos definitivos (Optuna 15 ensayos/modelo, 5 pliegues de origen móvil, LOSO)

| Exp. | Tarea | h | Ganador | Métrica principal en prueba (IC95 bootstrap) | Persistencia | Climatología |
|---|---|---|---|---|---|---|
| 5 | Regresión SPI-3 | 1 | SVM (RBF) | RMSE 0,617 [0,469; 0,769]; *skill* vs. persistencia 0,198; R² 0,63 | RMSE 0,770 | RMSE 1,159 |
| 7 | Regresión SPI-3 | 3 | SVM (RBF) | RMSE 1,041 [0,868; 1,216]; *skill* vs. persistencia 0,210; vs. climatología 0,107 | RMSE 1,319 | RMSE 1,166 |
| 8 | Clasificación sequía | 1 | SVM (RBF) | AP 0,563 [0,404; 0,697]; AUC 0,957; MCC 0,536; sensibilidad 0,652; especificidad 0,965; ECE 0,018 | AP 0,376 | AP 0,060 (= prevalencia) |

### Regresión, h = 1 (experimento 5)

| Modelo | RMSE CV (media ± de) | RMSE prueba | MAE | Sesgo | R² | *Skill* vs. persistencia |
|---|---|---|---|---|---|---|
| Random Forest | 0,572 ± 0,055 | 0,664 | 0,477 | −0,129 | 0,571 | 0,137 |
| XGBoost | 0,557 ± 0,061 | 0,624 | 0,436 | −0,119 | 0,622 | 0,190 |
| **SVM (ganador)** | **0,512 ± 0,078** | 0,617 | 0,419 | −0,153 | 0,629 | 0,198 |
| Stacking temporal | 0,530 ± 0,054 | 0,604 | 0,422 | −0,056 | 0,646 | 0,216 |
| Votación ponderada | 0,523 ± 0,062 | 0,617 | 0,428 | −0,139 | 0,630 | 0,198 |

* **Friedman** sobre pliegues: χ² = 14,08, p = 0,007 → los modelos difieren. **Diebold–Mariano (CV, Holm)**: 10/15 pares significativos; todos los modelos superan a la persistencia; la SVM supera a RF y XGBoost. SVM vs. persistencia: DM = −4,27, p_Holm = 0,0004 (CV); en la prueba DM = −2,06 pero p_Holm = 0,38 (119 meses y corrección de Holm sobre 15 comparaciones: menor potencia).
* El **stacking** obtuvo el menor RMSE en prueba (0,604), pero no se eligió porque la selección usa sólo CV y su diferencia con la SVM no es significativa (DM-Holm). Los IC95 se solapan ampliamente.
* Sobreajuste bajo: entrenamiento 0,472 → CV 0,512 → prueba 0,617 (el aumento en prueba se explica en parte por el cambio de régimen húmedo).
* Robustez: con ruido de 20 % de la desviación estándar, RMSE 0,643 (+4 %); sin ONI, 0,625.
* Incertidumbre: intervalos conformales ±0,57 (80 %) y ±1,06 (95 %) con cobertura empírica 76,8 % y 94,9 %.

### Regresión, h = 3 (experimento 7)
Los cinco modelos mejoran a la persistencia (*skill* ≈ 0,19–0,21) y moderadamente a la climatología (0,09–0,11), pero el R² en prueba es ≈ 0 o negativo y **ninguna diferencia entre modelos es significativa** (Friedman p = 0,47; DM-Holm 0/15). El sesgo negativo (−0,40) refleja el periodo de prueba más húmedo que la referencia. **Conclusión:** a 3 meses la predictibilidad es limitada con estos predictores; la SVM se mantiene por su CV (0,915 ± 0,164) y estabilidad.

### Clasificación de sequía, h = 1 (experimento 8)

| Modelo | AP CV (media ± de) | AP prueba | AUC | MCC | F1 | Sensibilidad | Especificidad | Brier | ECE |
|---|---|---|---|---|---|---|---|---|---|
| Random Forest | 0,561 ± 0,183 | 0,476 | 0,936 | 0,413 | 0,442 | 0,457 | 0,969 | 0,061 | 0,126 |
| XGBoost | 0,530 ± 0,194 | 0,479 | 0,953 | 0,483 | 0,505 | 0,609 | 0,959 | 0,044 | 0,050 |
| **SVM (ganador)** | **0,606 ± 0,216** | 0,563 | 0,957 | 0,536 | 0,556 | 0,652 | 0,965 | **0,029** | **0,018** |
| Stacking temporal | 0,565 ± 0,184 | 0,555 | 0,954 | 0,555 | 0,575 | 0,543 | 0,982 | 0,054 | 0,091 |
| Votación ponderada | 0,583 ± 0,197 | 0,564 | 0,961 | 0,537 | 0,558 | 0,630 | 0,968 | 0,032 | 0,035 |

* La clase positiva (sequía) es binaria: no aplican promedios macro/micro. El umbral operativo maximiza F1 en OOF.
* SVM vs. persistencia (Brier, prueba): DM = −4,68, p_Holm = 0,0001. Friedman (AP por pliegue) no significativo (p = 0,36); McNemar-Holm: 1/10 pares con tasas de error distintas.
* La SVM es además la mejor calibrada (ECE 0,018). Con sólo ≈46 eventos de sequía en la prueba, los IC95 de AP son amplios.

## 5.3 Explicabilidad (resumen)

* **h = 1** (SVM, SHAP agnóstico): precipitación del mes previo, SPI-1 y SPI-3 actuales, lluvia de t−2 y ONI de t−1 → domina la **memoria de corto plazo** del índice (2 de los 3 meses del SPI-3 objetivo ya se conocen). Estabilidad: τ de Kendall 0,96; Jaccard top-10 0,98.
* **h = 3**: ganan peso SPI-12 y SPI-6 (memoria de largo plazo), la anomalía de temperatura y la tendencia del ONI, coherente con la persistencia de anomalías de gran escala. τ = 0,94.
* **Clasificación**: lluvia previa, SPI-1, lluvia acumulada de 3 meses y SPI-3. τ = 0,94; Jaccard LIME top-5 entre semillas = 0,43 (las explicaciones locales LIME son menos estables que SHAP: se recomienda priorizar SHAP).
* Las importancias son **contribuciones predictivas, no efectos causales**.

## 5.4 Transferencia espacial (dejar una estación fuera)

* Regresión h = 1, RMSE en la estación excluida: BOL 0,41 · TAY 0,52 · HUA 0,61 · CAS 0,66 · TRU 0,66 · CHE 0,66 · ASC 0,70 · VIR 0,72. Transfiere mejor a la sierra oriental (Marañón) y peor a la costa hiperárida, donde el SPI es menos informativo.
* Clasificación: AP de 0,13 (HUA) a 0,73 (TRU); la variabilidad indica que las alertas en subcuencas sin historia propia deben usarse con cautela.

## 5.5 Respuesta a la pregunta de investigación

> ¿Los modelos multivariados mejoran el pronóstico frente a modelos estadísticos de referencia?

**Sí a 1 mes**: los cinco modelos reducen el RMSE del SPI-3 entre 14 % y 22 % frente a la persistencia y entre 43 % y 48 % frente a la climatología, con diferencias significativas en validación de origen móvil (DM-Holm p < 0,001), y la alerta de sequía duplica con creces la precisión promedio de la persistencia (0,56 vs. 0,38) con buena calibración. **A 3 meses la mejora frente a la persistencia (≈21 %) no alcanza significancia tras la corrección por comparaciones múltiples** y la mejora frente a la climatología es pequeña. Los híbridos igualan, pero no superan significativamente, al mejor modelo individual (SVM), que es además más simple y rápido.

## 5.6 Monitoreo (deriva) sobre 2015–2024

PSI/KS con referencia de entrenamiento: 10 variables con cambio importante, encabezadas por SPI-12 (PSI 0,67; media 0,00 → 0,77), anomalía de temperatura (0,55; 0,00 → +0,53 °C), SPI-6 (0,47) y ONI (0,31; −0,02 → +0,23). La alerta es **genuina**: el periodo reciente es más húmedo y cálido que 1981–2014, por lo que se recomienda actualizar el periodo de referencia del SPI y reentrenar periódicamente. (Una versión previa del cálculo del PSI daba falsos positivos en variables discretas —latitud, longitud y altitud—; se corrigió y se agregó una prueba unitaria.)

## 5.7 Trazabilidad de las ejecuciones (incluye las descartadas)

| Exp. | Estado | Motivo |
|---|---|---|
| 1, 3 | Finalizados, reemplazados por 5 y 7 | Primera ejecución; métricas idénticas a 5 y 7 (reproducibilidad verificada con semilla 42) |
| 2 | **Error** | Falla real de `permutation_importance` con híbridos de clasificación; corregida (`xai.permutation_global` con evaluador explícito) y cubierta por `test_global_explanations_work_for_hybrid_classifiers` |
| 4 | Finalizado, reemplazado | La selección usaba métricas OOF agregadas en lugar de la media por pliegue (ganaba stacking) |
| 6 | Finalizado, reemplazado | El MCC por pliegue usaba umbral 0,5 en lugar del umbral operativo (ganaba RF) |
| — | Corrección de robustez | Al detener una ejecución de pruebas a mitad de un entrenamiento quedaron experimentos «EJECUTANDO» que bloqueaban la cola; se agregó la recuperación de procesos huérfanos al iniciar la API |
| 5, 7, 8 | **Definitivos, en producción** | Promovidos mediante `POST /models/{id}/promote` (registrado en `deployments` y en la bitácora) |

## 5.8 Pruebas automatizadas

Ejecución final: `python -m pytest tests -rA` (Windows 11, Python 3.11.9, pytest 9.2.0) → **79 aprobadas, 0 fallidas, 0 omitidas en 18 min 10 s** (registro completo en `logs/pytest_final.log`, no incluido en el ZIP). Después se añadieron 6 pruebas (restauración de respaldos, importador SENAMHI en sus formatos documentados y carga SENAMHI por API): `python -m pytest -m "not lento"` → **68 aprobadas en 3 min 41 s**; las 17 pruebas `lento` (entrenamiento extremo a extremo) no se repitieron porque esos cambios no tocan el entrenamiento. Total: 85 pruebas.

| Archivo | N.º | Qué verifica |
|---|---|---|
| `test_ml_unit.py` | 15 | Reproducibilidad de la semilla, validación y limpieza de esquema, SPI ~ N(0,1), causalidad de las características, brecha del origen móvil, ausencia de fuga en la prueba, métricas con valores conocidos, Holm, Diebold–Mariano, McNemar, Friedman, PSI (incluye variables discretas), umbral operativo |
| `test_models.py` | 6 | Los 5 modelos entrenan y predicen (regresión y clasificación), pesos de votación que suman 1, eficiencia de SHAP (base + Σ contribuciones = predicción), explicabilidad global/LIME de híbridos de clasificación, niveles de alerta |
| `test_reports.py` | 4 | PDF (`pypdf`), DOCX (`python-docx`) y XLSX (`openpyxl`) válidos, con tablas, figuras e interpretación; exportación de tabla individual a Excel |
| `test_api.py` | 25 | Salud, login correcto/incorrecto, 401 sin token, matriz RBAC (11 casos), permisos por operación, política de contraseñas y CRUD de usuarios, bloqueo tras 5 intentos, flujo de recuperación de contraseña de un solo uso, permisos configurables sin código, bitácora (campos, sin secretos, cadena íntegra, **UPDATE/DELETE rechazados por PostgreSQL**, exportación), carga/validación de archivos (CSV inválido, extensión prohibida), consulta filtrada, EDA, errores estructurados, recuperación de procesos huérfanos |
| `test_e2e.py` | 17 | Entrenamiento completo de los 5 modelos (regresión y clasificación) vía API, resultados con pruebas estadísticas y SHAP, despliegue automático del ganador, predicción individual con explicación e intervalo, SPI observado para monitoreo, lote, entrada inválida, exportación, **12 reportes (4 tipos × 3 formatos) abiertos con sus librerías**, deriva, promoción y reversión, dashboard diferenciado por rol, respaldo `pg_dump` |
| `test_frontend.py` | 12 | Cada una de las 12 vistas de Streamlit se ejecuta con una sesión real contra la API sin excepciones (AppTest) |

Las pruebas de integración usan una base PostgreSQL separada (`cds_hidrico_test`), creada y migrada automáticamente.

## 5.9 Verificación del despliegue local

* PostgreSQL 16.2 en 127.0.0.1:5433 (roles `cds_owner`/`cds_app`), API en http://127.0.0.1:8000 (`/api/v1/health` → `ok`), frontend en http://localhost:8501.
* Verificado en el navegador: inicio de sesión, navegación por permisos, dashboard con datos reales, EDA con 10 figuras y 6 tablas, exportación PNG (300 ppp)/SVG/HTML de figuras y Excel de tablas.
* Reportes de muestra generados por la API con datos reales en `entregables/reportes/` (científico ×4, gestión ×3, operacional ×3, auditoría ×3).
* **No verificado:** despliegue con Docker Compose (Docker no disponible en el equipo).
