
### Experimento 1 – NASA-regresion-h1 (regresion, horizonte 1 mes(es); dataset versión 3)

Entrenamiento 1981-03-01–2014-11-01 (3240 filas); prueba 2015-01-01–2024-11-01 (952 filas); estaciones: ASC, BOL, CAS, CHE, HUA, TAY, TRU, VIR; prevalencia de sequía en prueba 4.8%; Optuna 15 ensayos; 5 pliegues; duración 15.1 min.

| Modelo | rmse CV (media ± de) | rmse prueba | mae prueba | sesgo prueba | r2 prueba | skill_vs_persistencia prueba | skill_vs_climatologia prueba | IC95 rmse prueba | Entren. (s) |
|---|---|---|---|---|---|---|---|---|---|
| Random Forest | 0.572 ± 0.055 | 0.664 | 0.477 | -0.129 | 0.571 | 0.137 | 0.427 | [0.518, 0.802] | 7.0 |
| XGBoost | 0.557 ± 0.061 | 0.624 | 0.436 | -0.119 | 0.622 | 0.190 | 0.462 | [0.488, 0.765] | 1.4 |
| Máquina de vectores de soporte (RBF) **(ganador)** | 0.512 ± 0.078 | 0.617 | 0.419 | -0.153 | 0.629 | 0.198 | 0.467 | [0.469, 0.769] | 1.6 |
| Híbrido 1 – Stacking temporal (RF+XGB+SVM → metamodelo) | 0.530 ± 0.054 | 0.604 | 0.422 | -0.056 | 0.646 | 0.216 | 0.479 | [0.458, 0.747] | 27.3 |
| Híbrido 2 – Votación ponderada por error inverso | 0.523 ± 0.062 | 0.617 | 0.428 | -0.139 | 0.630 | 0.198 | 0.468 | [0.476, 0.760] | 24.6 |
| Referencia – Persistencia | — | 0.770 | 0.529 | -0.001 | 0.424 | 0.000 | 0.336 | [0.594, 0.931] | — |
| Referencia – Climatología | — | 1.159 | 0.894 | -0.561 | -0.306 | -0.506 | 0.000 | [0.959, 1.390] | — |

**Selección:** Máquina de vectores de soporte (RBF). 
Puntajes multicriterio (CV): Máquina de vectores de soporte (RBF) 0.723; Híbrido 2 – Votación ponderada por error inverso 0.682; Híbrido 1 – Stacking temporal (RF+XGB+SVM → metamodelo) 0.625; XGBoost 0.449; Random Forest 0.282.

**Friedman** (pliegues): χ² = 14.08, p = 0.0070.
**Diebold–Mariano (CV, Holm):** 10 de 15 pares significativos: random_forest vs svm, random_forest vs stacking, random_forest vs voting, random_forest vs persistencia, xgboost vs svm, xgboost vs voting, xgboost vs persistencia, svm vs persistencia, stacking vs persistencia, voting vs persistencia.
Ganador vs. persistencia (CV): DM = -4.27, p Holm = 0.0004.
Ganador vs. persistencia (prueba): DM = -2.06, p Holm = 0.3785.

**Sobreajuste (Máquina de vectores de soporte (RBF)):** entrenamiento 0.472, CV 0.517, prueba 0.617.
**Robustez (rmse del ganador):** ruido_5pct_sd: 0.618; ruido_10pct_sd: 0.625; ruido_20pct_sd: 0.643; sin_oni_imputado: 0.625; base_sin_perturbar: 0.617.

**Explicabilidad (SHAP PermutationExplainer (independiente del modelo)):** variables principales: Precipitación t−1 (log1p mm) (0.411), SPI-1 actual (0.328), SPI-3 actual (0.276), Precipitación t−2 (log1p mm) (0.177), ONI t−1 (°C) (0.153). Estabilidad: τ Kendall = 0.96, Jaccard top-10 = 0.98; Jaccard LIME top-5 entre semillas = 1.00.
**Incertidumbre:** intervalo 80 % = ±0.57, 95 % = ±1.06 (SPI); cobertura en prueba 76.8% y 94.9%.
**Transferencia LOSO (rmse):** ASC 0.703; BOL 0.408; CAS 0.658; CHE 0.664; HUA 0.606; TAY 0.519; TRU 0.659; VIR 0.723.
**Desempeño por estación (prueba, rmse):** ASC 0.703; BOL 0.364; CAS 0.635; CHE 0.675; HUA 0.594; TAY 0.521; TRU 0.647; VIR 0.723.

### Experimento 3 – NASA-regresion-h3 (regresion, horizonte 3 mes(es); dataset versión 3)

Entrenamiento 1981-03-01–2014-09-01 (3224 filas); prueba 2015-01-01–2024-09-01 (936 filas); estaciones: ASC, BOL, CAS, CHE, HUA, TAY, TRU, VIR; prevalencia de sequía en prueba 4.9%; Optuna 15 ensayos; 5 pliegues; duración 7.5 min.

| Modelo | rmse CV (media ± de) | rmse prueba | mae prueba | sesgo prueba | r2 prueba | skill_vs_persistencia prueba | skill_vs_climatologia prueba | IC95 rmse prueba | Entren. (s) |
|---|---|---|---|---|---|---|---|---|---|
| Random Forest | 0.962 ± 0.207 | 1.063 | 0.817 | -0.380 | -0.083 | 0.194 | 0.088 | [0.879, 1.269] | 1.7 |
| XGBoost | 0.986 ± 0.237 | 1.058 | 0.811 | -0.376 | -0.072 | 0.198 | 0.093 | [0.872, 1.265] | 0.2 |
| Máquina de vectores de soporte (RBF) **(ganador)** | 0.915 ± 0.164 | 1.041 | 0.800 | -0.398 | -0.039 | 0.210 | 0.107 | [0.868, 1.216] | 1.2 |
| Híbrido 1 – Stacking temporal (RF+XGB+SVM → metamodelo) | 0.976 ± 0.235 | 1.060 | 0.815 | -0.426 | -0.078 | 0.196 | 0.090 | [0.892, 1.232] | 13.7 |
| Híbrido 2 – Votación ponderada por error inverso | 0.934 ± 0.185 | 1.043 | 0.799 | -0.387 | -0.043 | 0.209 | 0.105 | [0.868, 1.236] | 11.5 |
| Referencia – Persistencia | — | 1.319 | 0.996 | 0.004 | -0.667 | 0.000 | -0.131 | [1.040, 1.619] | — |
| Referencia – Climatología | — | 1.166 | 0.899 | -0.562 | -0.303 | 0.116 | 0.000 | [0.986, 1.383] | — |

**Selección:** Máquina de vectores de soporte (RBF). 
Puntajes multicriterio (CV): Máquina de vectores de soporte (RBF) 0.891; Híbrido 2 – Votación ponderada por error inverso 0.613; Random Forest 0.431; XGBoost 0.217; Híbrido 1 – Stacking temporal (RF+XGB+SVM → metamodelo) 0.188.

**Friedman** (pliegues): χ² = 3.52, p = 0.4748.
**Diebold–Mariano (CV, Holm):** 0 de 15 pares significativos: ninguno.
Ganador vs. persistencia (CV): DM = -2.78, p Holm = 0.0876.
Ganador vs. persistencia (prueba): DM = -2.38, p Holm = 0.2826.

**Sobreajuste (Máquina de vectores de soporte (RBF)):** entrenamiento 0.887, CV 0.926, prueba 1.041.
**Robustez (rmse del ganador):** ruido_5pct_sd: 1.041; ruido_10pct_sd: 1.042; ruido_20pct_sd: 1.040; sin_oni_imputado: 1.046; base_sin_perturbar: 1.041.

**Explicabilidad (SHAP PermutationExplainer (independiente del modelo)):** variables principales: SPI-12 actual (0.110), SPI-6 actual (0.076), Anomalía de temperatura (°C) (0.056), SPI-1 actual (0.055), Tendencia ONI 3 meses (°C) (0.053). Estabilidad: τ Kendall = 0.94, Jaccard top-10 = 0.97; Jaccard LIME top-5 entre semillas = 0.67.
**Incertidumbre:** intervalo 80 % = ±1.13, 95 % = ±1.87 (SPI); cobertura en prueba 76.3% y 92.9%.
**Transferencia LOSO (rmse):** ASC 1.178; BOL 0.645; CAS 0.993; CHE 1.115; HUA 1.052; TAY 0.991; TRU 1.035; VIR 1.255.
**Desempeño por estación (prueba, rmse):** ASC 1.156; BOL 0.627; CAS 0.987; CHE 1.125; HUA 1.048; TAY 0.982; TRU 1.035; VIR 1.253.

### Experimento 4 – NASA-clasificacion-h1 (clasificacion, horizonte 1 mes(es); dataset versión 3)

Entrenamiento 1981-03-01–2014-11-01 (3240 filas); prueba 2015-01-01–2024-11-01 (952 filas); estaciones: ASC, BOL, CAS, CHE, HUA, TAY, TRU, VIR; prevalencia de sequía en prueba 4.8%; Optuna 15 ensayos; 5 pliegues; duración 10.5 min.

| Modelo | average_precision CV (media ± de) | average_precision prueba | auc_roc prueba | mcc prueba | f1 prueba | recall prueba | especificidad prueba | balanced_accuracy prueba | brier prueba | ece prueba | IC95 average_precision prueba | Entren. (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Random Forest | 0.561 ± 0.183 | 0.476 | 0.936 | 0.413 | 0.442 | 0.457 | 0.969 | 0.713 | 0.061 | 0.126 | [0.306, 0.597] | 1.5 |
| XGBoost | 0.530 ± 0.194 | 0.479 | 0.953 | 0.483 | 0.505 | 0.609 | 0.959 | 0.784 | 0.044 | 0.050 | [0.342, 0.589] | 0.4 |
| Máquina de vectores de soporte (RBF) | 0.606 ± 0.216 | 0.563 | 0.957 | 0.536 | 0.556 | 0.652 | 0.965 | 0.808 | 0.029 | 0.018 | [0.404, 0.697] | 0.9 |
| Híbrido 1 – Stacking temporal (RF+XGB+SVM → metamodelo) **(ganador)** | 0.565 ± 0.184 | 0.555 | 0.954 | 0.555 | 0.575 | 0.543 | 0.982 | 0.763 | 0.054 | 0.091 | [0.385, 0.664] | 11.2 |
| Híbrido 2 – Votación ponderada por error inverso | 0.583 ± 0.197 | 0.564 | 0.961 | 0.537 | 0.558 | 0.630 | 0.968 | 0.799 | 0.032 | 0.035 | [0.409, 0.669] | 11.8 |
| Referencia – Persistencia | — | 0.376 | 0.867 | 0.360 | 0.391 | 0.391 | 0.969 | 0.680 | 0.045 | 0.043 | [0.202, 0.499] | — |
| Referencia – Climatología | — | 0.060 | 0.575 | 0.000 | 0.000 | 0.000 | 1.000 | 0.500 | 0.055 | 0.089 | [0.027, 0.102] | — |

**Selección:** Híbrido 1 – Stacking temporal (RF+XGB+SVM → metamodelo). 
Puntajes multicriterio (CV): Híbrido 1 – Stacking temporal (RF+XGB+SVM → metamodelo) 0.778; Máquina de vectores de soporte (RBF) 0.503; Híbrido 2 – Votación ponderada por error inverso 0.497; XGBoost 0.406; Random Forest 0.384.

**Friedman** (pliegues): χ² = 4.32, p = 0.3644.
**Diebold–Mariano (CV, Holm):** 10 de 15 pares significativos: random_forest vs xgboost, random_forest vs svm, random_forest vs stacking, random_forest vs voting, random_forest vs persistencia, xgboost vs stacking, xgboost vs voting, svm vs stacking, stacking vs voting, stacking vs persistencia.
Ganador vs. persistencia (CV): DM = 4.99, p Holm = 0.0000.
Ganador vs. persistencia (prueba): DM = 1.51, p Holm = 0.4032.
**McNemar (CV, Holm):** 1 de 10 pares con tasas de error distintas.

**Sobreajuste (Híbrido 1 – Stacking temporal (RF+XGB+SVM → metamodelo)):** entrenamiento 0.812, CV 0.672, prueba 0.555.
**Robustez (average_precision del ganador):** ruido_5pct_sd: 0.550; ruido_10pct_sd: 0.552; ruido_20pct_sd: 0.536; sin_oni_imputado: 0.566; base_sin_perturbar: 0.555.

**Explicabilidad (SHAP PermutationExplainer (independiente del modelo)):** variables principales: SPI-1 actual (0.108), Precipitación t−1 (log1p mm) (0.088), SPI-3 actual (0.059), Precipitación acumulada 3 meses (log1p mm) (0.032), Cambio mensual del SPI-3 (0.023). Estabilidad: τ Kendall = 0.94, Jaccard top-10 = 0.89; Jaccard LIME top-5 entre semillas = 0.67.
**Transferencia LOSO (average_precision):** ASC 0.350; BOL 0.698; CAS 0.520; CHE 0.591; HUA 0.167; TAY 0.696; TRU 0.698; VIR 0.310.
**Desempeño por estación (prueba, exactitud):** ASC 0.975; BOL 0.941; CAS 0.958; CHE 0.975; HUA 0.992; TAY 0.924; TRU 0.983; VIR 0.941.

### Experimento 5 – NASA-regresion-h1-v2 (regresion, horizonte 1 mes(es); dataset versión 3)

Entrenamiento 1981-03-01–2014-11-01 (3240 filas); prueba 2015-01-01–2024-11-01 (952 filas); estaciones: ASC, BOL, CAS, CHE, HUA, TAY, TRU, VIR; prevalencia de sequía en prueba 4.8%; Optuna 15 ensayos; 5 pliegues; duración 8.8 min.

| Modelo | rmse CV (media ± de) | rmse prueba | mae prueba | sesgo prueba | r2 prueba | skill_vs_persistencia prueba | skill_vs_climatologia prueba | IC95 rmse prueba | Entren. (s) |
|---|---|---|---|---|---|---|---|---|---|
| Random Forest | 0.572 ± 0.055 | 0.664 | 0.477 | -0.129 | 0.571 | 0.137 | 0.427 | [0.518, 0.802] | 4.9 |
| XGBoost | 0.557 ± 0.061 | 0.624 | 0.436 | -0.119 | 0.622 | 0.190 | 0.462 | [0.488, 0.765] | 0.4 |
| Máquina de vectores de soporte (RBF) **(ganador)** | 0.512 ± 0.078 | 0.617 | 0.419 | -0.153 | 0.629 | 0.198 | 0.467 | [0.469, 0.769] | 0.8 |
| Híbrido 1 – Stacking temporal (RF+XGB+SVM → metamodelo) | 0.530 ± 0.054 | 0.604 | 0.422 | -0.056 | 0.646 | 0.216 | 0.479 | [0.458, 0.747] | 18.7 |
| Híbrido 2 – Votación ponderada por error inverso | 0.523 ± 0.062 | 0.617 | 0.428 | -0.139 | 0.630 | 0.198 | 0.468 | [0.476, 0.760] | 18.9 |
| Referencia – Persistencia | — | 0.770 | 0.529 | -0.001 | 0.424 | 0.000 | 0.336 | [0.594, 0.931] | — |
| Referencia – Climatología | — | 1.159 | 0.894 | -0.561 | -0.306 | -0.506 | 0.000 | [0.959, 1.390] | — |

**Selección:** Máquina de vectores de soporte (RBF). 
Puntajes multicriterio (CV): Máquina de vectores de soporte (RBF) 0.733; Híbrido 2 – Votación ponderada por error inverso 0.663; Híbrido 1 – Stacking temporal (RF+XGB+SVM → metamodelo) 0.612; XGBoost 0.443; Random Forest 0.295.

**Friedman** (pliegues): χ² = 14.08, p = 0.0070.
**Diebold–Mariano (CV, Holm):** 10 de 15 pares significativos: random_forest vs svm, random_forest vs stacking, random_forest vs voting, random_forest vs persistencia, xgboost vs svm, xgboost vs voting, xgboost vs persistencia, svm vs persistencia, stacking vs persistencia, voting vs persistencia.
Ganador vs. persistencia (CV): DM = -4.27, p Holm = 0.0004.
Ganador vs. persistencia (prueba): DM = -2.06, p Holm = 0.3785.

**Sobreajuste (Máquina de vectores de soporte (RBF)):** entrenamiento 0.472, CV 0.512, prueba 0.617.
**Robustez (rmse del ganador):** ruido_5pct_sd: 0.618; ruido_10pct_sd: 0.625; ruido_20pct_sd: 0.643; sin_oni_imputado: 0.625; base_sin_perturbar: 0.617.

**Explicabilidad (SHAP PermutationExplainer (independiente del modelo)):** variables principales: Precipitación t−1 (log1p mm) (0.411), SPI-1 actual (0.328), SPI-3 actual (0.276), Precipitación t−2 (log1p mm) (0.177), ONI t−1 (°C) (0.153). Estabilidad: τ Kendall = 0.96, Jaccard top-10 = 0.98; Jaccard LIME top-5 entre semillas = 1.00.
**Incertidumbre:** intervalo 80 % = ±0.57, 95 % = ±1.06 (SPI); cobertura en prueba 76.8% y 94.9%.
**Transferencia LOSO (rmse):** ASC 0.703; BOL 0.408; CAS 0.658; CHE 0.664; HUA 0.606; TAY 0.519; TRU 0.659; VIR 0.723.
**Desempeño por estación (prueba, rmse):** ASC 0.703; BOL 0.364; CAS 0.635; CHE 0.675; HUA 0.594; TAY 0.521; TRU 0.647; VIR 0.723.

### Experimento 6 – NASA-clasificacion-h1-v2 (clasificacion, horizonte 1 mes(es); dataset versión 3)

Entrenamiento 1981-03-01–2014-11-01 (3240 filas); prueba 2015-01-01–2024-11-01 (952 filas); estaciones: ASC, BOL, CAS, CHE, HUA, TAY, TRU, VIR; prevalencia de sequía en prueba 4.8%; Optuna 15 ensayos; 5 pliegues; duración 7.2 min.

| Modelo | average_precision CV (media ± de) | average_precision prueba | auc_roc prueba | mcc prueba | f1 prueba | recall prueba | especificidad prueba | balanced_accuracy prueba | brier prueba | ece prueba | IC95 average_precision prueba | Entren. (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Random Forest **(ganador)** | 0.561 ± 0.183 | 0.476 | 0.936 | 0.413 | 0.442 | 0.457 | 0.969 | 0.713 | 0.061 | 0.126 | [0.306, 0.597] | 1.5 |
| XGBoost | 0.530 ± 0.194 | 0.479 | 0.953 | 0.483 | 0.505 | 0.609 | 0.959 | 0.784 | 0.044 | 0.050 | [0.342, 0.589] | 0.4 |
| Máquina de vectores de soporte (RBF) | 0.606 ± 0.216 | 0.563 | 0.957 | 0.536 | 0.556 | 0.652 | 0.965 | 0.808 | 0.029 | 0.018 | [0.404, 0.697] | 0.8 |
| Híbrido 1 – Stacking temporal (RF+XGB+SVM → metamodelo) | 0.565 ± 0.184 | 0.555 | 0.954 | 0.555 | 0.575 | 0.543 | 0.982 | 0.763 | 0.054 | 0.091 | [0.385, 0.664] | 10.6 |
| Híbrido 2 – Votación ponderada por error inverso | 0.583 ± 0.197 | 0.564 | 0.961 | 0.537 | 0.558 | 0.630 | 0.968 | 0.799 | 0.032 | 0.035 | [0.409, 0.669] | 11.1 |
| Referencia – Persistencia | — | 0.376 | 0.867 | 0.360 | 0.391 | 0.391 | 0.969 | 0.680 | 0.045 | 0.043 | [0.202, 0.499] | — |
| Referencia – Climatología | — | 0.060 | 0.575 | 0.000 | 0.000 | 0.000 | 1.000 | 0.500 | 0.055 | 0.089 | [0.027, 0.102] | — |

**Selección:** Random Forest. 
Puntajes multicriterio (CV): Random Forest 0.656; Máquina de vectores de soporte (RBF) 0.606; Híbrido 1 – Stacking temporal (RF+XGB+SVM → metamodelo) 0.588; Híbrido 2 – Votación ponderada por error inverso 0.586; XGBoost 0.386.

**Friedman** (pliegues): χ² = 4.32, p = 0.3644.
**Diebold–Mariano (CV, Holm):** 10 de 15 pares significativos: random_forest vs xgboost, random_forest vs svm, random_forest vs stacking, random_forest vs voting, random_forest vs persistencia, xgboost vs stacking, xgboost vs voting, svm vs stacking, stacking vs voting, stacking vs persistencia.
Ganador vs. persistencia (CV): DM = 4.55, p Holm = 0.0001.
Ganador vs. persistencia (prueba): DM = 3.50, p Holm = 0.0052.
**McNemar (CV, Holm):** 1 de 10 pares con tasas de error distintas.

**Sobreajuste (Random Forest):** entrenamiento 0.784, CV 0.561, prueba 0.476.
**Robustez (average_precision del ganador):** ruido_5pct_sd: 0.480; ruido_10pct_sd: 0.470; ruido_20pct_sd: 0.461; sin_oni_imputado: 0.481; base_sin_perturbar: 0.476.

**Explicabilidad (SHAP TreeExplainer):** variables principales: SPI-3 actual (0.133), SPI-1 actual (0.121), SPI-6 actual (0.042), SPI-12 actual (0.035), SPI-3 en t−1 (0.025). Estabilidad: τ Kendall = 0.98, Jaccard top-10 = 1.00; Jaccard LIME top-5 entre semillas = 0.67.
**Transferencia LOSO (average_precision):** ASC 0.191; BOL 0.650; CAS 0.408; CHE 0.216; HUA 0.167; TAY 0.649; TRU 0.444; VIR 0.243.
**Desempeño por estación (prueba, exactitud):** ASC 0.975; BOL 0.916; CAS 0.950; CHE 0.958; HUA 0.983; TAY 0.908; TRU 0.958; VIR 0.908.

### Experimento 7 – NASA-regresion-h3-v2 (regresion, horizonte 3 mes(es); dataset versión 3)

Entrenamiento 1981-03-01–2014-09-01 (3224 filas); prueba 2015-01-01–2024-09-01 (936 filas); estaciones: ASC, BOL, CAS, CHE, HUA, TAY, TRU, VIR; prevalencia de sequía en prueba 4.9%; Optuna 15 ensayos; 5 pliegues; duración 6.1 min.

| Modelo | rmse CV (media ± de) | rmse prueba | mae prueba | sesgo prueba | r2 prueba | skill_vs_persistencia prueba | skill_vs_climatologia prueba | IC95 rmse prueba | Entren. (s) |
|---|---|---|---|---|---|---|---|---|---|
| Random Forest | 0.962 ± 0.207 | 1.063 | 0.817 | -0.380 | -0.083 | 0.194 | 0.088 | [0.879, 1.269] | 1.1 |
| XGBoost | 0.986 ± 0.237 | 1.058 | 0.811 | -0.376 | -0.072 | 0.198 | 0.093 | [0.872, 1.265] | 0.2 |
| Máquina de vectores de soporte (RBF) **(ganador)** | 0.915 ± 0.164 | 1.041 | 0.800 | -0.398 | -0.039 | 0.210 | 0.107 | [0.868, 1.216] | 1.0 |
| Híbrido 1 – Stacking temporal (RF+XGB+SVM → metamodelo) | 0.976 ± 0.235 | 1.060 | 0.815 | -0.426 | -0.078 | 0.196 | 0.090 | [0.892, 1.232] | 7.8 |
| Híbrido 2 – Votación ponderada por error inverso | 0.934 ± 0.185 | 1.043 | 0.799 | -0.387 | -0.043 | 0.209 | 0.105 | [0.868, 1.236] | 8.6 |
| Referencia – Persistencia | — | 1.319 | 0.996 | 0.004 | -0.667 | 0.000 | -0.131 | [1.040, 1.619] | — |
| Referencia – Climatología | — | 1.166 | 0.899 | -0.562 | -0.303 | 0.116 | 0.000 | [0.986, 1.383] | — |

**Selección:** Máquina de vectores de soporte (RBF). 
Puntajes multicriterio (CV): Máquina de vectores de soporte (RBF) 0.861; Híbrido 2 – Votación ponderada por error inverso 0.612; Random Forest 0.401; XGBoost 0.219; Híbrido 1 – Stacking temporal (RF+XGB+SVM → metamodelo) 0.186.

**Friedman** (pliegues): χ² = 3.52, p = 0.4748.
**Diebold–Mariano (CV, Holm):** 0 de 15 pares significativos: ninguno.
Ganador vs. persistencia (CV): DM = -2.78, p Holm = 0.0876.
Ganador vs. persistencia (prueba): DM = -2.38, p Holm = 0.2826.

**Sobreajuste (Máquina de vectores de soporte (RBF)):** entrenamiento 0.887, CV 0.915, prueba 1.041.
**Robustez (rmse del ganador):** ruido_5pct_sd: 1.041; ruido_10pct_sd: 1.042; ruido_20pct_sd: 1.040; sin_oni_imputado: 1.046; base_sin_perturbar: 1.041.

**Explicabilidad (SHAP PermutationExplainer (independiente del modelo)):** variables principales: SPI-12 actual (0.110), SPI-6 actual (0.076), Anomalía de temperatura (°C) (0.056), SPI-1 actual (0.055), Tendencia ONI 3 meses (°C) (0.053). Estabilidad: τ Kendall = 0.94, Jaccard top-10 = 0.97; Jaccard LIME top-5 entre semillas = 0.67.
**Incertidumbre:** intervalo 80 % = ±1.13, 95 % = ±1.87 (SPI); cobertura en prueba 76.3% y 92.9%.
**Transferencia LOSO (rmse):** ASC 1.178; BOL 0.645; CAS 0.993; CHE 1.115; HUA 1.052; TAY 0.991; TRU 1.035; VIR 1.255.
**Desempeño por estación (prueba, rmse):** ASC 1.156; BOL 0.627; CAS 0.987; CHE 1.125; HUA 1.048; TAY 0.982; TRU 1.035; VIR 1.253.

### Experimento 8 – NASA-clasificacion-h1-v3 (clasificacion, horizonte 1 mes(es); dataset versión 3)

Entrenamiento 1981-03-01–2014-11-01 (3240 filas); prueba 2015-01-01–2024-11-01 (952 filas); estaciones: ASC, BOL, CAS, CHE, HUA, TAY, TRU, VIR; prevalencia de sequía en prueba 4.8%; Optuna 15 ensayos; 5 pliegues; duración 7.3 min.

| Modelo | average_precision CV (media ± de) | average_precision prueba | auc_roc prueba | mcc prueba | f1 prueba | recall prueba | especificidad prueba | balanced_accuracy prueba | brier prueba | ece prueba | IC95 average_precision prueba | Entren. (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Random Forest | 0.561 ± 0.183 | 0.476 | 0.936 | 0.413 | 0.442 | 0.457 | 0.969 | 0.713 | 0.061 | 0.126 | [0.306, 0.597] | 1.4 |
| XGBoost | 0.530 ± 0.194 | 0.479 | 0.953 | 0.483 | 0.505 | 0.609 | 0.959 | 0.784 | 0.044 | 0.050 | [0.342, 0.589] | 0.3 |
| Máquina de vectores de soporte (RBF) **(ganador)** | 0.606 ± 0.216 | 0.563 | 0.957 | 0.536 | 0.556 | 0.652 | 0.965 | 0.808 | 0.029 | 0.018 | [0.404, 0.697] | 1.0 |
| Híbrido 1 – Stacking temporal (RF+XGB+SVM → metamodelo) | 0.565 ± 0.184 | 0.555 | 0.954 | 0.555 | 0.575 | 0.543 | 0.982 | 0.763 | 0.054 | 0.091 | [0.385, 0.664] | 11.8 |
| Híbrido 2 – Votación ponderada por error inverso | 0.583 ± 0.197 | 0.564 | 0.961 | 0.537 | 0.558 | 0.630 | 0.968 | 0.799 | 0.032 | 0.035 | [0.409, 0.669] | 10.6 |
| Referencia – Persistencia | — | 0.376 | 0.867 | 0.360 | 0.391 | 0.391 | 0.969 | 0.680 | 0.045 | 0.043 | [0.202, 0.499] | — |
| Referencia – Climatología | — | 0.060 | 0.575 | 0.000 | 0.000 | 0.000 | 1.000 | 0.500 | 0.055 | 0.089 | [0.027, 0.102] | — |

**Selección:** Máquina de vectores de soporte (RBF). 
Puntajes multicriterio (CV): Máquina de vectores de soporte (RBF) 0.729; Random Forest 0.535; Híbrido 2 – Votación ponderada por error inverso 0.508; Híbrido 1 – Stacking temporal (RF+XGB+SVM → metamodelo) 0.475; XGBoost 0.301.

**Friedman** (pliegues): χ² = 4.32, p = 0.3644.
**Diebold–Mariano (CV, Holm):** 10 de 15 pares significativos: random_forest vs xgboost, random_forest vs svm, random_forest vs stacking, random_forest vs voting, random_forest vs persistencia, xgboost vs stacking, xgboost vs voting, svm vs stacking, stacking vs voting, stacking vs persistencia.
Ganador vs. persistencia (CV): DM = -1.21, p Holm = 0.8581.
Ganador vs. persistencia (prueba): DM = -4.68, p Holm = 0.0001.
**McNemar (CV, Holm):** 1 de 10 pares con tasas de error distintas.

**Sobreajuste (Máquina de vectores de soporte (RBF)):** entrenamiento 0.785, CV 0.606, prueba 0.563.
**Robustez (average_precision del ganador):** ruido_5pct_sd: 0.560; ruido_10pct_sd: 0.559; ruido_20pct_sd: 0.545; sin_oni_imputado: 0.580; base_sin_perturbar: 0.563.

**Explicabilidad (SHAP PermutationExplainer (independiente del modelo)):** variables principales: Precipitación t−1 (log1p mm) (0.101), SPI-1 actual (0.074), Precipitación acumulada 3 meses (log1p mm) (0.043), SPI-3 actual (0.035), Precipitación del mes (log1p mm) (0.033). Estabilidad: τ Kendall = 0.94, Jaccard top-10 = 0.86; Jaccard LIME top-5 entre semillas = 0.43.
**Transferencia LOSO (average_precision):** ASC 0.450; BOL 0.663; CAS 0.558; CHE 0.600; HUA 0.125; TAY 0.669; TRU 0.725; VIR 0.360.
**Desempeño por estación (prueba, exactitud):** ASC 0.983; BOL 0.933; CAS 0.958; CHE 0.966; HUA 0.983; TAY 0.891; TRU 0.966; VIR 0.916.
