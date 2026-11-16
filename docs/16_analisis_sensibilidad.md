# 16. Análisis de sensibilidad a la fuente de datos

**Pregunta:** ¿cambian los resultados y las conclusiones de los modelos según la fuente de lluvia y clima usada para entrenarlos?

**Respuesta corta:**
- **Sí cambian.**
- **Frente a la lluvia observada de ANA:**
  - En el **pronóstico del valor del SPI-3**, NASA POWER (B) y ERA5 (C) cometen menos error que CHIRPS + ERA5 (A). La diferencia es estadísticamente significativa en 4 de 5 modelos (A frente a C) y en 5 de 5 (A frente a B).
  - En la **probabilidad de sequía**, casi no hay diferencias significativas.
  - CHIRPS + ERA5 **detecta más meses de sequía**, a costa de más falsas alarmas.
- **El ranking de algoritmos tampoco se mantiene:** el modelo «ganador» cambia según la fuente.

Script: `python scripts/sensibilidad.py todo --ensayos 10`. Funciones: `ml/evaluation/sensitivity.py`. Pruebas: `tests/test_sensitivity.py`. Salidas: `artifacts/sensibilidad/`. El análisis **no modifica** la base de datos, el dataset activo ni los releases.

## 16.1 Diseño (los 5 pasos)

1. **Mismos puntos y mismo periodo:**
   - Los 3 escenarios usan las 8 estaciones comunes: ASC, BOL, CAS, CHE, HUA, TAY, TRU y VIR. OTU y SCH quedan fuera porque no están en el dataset NASA v2.
   - El periodo de validación externa es 2003-01 a 2024-11, en 5 bloques temporales.

   | Escenario | Dataset | Lluvia | Resto del clima | ENSO |
   |---|---|---|---|---|
   | A | CHIRPS + ERA5 + ONI v1 (id 4) | CHIRPS 0,05° | ERA5 | ONI |
   | B | NASA POWER + ONI v2 (id 3, activo) | NASA POWER | NASA POWER | ONI |
   | C | ERA5 + ONI v1 (id 5) | ERA5 | ERA5 | ONI |

2. **Mismo procedimiento:**
   - Configuración común a todos los escenarios:
     - validación cruzada anidada temporal 5 × 3;
     - Optuna TPE con 10 ensayos por modelo y pliegue;
     - semilla 42;
     - horizonte de 1 mes;
     - umbral de sequía SPI-3 ≤ −1.
   - Se entrenan los mismos 5 algoritmos por tarea:
     - **Regresión del SPI-3:** Ridge, Random Forest, SVR, XGBoost e híbrido persistencia + LightGBM.
     - **Clasificación de sequía:** regresión logística, Random Forest, SVC, XGBoost y stacking RF + LightGBM.
   - En total son 6 entrenamientos (3 escenarios × 2 tareas).

3. **Referencia común: la lluvia observada de ANA.**
   - Cada escenario mide su error frente a su propio SPI-3, y ese SPI-3 es distinto en cada fuente. Por eso las métricas de validación cruzada **no son comparables** entre escenarios.
   - Para compararlos, todas las predicciones se califican contra el SPI-3 calculado con los pluviómetros de ANA. Se usa un ajuste gamma propio para cada pluviómetro y sólo se aceptan pluviómetros con al menos 120 meses válidos.
   - Pareo de puntos y pluviómetros:
     - distancia máxima de 50 km;
     - control estricto a 25 km.

4. **Pruebas estadísticas sobre las mismas filas** (fecha y estación comunes, 182 fechas):
   - Diebold–Mariano con HAC y corrección de Harvey–Leybourne–Newbold;
   - intervalo de confianza del 95 % por bootstrap por bloques;
   - ajuste de Holm por comparaciones múltiples;
   - pérdida: error cuadrático en regresión y Brier en clasificación.

5. **Estabilidad de las conclusiones:**
   - τ de Kendall entre los rankings de modelos;
   - coincidencia de las 5 variables más importantes (índice de Jaccard);
   - detección de los meses de sequía observados por ANA, definidos como los meses en que al menos el 50 % de los puntos con referencia tienen SPI ≤ −1.

## 16.2 Pareo con pluviómetros de ANA

| Punto | Pluviómetro | Distancia | ¿Aceptado (≤ 50 km)? | ¿Pasa el control de 25 km? |
|---|---|---|---|---|
| TRU (costa) | Laredo | 20,0 km | Sí | Sí |
| VIR (costa) | Laredo | 38,0 km | Sí | No |
| ASC (costa) | San Benito | 41,8 km | Sí | No |
| CAS (sierra) | San Benito | 13,5 km | Sí | Sí |
| HUA (sierra) | Callancas | 47,3 km | Sí | No |
| CHE, BOL, TAY | – | 60 a 140 km | No | – |

- **Puntos con referencia:** 5 de 8.
- **Periodo con referencia:** 2003-02 a 2018-03, porque la mayoría de los registros de ANA termina antes de 2018.
- **TRU y VIR** sólo aportan 7 meses cada uno.

## 16.3 Resultados — regresión del SPI-3 (frente a ANA, ≤ 50 km)

| Modelo | RMSE A | RMSE B | RMSE C | r A | r B | r C |
|---|---|---|---|---|---|---|
| Ridge | 1,231 | 0,965 | 1,047 | 0,19 | 0,29 | 0,30 |
| Random Forest | 1,187 | 0,953 | **0,971** | 0,20 | 0,26 | 0,29 |
| SVR | 1,277 | 0,975 | 1,055 | 0,18 | 0,30 | 0,30 |
| XGBoost | 1,224 | **0,928** | 1,002 | 0,20 | 0,30 | 0,31 |
| Híbrido persistencia + LGBM | 1,274 | 0,947 | 0,994 | 0,20 | 0,31 | **0,33** |

En los 15 modelos, las correlaciones con ANA son bajas, entre 0,18 y 0,33.

**Pruebas de Diebold–Mariano, con p ajustado por Holm:**
- **B frente a A:** B pronostica mejor en los 5 modelos (p entre 0,002 y 0,028).
- **C frente a A:** C pronostica mejor en 4 de 5 modelos (p entre 0,007 y 0,032). En Ridge la diferencia no es significativa (p = 0,075).
- **B frente a C:** no hay diferencia significativa en ningún modelo (p = 1,0).

**Control a 25 km** (CAS y TRU, 182 filas):
- Las diferencias se reducen. El RMSE es de 0,97 a 1,10 en A, de 0,91 a 0,95 en B y de 0,89 a 0,98 en C.
- A sigue siendo el peor, pero por menos margen.

**Detección de los meses de sequía de ANA** (fracción media de puntos en los que el modelo también pronostica SPI ≤ −1):
- **A:** de 0,38 a 0,45;
- **B:** de 0,21 a 0,34;
- **C:** de 0,18 a 0,27.

CHIRPS + ERA5 anticipa **más sequías reales**, aunque su error promedio es mayor.

## 16.4 Resultados — clasificación del riesgo de sequía (frente a ANA, ≤ 50 km)

| Modelo | ROC-AUC A | ROC-AUC B | ROC-AUC C |
|---|---|---|---|
| Regresión logística | 0,674 | 0,691 | 0,609 |
| Random Forest | **0,742** | 0,695 | 0,608 |
| SVC | 0,626 | 0,681 | 0,574 |
| XGBoost | 0,675 | 0,672 | 0,613 |
| Stacking RF + LGBM | 0,670 | **0,697** | 0,545 |

- **Diferencias significativas** (pérdida de Brier, Holm):
  - B mejor que C en regresión logística (p < 0,001) y en SVC (p = 0,008);
  - B mejor que A en regresión logística (p = 0,013).
  - Las otras 12 comparaciones no son significativas.
- **Control a 25 km:** Random Forest con A obtiene la ROC-AUC más alta (0,78). C sigue siendo el más bajo.
- **Falsas alarmas frente a ANA:** son altas en los 3 escenarios, con FAR entre 0,67 y 0,89. Ninguna fuente produce alertas fiables por sí sola.

## 16.5 Estabilidad de las conclusiones

**Ranking de modelos en la validación cruzada propia:**

| Tarea | Escenario | Orden |
|---|---|---|
| Regresión | A | Híbrido > XGBoost > SVR > Random Forest > Ridge |
| Regresión | B | SVR > Híbrido > XGBoost > Ridge > Random Forest |
| Regresión | C | XGBoost > Híbrido > SVR > Ridge > Random Forest |
| Clasificación | A | XGBoost > stacking > regresión logística > SVC > Random Forest |
| Clasificación | B | XGBoost > regresión logística > stacking > SVC > Random Forest |
| Clasificación | C | regresión logística > XGBoost > SVC > stacking > Random Forest |

- **Regresión:** el ganador cambia en cada escenario. La concordancia de Kendall está entre 0,4 y 0,6 y no es significativa en ningún par.
- **Clasificación:** A y B coinciden en el ganador (XGBoost; τ = 0,8, p = 0,08). C da otro orden.
- **Variables más importantes** en el modelo ganador de regresión:
  - **B (NASA POWER):** el ONI y su variación a 3 meses están en el top 5.
  - **A y C:** dominan los rezagos de lluvia y del propio SPI, y el ONI no aparece.
  - La importancia atribuida al ENSO depende, por tanto, de la fuente de lluvia.

## 16.6 Interpretación

1. **La aparente contradicción con el capítulo 15 tiene explicación.** CHIRPS reprodujo mejor la lluvia **en las coordenadas exactas de cada pluviómetro**. Aquí, en cambio, los puntos de la plataforma están a 13–47 km del pluviómetro.
   - CHIRPS, con 0,05°, representa la lluvia muy local.
   - NASA POWER (0,5°) y ERA5 (0,25°) promedian áreas grandes y por eso conservan más correlación a distancia.
   - **La ventaja de CHIRPS no se traslada a los puntos actuales.**
2. **En la costa hiperárida, CHIRPS produce un SPI-3 inestable.**
   - En ASC faltan 87 meses en A, en su mayoría de enero a abril, porque el SPI queda indefinido con lluvias casi nulas.
   - Además, A registra 501 meses de sequía propios, frente a 285 en B.
   - Esto infla su error frente a ANA y sus detecciones de sequía.
3. **La elección del algoritmo es sensible a la fuente:** no conviene declarar un modelo «mejor» en general sin indicar con qué datos se entrenó.
4. **Ninguna fuente pronostica bien el SPI observado** (r ≤ 0,33). El techo de calidad lo pone la representatividad de los datos en grilla, no el algoritmo.

## 16.7 Implicaciones para el dataset activo (ver también 16.8)

El capítulo 15 recomendaba cambiar a CHIRPS + ERA5 (id 4). **Este análisis no respalda ese cambio para el pronóstico en los puntos actuales.** NASA POWER (el dataset activo) es igual o mejor que las alternativas frente a ANA.

La comparación en los mismos puntos ya se hizo (16.8): ninguna fuente es significativamente mejor allí. Queda por evaluar si conviene excluir los puntos costeros.

**No se ha cambiado el dataset activo ni los releases:** es una decisión pendiente del usuario.

## 16.8 Comparación en los mismos puntos (versión corta)

En las secciones anteriores, el pluviómetro de referencia estaba a 13–47 km del punto de pronóstico. Para quitar ese efecto se repitió el análisis con cada fuente extraída en las **coordenadas exactas** de cada pluviómetro de ANA. Así, fuente y referencia coinciden en el mismo punto.

- **Script:** `python scripts/sensibilidad_pluviometros.py`. Tarda unos 1,5 minutos.
- **Salidas:** `artifacts/sensibilidad_pluviometros/`.
- **Funciones:** `gauge_features`, `gauge_models`, `gauge_blocks` y `run_gauge_scenario`, en `ml/evaluation/sensitivity.py`.

### Diseño (recortes respecto de 16.1)

| Aspecto | Versión completa (16.1) | Versión corta en los mismos puntos |
|---|---|---|
| Puntos | 8 puntos de la plataforma | 10 pluviómetros de ANA (≥ 120 meses y las tres fuentes disponibles) |
| Fuentes | A CHIRPS + ERA5 + ONI · B NASA POWER + ONI · C ERA5 + ONI | A CHIRPS · B NASA POWER · C ERA5; **sólo lluvia + ONI**, mismas variables para las tres |
| Variables | todas las de cada dataset | SPI-3 y sus 2 rezagos, SPI-1, log de la lluvia y sus 2 rezagos, ONI, cambio del ONI a 3 meses y mes (seno/coseno) |
| Modelos | 5 por tarea, con Optuna (10 ensayos) | Ridge y XGBoost (regresión); regresión logística y XGBoost (clasificación); **hiperparámetros fijos** |
| Validación | anidada 5 × 3 | 5 bloques externos 2003–2024 con ventana creciente |
| Referencia | pluviómetro a ≤ 50 km | SPI-3 de ANA **en el mismo punto** |

- **Pluviómetros usados:** Callancas, Cospán, San Benito, Sayapullo, Laredo, Salpo, Chilete, Hacienda Llagaden, Quebrada Honda y San Juan.
- **Pluviómetros con peso real en la comparación:** sólo 6.
  - Hacienda Llagaden y Quebrada Honda no tienen datos de ANA a partir de 2003.
  - Laredo y Salpo aportan muy pocos meses.
- **Muestra:** 789 pares pluviómetro-mes con referencia y 13 meses de sequía regional observada.

### Resultados

| Modelo | RMSE A (CHIRPS) | RMSE B (NASA) | RMSE C (ERA5) | r A | r B | r C | POD sequía A | POD B | POD C |
|---|---|---|---|---|---|---|---|---|---|
| Ridge | 0,883 | 0,913 | 0,913 | 0,26 | 0,35 | 0,33 | 0,05 | 0,22 | 0,26 |
| XGBoost | **0,837** | 0,941 | 0,864 | 0,33 | 0,35 | 0,36 | 0,07 | 0,31 | 0,14 |

| Modelo (clasificación) | ROC-AUC A | ROC-AUC B | ROC-AUC C |
|---|---|---|---|
| Regresión logística | 0,632 | **0,683** | 0,648 |
| XGBoost | **0,687** | 0,667 | 0,655 |

- **Pruebas de Diebold–Mariano con Holm:** **ninguna de las 12 comparaciones es significativa**, ni en regresión ni en clasificación. El p ajustado mínimo es 0,28.
- **RMSE por pluviómetro con XGBoost:** CHIRPS tiene el menor error en 4 de 6 pluviómetros. Su ventaja es grande en Sayapullo (0,46 frente a 0,85 y 0,80) y pequeña en el resto.
- **Detección de los meses de sequía de ANA en regresión:**
  - CHIRPS: entre 0 y 0,06;
  - NASA POWER: entre 0,27 y 0,35;
  - ERA5: entre 0,19 y 0,28.

  Los pronósticos con CHIRPS son más «planos» y casi nunca bajan de −1. En clasificación la detección es parecida en las tres fuentes: entre 0,33 y 0,62.

### Interpretación

1. **Al quitar la distancia, la desventaja de CHIRPS de la sección 16.3 desaparece.**
   - CHIRPS logra el menor RMSE con XGBoost, pero la diferencia no es significativa.
   - Esto confirma que el resultado de 16.3 se debía en buena parte a la distancia entre el punto y el pluviómetro.
2. **Ninguna fuente es estadísticamente mejor para pronosticar el SPI-3 observado.** Con 6 pluviómetros útiles y 13 meses de sequía regional, la potencia de las pruebas es baja.
3. **Hay un compromiso entre error medio y detección de sequías.**
   - CHIRPS tiene el error medio más bajo, pero casi no anticipa sequías en regresión.
   - NASA POWER y ERA5 anticipan más sequías, con más error medio.
   - En clasificación, donde se pronostica directamente la sequía, las tres fuentes rinden parecido.
4. **Para el dataset activo:** el cambio a CHIRPS sigue sin respaldo estadístico, y NASA POWER tampoco resulta peor. La elección puede basarse en criterios prácticos:
   - cobertura: CHIRPS sólo cubre la ventana descargada;
   - actualización;
   - variables disponibles: NASA POWER incluye temperatura, radiación y evapotranspiración.

### Limitaciones propias de esta versión

- **Hiperparámetros fijos:** los errores absolutos no son los de la plataforma; la comparación entre fuentes sí es justa.
- **Sólo lluvia + ONI:** no se usan la temperatura ni las demás variables de cada dataset.
- **SPI ajustado sobre todo el registro:** el SPI de cada serie usa la distribución gamma de todo su registro, igual para las tres fuentes. Es una fuga leve de la distribución climatológica, no de los valores.
- **Referencia escasa:** la mayoría de los registros de ANA termina antes de 2018, y el análisis de 2003 a 2024 se califica sobre todo con datos de 2003 a 2018.

## 16.9 Limitaciones

- **10 ensayos de Optuna** por modelo y pliegue, iguales en todos los escenarios. Con 20 ensayos el cómputo habría tomado entre 4 y 8 horas.
- **Referencia escasa e indirecta:**
  - sólo 5 puntos, con pareo de hasta 50 km, y 2 puntos en el control de 25 km;
  - solapamiento con ANA de 2003 a 2018;
  - 59 meses de sequía observados.
- **Puntos costeros poco fiables:** TRU y VIR tienen sólo 7 meses con referencia, y ASC pierde la temporada de lluvias en A.
- **Validación no independiente:** CHIRPS incorpora pluviómetros, posiblemente algunos de los mismos usados como referencia.
- **Escenario faltante:** no se evaluó un escenario sin ONI, ni uno que combine CHIRPS + NASA POWER. Ese escenario se descartó por decisión del usuario.
- **Interrupción del cómputo:** los entrenamientos de regresión se interrumpieron una vez al 53 % y se repitieron completos. Las carpetas del intento interrumpido se conservan como `*_regresion_interrumpido_20261113_1248` y no se usan.
