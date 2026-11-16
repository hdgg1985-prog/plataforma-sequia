# 18. Intento de mejora de los horizontes de 3 y 6 meses (pasos 1–3)

**Motivo:** en la evaluación de PISCOp (doc. 17), ningún modelo superó a la climatología a 3 y 6 meses.

**Script:** `scripts/mejora_h3h6/experimento_terciles.py` (sólo datos locales). Resultados en `artifacts/mejora_h3h6/`.

## Diseño

* **Paso 1 – El Niño costero:** Niño 1+2 de ERSST v5 (NOAA CPC): anomalía en t, media móvil t−2..t (tipo ICEN, sin
  datos futuros) y tendencia de 3 meses.
* **Paso 2 – más datos:** 532 celdas PISCOp de 0,1° con CHIRPS, frente a los 8 puntos de la plataforma.
* **Paso 3 – otro objetivo:** probabilidad de tercil (seco / normal / lluvioso) del SPI-3 de PISCOp en los meses objetivo
  enero–abril, emitida a 1, 3 y 6 meses.
* Entradas causales; el ONI se toma de la estación que termina en t. Entrenamiento con objetivos < 2015, selección del
  modelo (regresión logística o XGBoost) con 2009–2014, prueba con emisiones 2015–2024 (10 temporadas).
* Juez: RPSS frente a la climatología (1/3, 1/3, 1/3), AUC, Diebold–Mariano sobre el RPS medio por fecha + Holm.

## Resultado (evaluado en los 8 puntos)

| Configuración | RPSS h = 3 | RPSS h = 6 |
|---|---|---|
| C0 · 8 puntos · base | −0,017 | +0,025 |
| C1 · 8 puntos · + Niño 1+2 | +0,040 | −0,062 |
| C2 · 532 celdas · base | −0,078 | +0,002 |
| C3 · 532 celdas · + Niño 1+2 | −0,013 | −0,066 |

Ninguna configuración supera a la climatología con significancia (p de Holm = 1,0 en todas; todos los IC95 de RPSS
incluyen 0). Con las 532 celdas, C3 a 3 meses llega a RPSS +0,028 (AUC seco 0,67, lluvioso 0,64), sin significancia.

## Lectura

1. **Más celdas no ayudan:** todas comparten los mismos años; lo que limita es el número de temporadas (~34 de
   entrenamiento y 10 de prueba), no el de puntos.
2. **El Niño costero ayuda un poco a 1 y 3 meses, pero no a 6**, y en años con El Niño activo a 6 meses empeora
   (2015–16, 2017 y 2023 fueron eventos muy distintos entre sí).
3. **La fuga de 1 mes del ONI de la plataforma (estación centrada) apenas cambia el resultado** (C3* frente a C3).
4. Con sólo 10 temporadas de prueba la potencia es baja: una habilidad real pequeña (RPSS ≈ 0,05) no se detectaría.

**Conclusión:** con datos observados no hay habilidad demostrable a 3 y 6 meses; el rótulo «experimental» está justificado.
Siguientes opciones: evaluar con hindcasts de origen móvil sobre 1995–2024 (más temporadas, más potencia) y el paso 4
(pronósticos de modelos climáticos NMME como entrada).
