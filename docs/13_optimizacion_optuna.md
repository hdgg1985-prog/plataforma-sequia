# 13. Interfaz de optimización con Optuna (Fase 7)

Menú **Entrenamiento anidado 5 × 3 → «⚙️ Configurar y ejecutar» → «Optimización de hiperparámetros (Optuna)»**. Se amplía el módulo de la Fase 2 (no es un módulo paralelo): mismo motor `ml/nested/engine.py`, misma CLI `ml.nested.cli`, misma cola de ejecuciones.

## 13.1 Diseño de validación (bloqueado)

- 5 pliegues externos × 3 internos, cronológicos y con purga por horizonte. La API rechaza otros valores (`nested_5x3 = false`, `--outer-splits ≠ 5`).
- Optuna sólo ve los **3 pliegues internos** de cada `outer_train`; cada pliegue externo tiene su propio estudio.
- `outer_val` se predice una vez con los parámetros ganadores reentrenados en `outer_train`. Sus métricas **no se muestran** mientras la ejecución está en cola o en curso.

## 13.2 Samplers, pruner y métricas

| Opción | Valores | Notas |
|---|---|---|
| Sampler | TPE (predeterminado), Random, Grid | Semilla del sampler = semilla + 1000·k. Grid sólo para espacios discretos, sin condiciones y con ≤ 200 combinaciones; si no aplica, la API responde 422 con el motivo. |
| Pruner | Sin poda, Mediana | `MedianPruner(n_startup_trials, n_warmup_steps)`. Se reporta la media acumulada tras cada pliegue interno (pasos 0–2). |
| Métrica primaria — clasificación | ROC-AUC, PR-AUC, exactitud balanceada | Se maximiza. La exactitud balanceada usa un umbral fijo y declarado: 0,5 para probabilidades y 0 para funciones de decisión. |
| Métrica primaria — regresión | RMSE, MAE | Se minimiza. |

**Estados de los trials:** COMPLETE, PRUNED y FAIL. Los fallos numéricos (`ValueError`, `ArithmeticError`, `LinAlgError`) se registran como FAIL con su mensaje y no detienen el estudio. El mejor trial es siempre un trial **completo**. Si un pliegue no tiene ningún trial completo, el modelo queda «no evaluable».

## 13.3 Espacios de búsqueda (`ml/nested/spaces.py`)

- Los espacios son declarativos: tipo, rango, escala logarítmica, paso, opciones y condición.
  - Ejemplo de condición: `gamma_mode` sólo se sugiere si `kernel = rbf`, y `gamma_valor` sólo si `gamma_mode = valor`.
- El usuario sólo puede **estrechar** los rangos aprobados. Ampliar un rango, usar una opción ajena o nombrar un parámetro inexistente produce un error 422.
- `space_version` es un SHA-256 (12 caracteres) del esquema y del espacio efectivo. Forma parte del nombre del estudio, así que un espacio distinto nunca se mezcla con otro.

## 13.4 Estudios persistentes y reanudación

- **Almacén:** SQLite local `artifacts/optuna/estudios.db`, separado de PostgreSQL. No contiene credenciales.
- **Nombre reproducible:** `aq|<sha8 del dataset>|<tarea>|<objetivo>|h<h>|<modelo>|outer<k>|sp<versión>|<métrica>|seed<semilla>|inner3`. Al repetir deliberadamente se añade `|rep<id>`.
- La configuración completa se guarda en `user_attrs["config"]`: hash del dataset, fuente, tarea, objetivo, horizonte, espacio, sampler, pruner, métrica, dirección y semilla.
- **Reglas al iniciar una ejecución:**
  - Si el estudio existe y no se pidió «reanudar»: 409 en la API (o error en la CLI). No se sobrescribe.
  - Si se pidió «reanudar» y la configuración difiere: se rechaza e indica qué campos difieren.
  - Si se pidió «reanudar» y la configuración coincide: se completan los trials que falten hasta el número pedido. Puede ampliarse el presupuesto.

## 13.5 Eventos JSON Lines

Se conservan los eventos de la Fase 2 (`tipo`) y se añade la clave `event`:

| `event` | Contenido |
|---|---|
| `trial_started` | modelo, pliegue externo, trial |
| `inner_fold_finished` | trial, pliegue interno (1–3), valor interno |
| `trial_finished` | estado, valor interno (sólo si COMPLETE), duración |
| `outer_fold_evaluated` | **sólo estado**, parámetros ganadores y conteo de estados (sin métricas externas) |
| `run_finished` | estado final de la ejecución |

`services/nested.progress(active=True)` elimina cualquier campo `metricas` y cuenta los trials por estado. Mientras la ejecución está activa, `GET /nested/runs/{id}` no devuelve el resumen ni los resultados.

## 13.6 Interfaz

**Configuración:**
- sampler y pruner (trials mínimos y calentamiento);
- acotación de rangos por modelo, con la versión del espacio y la compatibilidad con Grid;
- guardar y reanudar estudios;
- costo `modelos × 5 × trials × 3`;
- rótulo **SMOKE TEST** con menos de 5 trials.

**Monitoreo:**
- estado, pliegue externo e interno, y trial actual;
- contadores de trials completos, podados, fallidos y en curso;
- pliegues externos evaluados, sólo con su estado.

**Resultados:** por modelo y pliegue externo, cuatro pestañas.
- **Configuración:** sampler, semilla, pruner, estudio, versión y espacio efectivo.
- **Trials:** tabla y figuras.
  - Figuras: historial con el mejor acumulado, duración y estado, valores intermedios, slice, coordenadas paralelas, contorno e importancia fANOVA.
  - Cada figura devuelve un motivo en lugar de un gráfico engañoso cuando no hay trials, hay uno solo, todos fallaron o no hay variación.
- **Mejor configuración:** parámetros ganadores por pliegue externo.
- **Resultados anidados:** métricas de `outer_val`, sólo al terminar.

**Leyendas de las figuras** (`ml/viz/optuna_figures.caption`):
- qué presenta, rotulado como valores INTERNOS;
- modelo, tarea, objetivo y horizonte;
- número de trials, métrica y dirección;
- interpretación permitida y limitación;
- rótulo de datos sintéticos cuando corresponde.

**Exportación:** las figuras se exportan en PNG a 600 ppp y en SVG mediante `ui.figura`.

## 13.7 Permisos

| Acción | Permiso |
|---|---|
| Ver opciones y resultados | `anidado:ver` |
| Iniciar o cancelar | `anidado:ejecutar`, y no ser el invitado |
| Exportar | `anidado:exportar` |

El auditor y el rol de consulta no pueden iniciar ejecuciones (403).

## 13.8 CLI

```bash
python -m ml.nested.cli train-nested --source caudal --dataset-id 1 --task regresion --target caudal_m3s --horizon 1 --model ridge --trials 20 --sampler tpe --pruner median --pruner-min-trials 5 --persist-studies --space-overrides "{\"alpha\":{\"low\":0.01,\"high\":100}}"
```

## 13.9 Verificación

`tests/test_optuna_phase7.py` cubre:
- espacios: validez, condiciones, acotación sin ampliación y compatibilidad con Grid;
- almacén SQLite y nombres reproducibles sin secretos;
- reanudación válida, rechazo por configuración distinta y por estudio existente;
- estados de los trials y presencia de COMPLETE;
- eventos `trial_started`, `inner_fold_finished`, `trial_finished`, `outer_fold_evaluated` y `run_finished`;
- ausencia de métricas externas en los eventos;
- trials fallidos que nunca son el mejor;
- figuras con estudios vacíos, de un trial o con todos los trials fallidos, y sus leyendas;
- ocultamiento de métricas externas en la API;
- opciones bloqueadas en 5 × 3 y RBAC.

Las pruebas de estructura 5 × 3, purga, transformadores ajustados sólo en el entrenamiento, cinco resultados externos y datos insuficientes se reutilizan de `tests/test_nested.py` y `tests/test_nested_api.py`.
