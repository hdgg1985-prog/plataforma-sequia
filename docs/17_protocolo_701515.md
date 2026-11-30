# Módulo «Protocolo 70/15/15»

Integra en la plataforma el protocolo de entrenamiento, optimización, validación y evaluación descrito en el documento
*Protocolo de entrenamiento de modelos de IA para la predicción de sequías en La Libertad*. Usa los mismos datos
versionados, usuarios, roles, bitácora y catálogo de modelos que el resto de la plataforma.

## Qué hace

1. **Datos.** Construye la tabla del sistema D desde dos versiones de la base de datos: entrada (CHIRPS + NASA POWER,
   versión 6) y objetivo (PISCOp, versión 7). Usa los 33 predictores de `ml.preprocessing.features`, con el ONI de la
   estación que termina en t (`FeatureBuilderSinFuga`). El SPI y las climatologías se ajustan solo con el entrenamiento
   (dos pasadas).
2. **Partición 70/15/15** por fecha de emisión, anclada (prueba 2015–2024) o proporcional, con una brecha de h + embargo
   meses en cada corte.
3. **Validación cruzada** de ventana expansiva en el entrenamiento (5 pliegues por defecto).
4. **Búsqueda** TPE de Optuna para RF, XGBoost y SVR-RBF; cuadrícula para el apilamiento y la votación.
5. **Selección** en la validación (parsimonia con Diebold-Mariano), calibración (σ y cuantiles conformales) y **una sola
   evaluación** de la prueba, con bootstrap por bloques, Diebold-Mariano con Newey-West, Holm, SHAP, deriva y sensibilidad.
6. **Registro opcional** del modelo elegido como versión «candidato» del catálogo. Desde «Monitoreo y MLOps» se puede
   promover a producción, y entonces «Predicción» y la deriva lo usan como cualquier otro modelo.

## Componentes

| Capa | Archivo |
|---|---|
| Cálculo | `ml/protocolo/` (`particion`, `validacion`, `espacios`, `modelos`, `optimizacion`, `metricas`, `estadistica`, `explicabilidad`, `registro`, `flujo`, `sistema`, `cli`) |
| Proceso aparte | `python -m ml.protocolo.cli ejecutar --run-id <id> --dir artifacts/protocolo/<id>` |
| Base de datos | tabla `protocol_runs` (migración `h8c9d0e1f2a3`) |
| Servicio | `backend/services/protocolo.py`: cola de una ejecución a la vez, cancelación, recuperación al iniciar, registro en el catálogo |
| API | `backend/api/protocolo.py` (`/api/v1/protocolo/...`) |
| Interfaz | `frontend/views/protocolo.py`, en *Inteligencia artificial → Protocolo 70/15/15* |
| Pruebas | `tests/test_protocolo_unit.py` (16) y `tests/test_protocolo_api.py` (3) |

## API

| Método y ruta | Permiso | Uso |
|---|---|---|
| `GET /protocolo/opciones` | `protocolo:ver` | versiones de datos, modelos, espacios de búsqueda y ensayos por defecto |
| `POST /protocolo/vista-previa` | `protocolo:ver` | arma la tabla y devuelve la partición, los pliegues y la prevalencia de sequía |
| `POST /protocolo/ejecuciones` | `protocolo:ejecutar` | valida y encola; rechaza (409) una configuración idéntica ya completada salvo `repetir` |
| `GET /protocolo/ejecuciones[/{id}]` | `protocolo:ver` | estado y avance; las métricas solo aparecen al completarse |
| `POST /protocolo/ejecuciones/{id}/cancelar` | `protocolo:ejecutar` | cancela entre ensayos |
| `GET /protocolo/ejecuciones/{id}/archivo/{nombre}` | `protocolo:ver` | CSV o JSON de resultados (lista cerrada de nombres) |
| `GET /protocolo/ejecuciones/{id}/zip` | `protocolo:exportar` | exporta los CSV y JSON |
| `POST /protocolo/ejecuciones/{id}/registrar` | `protocolo:ejecutar` + `modelos:ver` | registra un modelo como versión «candidato» |

## Roles

`superadmin` y `administrador`: todos los permisos. `cientifico_datos`: ver, ejecutar y exportar. `analista`: ver y
exportar. `auditor`: ver. `operador` y `consulta`: sin acceso. El invitado nunca puede ejecutar, cancelar ni registrar.
Los permisos de un módulo nuevo se cargan con `python scripts/init_db.py` (no modifica los roles personalizados).

## Reglas que hace cumplir

- Ningún objetivo de un subconjunto alcanza el periodo del siguiente (`verificar_sin_fuga`).
- La búsqueda usa solo el entrenamiento y la prueba se evalúa una vez. Repetirla exige marcar «repetir» y queda en la
  bitácora.
- Se marca como **humo** la ejecución con menos de 10 ensayos por modelo o menos de 500 réplicas bootstrap. Sus métricas
  no tienen valor experimental y el aviso acompaña al modelo si se registra.
- Las versiones sintéticas se rechazan salvo `ALLOW_SYNTHETIC=1` (pruebas).
- El modelo registrado nunca se despliega solo: entra como «candidato».

## Diferencias con el entrenamiento existente

El módulo no modifica «Entrenamiento» ni «Entrenamiento anidado 5×3», ni sus resultados. Comparte con la plataforma la
winsorización (`ml.preprocessing.pipeline.Winsorizer`), Diebold-Mariano y Holm (`ml.evaluation.stats_tests`) y la
ingeniería de los 33 predictores. La aplicación independiente `app_protocolo_ia/` importa este mismo paquete.

## Sistemas y juez independiente (ampliación del 28/11/2026)

Una ejecución se define por tres versiones de datos: **entrada** (predictores), **objetivo** (el SPI-3 que el modelo
aprende; si se omite, la misma lluvia de la entrada) y **juez** (la lluvia con que se califica la habilidad real).
La página ofrece los tres sistemas del manuscrito como atajo:

| Sistema | Entrada | Objetivo | Juez | Pares de prueba con juez (h = 1 / 3) |
|---|---|---|---|---|
| D | #6 CHIRPS + NASA POWER | #7 PISCOp | #7 PISCOp | 922 / 906 |
| B | #6 CHIRPS + NASA POWER | la misma (#6) | #7 PISCOp | 913 / 879 (igual que la Tabla 1 del manuscrito) |
| NASA | #3 NASA POWER | la misma (#3) | #7 PISCOp | 952 / 936 |

Cada sistema se entrena, se elige y se calibra con su propio objetivo, como operaría. La prueba se califica dos veces:
contra el propio objetivo (habilidad **aparente**, `metricas_prueba.csv`) y contra el juez (habilidad **real**,
`metricas_prueba_juez.csv` y `diebold_mariano_juez.csv`, con IC95 por bootstrap y Holm). Con juez, la regla de adopción
usa la habilidad real (`adopcion_base = "juez"`). El SPI-3 del juez también se ajusta solo con el entrenamiento.
Referencias de la tabla: `persistencia_operativa` (entrada en t), `persistencia_objetivo` (objetivo en t) y
`persistencia_juez` (juez en t, no operativa).
