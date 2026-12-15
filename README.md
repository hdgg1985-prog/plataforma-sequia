# Plataforma IA – Pronóstico de SPI-3 y riesgo de sequía en cuencas de La Libertad

Aplicación de inteligencia artificial desarrollada con CRISP-DM a partir de `proyecto.docx`
(*Predicción de disponibilidad hídrica y riesgo de sequía en cuencas de La Libertad*) y del
*PROMPT MAESTRO*. Pronostica el Índice de Precipitación Estandarizado a 3 meses (SPI-3) y la
probabilidad de sequía con 3 algoritmos individuales (Random Forest, XGBoost, SVM) y 2 híbridos
(stacking temporal y votación ponderada por error inverso), con validación estadística, explicabilidad,
auditoría, RBAC, dashboard y reportes PDF/Word/Excel.

## Inicio rápido (Windows, sin Docker)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts\setup_env.py
.\.venv\Scripts\python.exe scripts\pg_local.py init
.\.venv\Scripts\python.exe scripts\pg_local.py start
.\.venv\Scripts\python.exe scripts\pg_local.py createdb
.\.venv\Scripts\python.exe scripts\init_db.py --semilla --demo-usuarios
.\.venv\Scripts\python.exe scripts\cli.py importar-publico
powershell -ExecutionPolicy Bypass -File scripts\iniciar.ps1
```

Abrir http://localhost:8502 (frontend) y http://127.0.0.1:8010/docs (API) si se inició con `scripts\iniciar.ps1` (en Docker: 8501 y 8000). Para compartir por internet con acceso directo de invitado: `scripts\compartir.ps1` (ver `docs/04_manuales.md`). Usuario `superadmin`;
contraseña en `.env` (`INITIAL_ADMIN_PASSWORD`). Detener: `scripts\detener.ps1`.
La aplicación opera **sólo con datos reales**: la semilla sintética (`--semilla`) queda oculta y bloqueada salvo `ALLOW_SYNTHETIC=1` (pruebas).
Docker: `docker compose --env-file .env up -d --build`.

## Estructura

```
plataforma_hidrica/
├── backend/        api/ (routers REST) · core/ (configuración, BD) · models/ (ORM) · schemas/ (Pydantic)
│                   services/ (datos, MLOps) · security/ (Argon2id, sesiones, RBAC) · audit/ (bitácora encadenada)
├── frontend/       app.py · views/ (12 páginas) · components/ (cliente API, figuras y tablas)
├── ml/             data/ · preprocessing/ (SPI, características) · eda/ · algorithms/ · hybrid_models/
│                   evaluation/ (splits, métricas, pruebas) · explainability/ · inference/ · monitoring/ · training/ · viz/
├── reporting/      builder.py (PDF/DOCX/XLSX) · content.py (4 tipos de reporte)
├── database/       migrations/ (Alembic) · docker-init.sh · pgdata/ (local, ignorado)
├── datasets/       raw/ · processed/ · synthetic/
├── artifacts/      experimentos/ (modelos .joblib, resultados.json, Optuna) · mlflow.db
├── tests/          unitarias · modelos · reportes · API · extremo a extremo
├── docs/           01 requerimientos · 02 arquitectura y BD · 03 CRISP-DM · 04 manuales · 05 resultados · 06 limitaciones · openapi.json
├── scripts/        setup_env · pg_local · init_db · cli · iniciar.ps1 · detener.ps1
├── docker/Dockerfile · docker-compose.yml · requirements.txt · pyproject.toml · .env.example
```

## Documentación

| Documento | Contenido |
|---|---|
| [docs/01_analisis_y_requerimientos.md](docs/01_analisis_y_requerimientos.md) | Diagnóstico, supuestos, matriz de requerimientos y trazabilidad, KPI, ODS, casos de uso, riesgos, criterios de aceptación |
| [docs/02_arquitectura_y_modelo_de_datos.md](docs/02_arquitectura_y_modelo_de_datos.md) | Componentes, flujos, diagrama ER, tablas, índices, consultas, respaldo, seguridad |
| [docs/03_metodologia_crisp_dm.md](docs/03_metodologia_crisp_dm.md) | Datasets, EDA, preparación, algoritmos, validación estadística, selección, explicabilidad |
| [docs/04_manuales.md](docs/04_manuales.md) | Instalación, operación, usuario, administrador, API, despliegue |
| [docs/05_resultados.md](docs/05_resultados.md) | Resultados reales de los experimentos y de las pruebas automatizadas |
| [docs/06_limitaciones.md](docs/06_limitaciones.md) | Limitaciones, funciones no verificadas y recomendaciones |
| [docs/07_modulo_imagenes.md](docs/07_modulo_imagenes.md) | Módulo «Datos e imágenes»: carga segura, metadatos, grupos sin fuga, estadística descriptiva |
| [docs/08_entrenamiento_anidado.md](docs/08_entrenamiento_anidado.md) | Entrenamiento con validación cruzada anidada temporal 5 × 3, CLI `ml.nested.cli`, monitoreo y reportes |
| [docs/16_analisis_sensibilidad.md](docs/16_analisis_sensibilidad.md) | Sensibilidad a la fuente de datos: CHIRPS + ERA5 vs NASA POWER vs ERA5 (todos con ONI), mismos 5 algoritmos, calificados contra ANA con Diebold–Mariano, bootstrap y Holm |
| [docs/17_protocolo_701515.md](docs/17_protocolo_701515.md) | Protocolo 70/15/15: partición cronológica con purga, CV expansiva, TPE, prueba única, registro del modelo en el catálogo |
| [docs/15_validacion_fuentes_ana.md](docs/15_validacion_fuentes_ana.md) | Datos de ANA (`importar-ana`), validación de NASA POWER / CHIRPS / ERA5 / GloFAS contra pluviómetros y caudales observados, y elección del dataset principal |
| [docs/14_datasets_publicos.md](docs/14_datasets_publicos.md) | Datasets públicos multifuente: CHIRPS v2.0, ERA5 (Open-Meteo), caudal GloFAS v4, Niño 1+2/SOI/PDO; comando `importar-multifuente` |
| [docs/13_optimizacion_optuna.md](docs/13_optimizacion_optuna.md) | Optimización con Optuna (Fase 7): TPE/Random/Grid, MedianPruner, espacios acotables versionados, estudios persistentes y reanudables, eventos y figuras internas |
| [docs/12_inferencia_individual.md](docs/12_inferencia_individual.md) | Inferencia individual (Fase 6): releases firmados, reglas de severidad versionadas, aplicabilidad, incertidumbre, SHAP local, ficha |
| [docs/11_reportes_v2.md](docs/11_reportes_v2.md) | Reportes v2 (Fase 5): operacional, gestión y técnico desde ejecuciones guardadas; PDF/DOCX/XLSX con figuras a 600 ppp efectivos |
| [docs/10_explicabilidad_imagenes.md](docs/10_explicabilidad_imagenes.md) | Explicabilidad de imágenes (Fase 4): puerta de compatibilidad, Grad-CAM++, atención real, máscaras; rama opcional `requirements-vision.txt` |
| [docs/09_evaluacion_anidada.md](docs/09_evaluacion_anidada.md) | Evaluación (Fase 3) desde predicciones guardadas: integridad, métricas, Friedman/Wilcoxon-Holm, Diebold–Mariano HAC, bootstrap por bloques |

> Las alertas de esta plataforma son de apoyo a la decisión y **no sustituyen** los avisos oficiales de SENAMHI, ANA o INDECI.

## Resultados del artículo

La carpeta [`resultados_articulo/`](resultados_articulo) guarda los resultados del Protocolo 70/15/15
a 1 mes que se reportan en el artículo, una subcarpeta por sistema de datos (`sistema_D_h1`,
`sistema_NASA_h1`, `sistema_B_h1`): configuración de la corrida (`config.json`), predicciones del
periodo de prueba, métricas contra la referencia común, pruebas de Diebold–Mariano y modelo seleccionado.

| Archivo | Contenido |
|---|---|
| `config.json` | Partición, semilla (42), espacios de búsqueda, número de ensayos y versiones de entrada, objetivo y juez |
| `predicciones_prueba.csv` | Predictores, objetivo, SPI-3 del juez (PISCOp) y predicciones de los cinco modelos y las referencias en 2015–2024 |
| `metricas_prueba_juez.csv` | Métricas contra el SPI-3 de PISCOp, con IC95 por remuestreo de bloques de 12 meses |
| `diebold_mariano_juez.csv` | Diebold–Mariano (Harvey et al., Newey–West, L = 4) contra la climatología y las persistencias, con p de Holm |
| `diebold_mariano.csv` | Las mismas pruebas contra el objetivo propio de cada sistema (habilidad aparente) |
| `seleccion.csv` | Error de validación cruzada y de validación de cada modelo, y p de Diebold–Mariano frente al mejor |
| `seleccion_e_hibridos.json` | Modelo elegido y motivo (regla de parsimonia), pesos del apilamiento y de la votación, hiperparámetros óptimos, versiones de las librerías y huellas SHA-256 |

### Regenerar las tablas del artículo

```bash
python scripts/articulo/regenerar_tablas.py
```

El script lee solo `resultados_articulo/` (no reentrena ni necesita datos de la ANA) y escribe en
`resultados_articulo/tablas/` el bloque a 1 mes de la Tabla 1, la Tabla I.7 (métricas del sistema D),
la Tabla I.9 (configuración de los sistemas y pesos de los híbridos) y una verificación de que los
sistemas B y D usan exactamente los mismos 33 predictores y solo difieren en el objetivo.
Requiere `pandas` y `numpy`. Entorno de las corridas: Python 3.11.9, scikit-learn 1.9.1, XGBoost 3.2.0,
Optuna 5.0.0, SHAP 0.51.0 (Windows 11, AMD Ryzen 5 3450U, 16 GB de RAM).

### Línea base de regresión lineal

```bash
python scripts/articulo/linea_base_regresion.py <carpeta_salida>
```

Ajusta una regresión lineal por mínimos cuadrados con los mismos 33 predictores, la misma partición,
los mismos cinco pliegues y el mismo preprocesamiento (winsorización, imputación por la mediana y
escalado) que los cinco modelos, en los sistemas NASA, B y D a 1 y 3 meses, y la califica igual que
ellos contra el SPI-3 de PISCOp (habilidad con IC95 y Diebold–Mariano con Holm frente a la
climatología, la persistencia operativa y los cinco modelos). Lee solo
[`resultados_articulo/linea_base/`](resultados_articulo/linea_base), con una subcarpeta por sistema y
horizonte: tabla de modelado (`tabla_modelado.csv`), configuración (`corrida.json`), predicciones de
validación y de prueba de los cinco modelos y error por pliegue (`cv_rmse_pliegues.csv`). Antes de
calificar comprueba que la partición reproduce exactamente las filas de validación y de prueba de
cada corrida. Tarda menos de un minuto.

## Datos no incluidos

El repositorio no incluye los caudales y lluvias de la Autoridad Nacional del Agua (ANA), porque
sus condiciones de uso no permiten redistribuirlos, ni el archivo completo de PISCOp por su tamaño.
Ambos se obtienen de sus fuentes oficiales y se cargan con los comandos descritos en
[docs/15_validacion_fuentes_ana.md](docs/15_validacion_fuentes_ana.md) y
[docs/17_evaluacion_piscop_opcion_d.md](docs/17_evaluacion_piscop_opcion_d.md).
Tampoco se incluyen el archivo `.env` ni la carpeta `secrets/`: copie `.env.example` a `.env` y complete sus valores.

## Licencia

El código se publica con la licencia MIT (ver [LICENSE](LICENSE)). Los datos de terceros conservan
las licencias de sus proveedores (NASA POWER, NOAA, CHIRPS, PISCOp/SENAMHI, ANA).
