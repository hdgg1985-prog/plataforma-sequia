# 1. Diagnóstico, análisis del documento y requerimientos

## 1.1 Análisis del documento de referencia (`proyecto.docx`)

| Elemento | Contenido identificado |
|---|---|
| Título | Predicción de disponibilidad hídrica y riesgo de sequía en cuencas de La Libertad |
| Área | Agua · clima · pronóstico |
| Problema | Los gestores necesitan interpretar series meteorológicas e hidrológicas para reconocer déficit hídrico y anticipar periodos críticos |
| Pregunta | ¿Los modelos multivariados mejoran el pronóstico de variables hidrometeorológicas frente a modelos estadísticos de referencia? |
| Vacío / novedad | Comparar modelos con distintos horizontes y analizar su **transferencia entre estaciones o subcuencas** |
| Módulos pedidos | Ingesta de estaciones, control de calidad, indicadores de sequía, pronóstico, intervalos de incertidumbre, mapas y alertas |
| Datos | SENAMHI y SNIRH-ANA (cobertura a verificar; algunos servicios requieren registro) |
| Evaluación | MAE, RMSE, sesgo, desempeño por estación y horizonte, comparación con **persistencia y climatología**, validación temporal de **origen móvil** |
| Impacto | Planificación del agua; identificación de periodos de vigilancia prioritaria |
| Riesgo declarado | Un pronóstico meteorológico no equivale a la disponibilidad hídrica completa; las alertas no reemplazan decisiones oficiales |

**Objetivo general.** Desarrollar una plataforma de IA que pronostique el Índice de Precipitación Estandarizado a 3 meses (SPI-3) y la probabilidad de sequía en puntos de las cuencas de La Libertad, con rigor estadístico, explicabilidad, trazabilidad y seguridad.

**Objetivos específicos.**
1. Integrar y validar series hidrometeorológicas mensuales (datos semilla sintéticos → dataset público verificable).
2. Construir indicadores de sequía (SPI-1/3/6/12, categorías de McKee).
3. Entrenar y comparar 3 algoritmos individuales y 2 híbridos frente a persistencia y climatología.
4. Validar estadísticamente (origen móvil, Diebold–Mariano, Friedman, McNemar, bootstrap de bloques).
5. Explicar predicciones (SHAP, LIME) y cuantificar incertidumbre (intervalos conformales).
6. Evaluar la transferencia espacial (dejar-una-estación-fuera, LOSO).
7. Desplegar una aplicación segura y auditable con dashboard, alertas y reportes.

**Tipo de problema de IA.** Pronóstico de series temporales multivariadas en panel (estación × mes), formulado como:
* **Regresión** (principal): SPI-3 en *t + h*, con *h* ∈ {1, 2, 3, 6} meses.
* **Clasificación binaria** (complementaria, operativa): sequía = SPI-3(*t + h*) ≤ −1. Habilita alertas probabilísticas y las métricas de clasificación solicitadas (matriz de confusión, ROC, PR, calibración) **sólo donde aplican**.

**Usuarios y necesidades.**

| Usuario | Necesidad | Rol en la plataforma |
|---|---|---|
| Gestor de recursos hídricos (ALA/ANA, gobierno regional) | Saber qué subcuencas entrarán en déficit y cuándo | Usuario de consulta / Analista |
| Junta de usuarios de riego | Planificar campañas y turnos de riego | Usuario de consulta |
| Técnico de monitoreo | Cargar datos, ejecutar pronósticos periódicos | Operador |
| Científico de datos | Entrenar, validar y desplegar modelos | Científico de datos |
| Administrador TI | Usuarios, respaldos, configuración | Administrador / Superadministrador |
| Control interno | Revisar accesos y cambios | Auditor |

## 1.2 Supuestos técnicos adoptados (explícitos)

| # | Supuesto | Justificación / mitigación |
|---|---|---|
| S1 | Variable objetivo: **SPI-3** (no caudal) | El documento advierte que el pronóstico meteorológico no equivale a disponibilidad hídrica; sin series de caudal públicas y continuas, el SPI-3 es el indicador estándar OMM de sequía agrícola/hidrológica temprana. El módulo es extensible a caudal. |
| S2 | Dataset público: **NASA POWER** (precipitación corregida `PRECTOTCORR` y variables de superficie derivadas de reanálisis GMAO) + **ONI de NOAA** | SENAMHI/ANA requieren registro o descarga manual; se implementó el importador de SENAMHI (formato diario) para reemplazar la fuente sin cambiar la arquitectura. |
| S3 | 10 puntos representativos (costa y sierra) | Coordenadas aproximadas de capitales provinciales/distritales; **no son estaciones in situ**. Puntos que caen en la misma celda de grilla se excluyen automáticamente (detectado en el EDA: OTU=TRU y SCH=HUA). |
| S4 | Periodo de referencia del SPI = periodo de entrenamiento (para modelado) y 1991–2020 (para monitoreo) | Evita fuga de información; el periodo normal OMM es el estándar para el monitoreo. |
| S5 | Prueba independiente: fechas ≥ 2015-01-01 | ~10 años no usados en optimización ni selección. |
| S6 | Recuperación de contraseña por código de un solo uso entregado por un administrador | No existe servidor de correo; el canal es reemplazable por SMTP. |
| S7 | PostgreSQL 16 local con binarios empaquetados (`pgserver`) | El equipo no tiene Docker ni PostgreSQL instalados; `docker-compose.yml` usa la imagen oficial `postgres:16`. |
| S8 | Ley N.º 29733 (Protección de Datos Personales, Perú) y su reglamento (D.S. 016-2024-JUS) | Se minimizan datos personales (sólo usuario, nombre, correo, IP de acceso con fin de seguridad). |

## 1.3 Matriz de requerimientos y trazabilidad (requerimiento → código → prueba)

| ID | Requerimiento funcional | Implementación | Prueba |
|---|---|---|---|
| RF01 | Inicio/cierre de sesión, control de sesiones (expiración e inactividad) | `backend/api/auth.py`, `backend/security/deps.py` | `test_api.py::test_login_ok_and_bad`, `test_requires_authentication` |
| RF02 | Usuarios, perfiles configurables | `backend/api/users.py`, `auth.py::update_profile`, tabla `profiles` | `test_password_policy_and_user_crud` |
| RF03 | RBAC por módulo y operación, configurable sin código | `security/rbac.py`, tablas `roles/permissions/role_permissions`, `PUT /roles/{id}/permissions` | `test_rbac_matrix`, `test_rbac_operation_level`, `test_permissions_configurable_without_code` |
| RF04 | Hash Argon2id, política de contraseñas, bloqueo por intentos | `security/passwords.py`, `auth.py::login` | `test_password_policy_and_user_crud`, `test_lockout_after_failed_attempts` |
| RF05 | Recuperación segura de contraseñas | `auth.py::forgot/reset` (token SHA-256, 30 min, un solo uso) | `test_password_reset_flow` |
| RF06 | Bitácora persistente con todos los campos exigidos, inmutable, sin secretos | `audit/service.py`, middleware `main.py`, migración `b2f1a0c3d4e5` | `test_audit_records_and_is_immutable` |
| RF07 | Búsqueda, filtros, exportación, verificación, retención de la bitácora | `users.py::/audit*`, función SQL `audit_purge` | `test_audit_records_and_is_immutable` |
| RF08 | Importar CSV/Excel, validar esquema, versionar, procedencia, ETL, diferenciar semilla/real | `services/datasets.py`, `ml/data/*`, `api/data.py` | `test_data_upload_validation_and_query`, `test_validation_*`, `test_clean_*` |
| RF09 | Dataset público reemplazable sin cambiar arquitectura | `ml/data/public_sources.py`, `ml/data/senamhi.py` | Ejecución real documentada en `05_resultados.md` |
| RF10 | EDA completo | `ml/eda/eda.py`, `frontend/views/eda.py` | `test_eda` |
| RF11 | 3 algoritmos individuales + 2 híbridos, Optuna, CV temporal, MLflow, versiones | `ml/algorithms`, `ml/hybrid_models`, `ml/training/experiment.py` | `test_models.py`, `test_e2e.py::test_experiment_results_complete` |
| RF12 | Métricas y validación estadística robusta | `ml/evaluation/metrics.py`, `stats_tests.py` | `test_*metrics*`, `test_dm_*`, `test_mcnemar_and_friedman`, `test_holm_monotone` |
| RF13 | Selección multicriterio del ganador (no sólo Accuracy) | `Experiment.select` | `test_experiment_results_complete` |
| RF14 | Explicabilidad global/local, estabilidad | `ml/explainability/xai.py` | `test_local_explanation_sums_to_prediction` |
| RF15 | Predicción individual y por lotes, validación, registro, descarga | `services/mlops.py::predict`, `api/ml.py` | `test_predictions_with_explanation` |
| RF16 | Dashboard por rol con KPI, filtros, tendencias, alertas | `api/system.py::dashboard`, `views/dashboard.py` | `test_dashboard_real_data` |
| RF17 | Reportes operacional, gestión, científico y auditoría en PDF/DOCX/XLSX | `reporting/*` | `test_reports.py`, `test_e2e.py::test_reports_valid_files` (12 combinaciones) |
| RF18 | Figuras descargables (PNG 300 ppp, SVG, HTML) con interpretación | `ml/viz/figures.py`, `frontend/components/ui.py::figura` | `test_pdf_valid` (figura renderizada) |
| RF19 | Tablas numeradas con interpretación y exportación a Excel | `ui.py::tabla`, `reporting/builder.py::table_xlsx` | `test_single_table_export` |
| RF20 | Administración: parámetros, catálogos, respaldos, restauración, estado | `api/system.py::/admin*` | `test_backup` |
| RF21 | MLOps: registro, deriva, degradación, alertas, despliegues, reentrenamiento, reversión | `services/mlops.py`, `ml/monitoring/drift.py` | `test_drift_promote_rollback`, `test_psi_stable_vs_shifted` |

| ID | Requerimiento no funcional | Cómo se cumple |
|---|---|---|
| RNF01 Seguridad | Autorización en backend, mínimo privilegio en BD (rol `cds_app` sin UPDATE/DELETE en `audit_log`), consultas parametrizadas (ORM), validación Pydantic, cabeceras de seguridad, errores sin detalles internos, secretos en `.env` |
| RNF02 Reproducibilidad | Semillas fijas, versiones de datasets con SHA-256, artefactos con SHA-256 verificado al cargar, `requirements.txt` con versiones exactas, MLflow |
| RNF03 Rendimiento | Inferencia < 1 ms/registro (individuales), SHAP local ~1–3 s; entrenamiento en segundo plano |
| RNF04 Usabilidad | Interfaz en español, ayuda contextual, mensajes de validación, vistas según permisos |
| RNF05 Mantenibilidad | Capas separadas (presentación, API, servicios, datos, ML, reportes, seguridad, auditoría) |
| RNF06 Portabilidad | Docker Compose; ejecución local en Windows sin Docker |

## 1.4 Indicadores (KPI), sostenibilidad y ODS

* **KPI técnicos:** RMSE y MAE del SPI-3 pronosticado; *skill score* frente a persistencia (> 0 exigido); AP y MCC de la alerta de sequía; cobertura empírica de los intervalos de 80 %/95 %; tiempo de respuesta.
* **KPI operativos:** predicciones emitidas, alertas, procesos fallidos, logins fallidos, disponibilidad de la API.
* **Indicadores de impacto sostenible:** n.º de puntos en sequía, % histórico de meses en sequía, anticipación (horizonte) de la alerta, cobertura espacial vigilada.
* **ODS:** 6.4 (escasez de agua), 13.1 (resiliencia climática), 2.4 (agricultura sostenible), 11.5 (desastres).

## 1.5 Casos de uso e historias de usuario

```mermaid
flowchart LR
  G((Gestor / Consulta)) --> D[Consultar dashboard y alertas]
  G --> R[Descargar reportes de gestión]
  O((Operador)) --> I[Importar datos] & P[Ejecutar pronóstico por lotes]
  C((Científico de datos)) --> E[Ejecutar EDA] & T[Entrenar y comparar modelos] & X[Revisar explicabilidad] & M[Promover / revertir modelo]
  A((Administrador)) --> U[Gestionar usuarios y permisos] & B[Respaldos y parámetros]
  Au((Auditor)) --> L[Revisar y exportar bitácora] & V[Verificar integridad]
```

* *Como gestor*, quiero ver qué puntos tienen SPI-3 ≤ −1 y su pronóstico a 1–3 meses, para priorizar la vigilancia.
* *Como operador*, quiero cargar el mes nuevo y obtener las predicciones de todas las estaciones en un solo paso.
* *Como científico de datos*, quiero comparar 5 modelos con pruebas estadísticas antes de desplegar uno.
* *Como auditor*, quiero comprobar que nadie modificó la bitácora.

## 1.6 Riesgos

| Riesgo | Mitigación |
|---|---|
| Datos de grilla con sesgos (subestiman lluvia andina; no capturan bien El Niño costero) | SPI es relativo a la climatología propia; documentado; importador SENAMHI listo |
| Fuga de información temporal | Origen móvil con brecha de *h* meses; SPI ajustado sólo con entrenamiento; prueba posterior al corte |
| Uso de alertas como decisión oficial | Advertencias en cada predicción y reporte |
| Sobreajuste en la sintonización | Prueba independiente, CV anidada opcional, penalización de la brecha entrenamiento–CV en la selección |
| Pérdida de datos | `pg_dump` desde la interfaz, artefactos con huella |

## 1.7 Criterios de aceptación (medibles)

1. Todas las pruebas automatizadas críticas pasan (`pytest`): unitarias, API e integración de extremo a extremo.
2. El modelo ganador tiene *skill* > 0 frente a persistencia en la prueba independiente (regresión) y AP > prevalencia (clasificación).
3. PDF, DOCX y XLSX generados se abren con `pypdf`, `python-docx` y `openpyxl`.
4. La bitácora rechaza UPDATE/DELETE y su cadena HMAC se verifica íntegra.
5. Un usuario sin permiso recibe 403 en cada módulo restringido.
6. La aplicación inicia con los comandos de `docs/04_manuales.md`.
