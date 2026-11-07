# 2. Arquitectura de software y modelo de datos

## 2.1 Tecnologías seleccionadas

| Componente | Tecnología (versión verificada) |
|---|---|
| Lenguaje | Python 3.11.9 (compatible 3.12; imagen Docker `python:3.12-slim`) |
| Frontend | Streamlit 1.67 (navegación multipágina por permisos) |
| Backend | FastAPI 0.162 + Uvicorn 0.54 |
| Base de datos | PostgreSQL 16.2 |
| ORM / migraciones | SQLAlchemy 2.1 / Alembic 1.20 |
| Datos | Pandas 3.1, NumPy 2.4, SciPy 1.17 |
| ML | scikit-learn 1.9, XGBoost 3.2 (LightGBM/CatBoost no se usan: XGBoost cubre el *boosting* y evita redundancia) |
| Optimización | Optuna 5.0 (TPE + poda por mediana) |
| Explicabilidad | SHAP 0.51, LIME 0.2 |
| Visualización | Plotly 7.1 (+ Kaleido 1.5 para PNG/SVG); Matplotlib/Seaborn disponibles |
| Reportes | ReportLab 5.0, python-docx 1.2, openpyxl 3.1 |
| Experimentos | MLflow 3.18 (almacén SQLite en `artifacts/mlflow.db`) |
| Pruebas | pytest 9.2, httpx, pypdf |
| Seguridad | argon2-cffi (Argon2id) |
| Contenedores | Docker + Docker Compose (archivos incluidos) |

## 2.2 Vista de componentes

```mermaid
flowchart TB
  subgraph Presentación
    UI[Streamlit<br/>frontend/app.py + views/*]
  end
  subgraph API["API REST (FastAPI, /api/v1)"]
    MW[Middleware: correlación, auditoría, cabeceras de seguridad]
    AUTH[auth] --- USR[usuarios/roles/auditoría] --- DATA[datos/EDA] --- MLR[modelos/predicción/MLOps] --- SYS[dashboard/reportes/admin]
  end
  subgraph Servicios
    SEC[security: Argon2id, sesiones, RBAC]
    AUD[audit: cadena HMAC]
    DS[services.datasets: ETL, versiones]
    OPS[services.mlops: experimentos, registro, despliegue, inferencia, deriva]
    REP[reporting: PDF/DOCX/XLSX]
  end
  subgraph ML["Núcleo científico (ml/)"]
    SRC[data: semilla, NASA POWER, ONI, SENAMHI, esquema]
    PRE[preprocessing: SPI, características, pipeline]
    ALG[algorithms + hybrid_models]
    EVA[evaluation: splits, métricas, pruebas]
    XAI[explainability: SHAP, LIME]
    INF[inference] --- MON[monitoring: PSI/KS]
    VIZ[viz: figuras + interpretación]
  end
  PG[(PostgreSQL 16<br/>metadatos, observaciones,<br/>bitácora inmutable)]
  FS[(Artefactos en disco<br/>modelos .joblib SHA-256,<br/>datasets CSV, reportes)]
  MLF[(MLflow)]
  UI -- HTTP + Bearer --> MW --> AUTH
  API --> Servicios --> PG
  OPS --> ML
  OPS --> FS
  OPS --> MLF
  REP --> VIZ
  UI -. reutiliza .-> VIZ
```

**Separación de capas.** Presentación (`frontend/`), API (`backend/api`), lógica de negocio (`backend/services`), acceso a datos (`backend/models`, `backend/core/database.py`), entrenamiento (`ml/training`), inferencia (`ml/inference`), reportes (`reporting/`), autenticación (`backend/security`) y auditoría (`backend/audit`). El frontend **nunca** accede a la base de datos: sólo consume la API.

## 2.3 Flujos principales

**Entrenamiento**

```mermaid
sequenceDiagram
  actor C as Científico de datos
  participant UI as Streamlit
  participant API as FastAPI
  participant W as Hilo de entrenamiento
  participant DB as PostgreSQL
  C->>UI: Configura tarea, horizonte, ensayos
  UI->>API: POST /experiments
  API->>DB: experiments(PENDIENTE), jobs, audit_log
  API-->>UI: 202 Aceptado
  API->>W: encola
  W->>DB: carga observaciones (versión de dataset)
  W->>W: SPI → características → partición temporal → Optuna (origen móvil) → híbridos → pruebas → selección → prueba → SHAP/LIME → LOSO
  W->>DB: progreso (polling desde la UI)
  W->>DB: models, model_versions, hyperparameters, metrics; despliegue inicial del ganador
  W->>DB: audit_log(entrenamiento_finalizado)
```

**Predicción**: `POST /predictions` → carga del modelo en producción (verificación SHA-256) → construcción causal de características con el *FeatureBuilder* guardado en el artefacto → validación de entradas → predicción + intervalo conformal + nivel de alerta → SHAP local → `predictions` + `explanations` → notificación si hay alerta → auditoría.

## 2.4 Modelo entidad–relación

```mermaid
erDiagram
  users ||--o{ user_roles : tiene
  roles ||--o{ user_roles : asignado
  roles ||--o{ role_permissions : concede
  permissions ||--o{ role_permissions : incluido
  users ||--o| profiles : perfil
  users ||--o{ sessions : abre
  users ||--o{ password_reset_tokens : solicita
  data_sources ||--o{ datasets : origina
  datasets ||--o{ dataset_versions : versiona
  dataset_versions ||--o{ observations : contiene
  stations ||--o{ observations : mide
  dataset_versions ||--o{ experiments : alimenta
  experiments ||--o{ model_versions : produce
  models ||--o{ model_versions : versiona
  model_versions ||--o{ hyperparameters : usa
  model_versions ||--o{ metrics : evalua
  model_versions ||--o{ predictions : genera
  stations ||--o{ predictions : para
  predictions ||--o| explanations : explica
  model_versions ||--o{ deployments : despliega
  model_versions ||--o{ drift_reports : monitorea
  users ||--o{ reports : genera
  users ||--o{ notifications : recibe
  users ||--o{ jobs : lanza
  audit_log }o--|| users : "registra (sin FK: la bitácora sobrevive al usuario)"
  settings
  catalog_items
```

### Definición de tablas (resumen)

| Tabla | Clave primaria | Claves foráneas / restricciones | Índices |
|---|---|---|---|
| `users` | `id` | `username`, `email` únicos | `username` |
| `roles`, `permissions` | `id` | `code` único (`módulo:acción`) | `code` |
| `user_roles`, `role_permissions` | compuesta | FK con `ON DELETE CASCADE` | PK |
| `profiles` | `id` | `user_id` único → `users` | — |
| `sessions` | `id` (UUID) | `user_id` → `users`; `token_hash` (SHA-256) único | `token_hash`, `user_id` |
| `password_reset_tokens` | `id` | `token_hash` único; expiración y uso único | `user_id` |
| `audit_log` | `id` (bigserial) | `event_id` UUID único; `CHECK status IN ('EXITO','ERROR')`; trigger de inmutabilidad; `prev_hash`/`row_hash` | `ts`, `username`, `module`, `operation`, `status`, `correlation_id` |
| `data_sources` | `id` | `CHECK kind IN ('SINTETICO','PUBLICO','USUARIO')` | — |
| `datasets` | `id` | `source_id` → `data_sources`; `name` único | — |
| `dataset_versions` | `id` | `UNIQUE(dataset_id, version)`; ruta + SHA-256 del archivo | `dataset_id` |
| `stations` | `id` | `code` único; `CHECK` de latitud/longitud | `code` |
| `observations` | `id` | `UNIQUE(dataset_version_id, station_id, obs_date)`; `CHECK precip ≥ 0`, `0 ≤ HR ≤ 100` | `(dataset_version_id, obs_date)` |
| `experiments` | `id` | `CHECK task`, `CHECK horizon BETWEEN 1 AND 12` | `status` |
| `models` | `id` | `UNIQUE(algorithm, task, horizon)` | — |
| `model_versions` | `id` | `UNIQUE(model_id, version)`; `CHECK stage IN (candidato, produccion, archivado)`; ruta + SHA-256 del artefacto | `model_id`, `stage` |
| `hyperparameters`, `metrics` | `id` | → `model_versions` | `model_version_id` |
| `predictions` | `id` | → `model_versions`, `stations`, `users` | `target_date`, `station_id`, `batch_id`, `created_at` |
| `explanations` | `id` | `prediction_id` único | — |
| `reports` | `id` | `CHECK fmt`, `CHECK report_type`; ruta + SHA-256 | — |
| `settings`, `catalog_items`, `notifications`, `jobs`, `deployments`, `drift_reports` | `id`/`key` | ver `backend/models/entities.py` | — |

Los **modelos binarios y los datasets no se almacenan en PostgreSQL**: se guardan en `artifacts/` y `datasets/`, y la base conserva su ruta, huella SHA-256 y metadatos.

### Migraciones y scripts

* `database/migrations/versions/e707f762c89d_esquema_inicial.py` – tablas, claves, índices y restricciones (autogenerada con Alembic desde los modelos ORM).
* `database/migrations/versions/b2f1a0c3d4e5_proteccion_bitacora.py` – trigger `audit_log_inmutable`, bloqueo de `TRUNCATE`, función `audit_purge(dias)` `SECURITY DEFINER` (retención ≥ 365 días) y privilegios mínimos del rol de aplicación.
* `scripts/pg_local.py` (instancia local), `database/docker-init.sh` (contenedor), `scripts/init_db.py` (migraciones + datos semilla de referencia).

### Consultas de ejemplo

```sql
-- SPI-3 no se guarda: se recalcula; precipitación de los últimos 12 meses del dataset activo
SELECT s.code, o.obs_date, o.precip_mm
FROM observations o JOIN stations s ON s.id = o.station_id
JOIN dataset_versions v ON v.id = o.dataset_version_id
JOIN datasets d ON d.id = v.dataset_id AND d.is_active
WHERE v.version = (SELECT max(version) FROM dataset_versions WHERE dataset_id = d.id)
  AND o.obs_date >= (SELECT max(obs_date) FROM observations WHERE dataset_version_id = v.id) - interval '11 months'
ORDER BY s.code, o.obs_date;

-- Modelo en producción por tarea y su RMSE en prueba con IC95
SELECT m.task, m.horizon, m.name, mv.version, mt.value, mt.ci_low, mt.ci_high
FROM model_versions mv JOIN models m ON m.id = mv.model_id
JOIN metrics mt ON mt.model_version_id = mv.id AND mt.split = 'prueba' AND mt.name IN ('rmse', 'average_precision')
WHERE mv.stage = 'produccion';

-- Logins fallidos por usuario en las últimas 24 h
SELECT username, count(*) FROM audit_log
WHERE operation = 'login' AND status = 'ERROR' AND ts > now() - interval '1 day' GROUP BY username;

-- Alertas emitidas por estación y mes objetivo
SELECT s.code, p.target_date, p.alert_level, p.value FROM predictions p JOIN stations s ON s.id = p.station_id
WHERE p.alert_level LIKE 'ALERTA%' ORDER BY p.target_date DESC;
```

### Estrategia de respaldo y recuperación

* **Respaldo lógico** `pg_dump -F c` desde *Administración → Respaldos* (o `POST /api/v1/admin/backup`); el archivo se guarda en `backups/` con su SHA-256 y la operación queda en la bitácora.
* **Restauración** `pg_restore --clean --if-exists --single-transaction` (sólo superadministrador, con confirmación).
* **Artefactos**: respaldar `artifacts/`, `datasets/` y `reports/generados/` junto con el volcado (las huellas SHA-256 permiten verificar la consistencia).
* Recomendado en producción: respaldo diario programado, retención 30 días y copia fuera del servidor; WAL archiving si se requiere RPO < 24 h.

## 2.5 Seguridad y protección de datos

| Control | Implementación |
|---|---|
| Autenticación | Token opaco aleatorio de 256 bits; en BD sólo su SHA-256; expiración absoluta (8 h) y por inactividad (60 min); revocación al cerrar sesión o cambiar contraseña |
| Autorización | RBAC verificado en **cada endpoint del backend** (`require("módulo:acción")`); el frontend sólo oculta opciones |
| Contraseñas | Argon2id (t = 3, m = 64 MiB, p = 2), política (≥10, mayúscula, minúscula, dígito, símbolo, sin usuario), bloqueo 15 min tras 5 intentos, tiempo constante para usuarios inexistentes |
| Mínimo privilegio en BD | `cds_owner` (DDL/migraciones) y `cds_app` (DML) sin UPDATE/DELETE/TRUNCATE en `audit_log`; `public` sin CREATE |
| Inyección SQL | ORM/SQLAlchemy con parámetros enlazados; sin SQL concatenado con entradas de usuario |
| Validación | Pydantic (tipos, rangos, patrones), esquema de datos, extensiones permitidas (CSV/XLSX), tamaño máximo 20 MB, nombres de archivo saneados, rutas de descarga confinadas |
| Integridad de artefactos | SHA-256 verificado antes de deserializar un modelo |
| Bitácora | Inmutable por trigger, encadenada con HMAC-SHA256, saneamiento de claves sensibles |
| Errores | Respuestas genéricas con `correlation_id`; trazas sólo en el log del servidor |
| Secretos | `.env` generado aleatoriamente (`scripts/setup_env.py`), excluido del control de versiones |
| Comunicaciones | En producción, publicar detrás de un proxy inverso con TLS (Nginx/Traefik); `--proxy-headers` habilitado |
| Datos personales | Ley 29733: datos mínimos, finalidad de seguridad para IP, acceso restringido a auditoría |
