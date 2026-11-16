# 4. Manuales: instalación, usuario, administrador, API y despliegue

## 4.1 Manual de instalación (desde cero)

### Opción A – Windows/Linux sin Docker (verificada en Windows 11, Python 3.11.9)

```powershell
cd plataforma_hidrica
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt     # Linux: .venv/bin/python
.\.venv\Scripts\python.exe scripts\setup_env.py                    # genera .env con secretos aleatorios
.\.venv\Scripts\python.exe scripts\pg_local.py init                # inicializa el clúster PostgreSQL 16
.\.venv\Scripts\python.exe scripts\pg_local.py start
.\.venv\Scripts\python.exe scripts\pg_local.py createdb            # roles cds_owner / cds_app y base cds_hidrico
.\.venv\Scripts\python.exe scripts\init_db.py --semilla --demo-usuarios
.\.venv\Scripts\python.exe scripts\cli.py importar-publico          # NASA POWER + ONI (requiere internet)
```

* Si ya existe PostgreSQL instalado, ponga `PG_BIN_DIR` en `.env` apuntando a su carpeta `bin`.
* La contraseña inicial del superadministrador está en `.env` → `INITIAL_ADMIN_PASSWORD` (se exige cambiarla sólo a usuarios creados por terceros).
* Las pruebas de interfaz (`tests/test_frontend.py`) usan el usuario local `prueba_ui` (credenciales en `secrets/usuario_prueba_ui.txt`, o variables `UI_TEST_USER`/`UI_TEST_PASSWORD`). **Desactívelo antes de cualquier uso productivo** (Usuarios y roles → Editar → Activo). En esta instalación ya está desactivado: reactívelo sólo mientras ejecute `tests/test_frontend.py`.
* `--demo-usuarios` crea un usuario por rol; sus contraseñas se escriben en `secrets/usuarios_demo.txt` (archivo local, no versionado).

### Opción B – Docker Compose (archivos incluidos, no ejecutados en el entorno de desarrollo por no disponer de Docker)

```bash
python scripts/setup_env.py           # o copie .env.example a .env y complete los secretos
docker compose --env-file .env up -d --build
docker compose logs -f api
```

## 4.2 Iniciar, detener y probar

| Acción | Comando (Windows) |
|---|---|
| Iniciar todo | `powershell -ExecutionPolicy Bypass -File scripts\iniciar.ps1` |
| Detener todo | `powershell -ExecutionPolicy Bypass -File scripts\detener.ps1` |
| Sólo API | `.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000` |
| Sólo frontend | `.\.venv\Scripts\python.exe -m streamlit run frontend\app.py` |
| Pruebas rápidas | `.\.venv\Scripts\python.exe -m pytest -m "not lento"` |
| Pruebas completas (entrena modelos, ~15–25 min) | `.\.venv\Scripts\python.exe -m pytest` |
| Entrenar por CLI | `.\.venv\Scripts\python.exe scripts\cli.py entrenar --tarea regresion --horizonte 1 --ensayos 15` |

* Con `iniciar.ps1` (Windows): frontend http://localhost:8502 · API http://127.0.0.1:8010 · Documentación interactiva (OpenAPI/Swagger): http://127.0.0.1:8010/docs (puertos elegidos para no chocar con otras aplicaciones en 8000/8501; se cambian con `-ApiPort` / `-UiPort`). En Docker se mantienen 8501/8000 · ReDoc: `/redoc` · Esquema: `/openapi.json` (copia en `docs/openapi.json`).
* **Compartir temporalmente por internet** (túnel rápido de Cloudflare, sin cuenta): `powershell -ExecutionPolicy Bypass -File scripts\compartir.ps1` muestra una URL `https://….trycloudflare.com` (cambia en cada ejecución); cerrar con `scripts\compartir.ps1 -Detener`. Sólo se publica el frontend; la API y PostgreSQL siguen locales. El equipo debe permanecer encendido; si se reinicia o suspende, el enlace deja de existir y `compartir.ps1` genera uno nuevo (también inicia los servicios si están detenidos).
* **Acceso directo de invitado** (`GUEST_ACCESS=1` en `.env`): quien abre el enlace entra sin usuario ni contraseña al dashboard, predicción y reportes con el rol «Usuario de consulta» (sólo lectura). El invitado no tiene contraseña utilizable, no puede bloquearse, ni cambiar perfil o contraseña, y cada ingreso queda en la bitácora (`login_invitado`). El botón «Iniciar sesión con mi cuenta» permite entrar con un usuario propio. Para desactivarlo: `GUEST_ACCESS=0` y reiniciar, o desactivar el usuario `invitado`. Los permisos del invitado dependen del rol asignado al usuario `invitado` (Usuarios y roles → Editar): por defecto «consulta»; en esta instalación se le asignó «Analista» (ve datos, EDA, evaluación y monitoreo; ejecuta predicciones y reportes; no modifica datos, usuarios ni configuración).
* MLflow (opcional): `.\.venv\Scripts\python.exe -m mlflow ui --backend-store-uri sqlite:///artifacts/mlflow.db` → http://127.0.0.1:5000

## 4.3 Manual de usuario

1. **Ingreso**: usuario y contraseña. Tras 5 intentos fallidos la cuenta se bloquea 15 minutos. «Recuperar contraseña» genera un código de un solo uso que un administrador entrega por un canal verificado.
2. **Dashboard**: KPI (puntos en sequía, último mes, % histórico, SPI-12, alertas), mapa de SPI-3, tabla del estado actual (filtro costa/sierra), serie SPI-3 por punto con filtro de años, tendencia anual de sequía, ODS. Los perfiles técnicos ven además modelos en producción y experimentos; los de auditoría/administración, indicadores de seguridad.
3. **Gestión de datos**: importar NASA POWER + ONI (la carga de la semilla sintética sólo está disponible con `ALLOW_SYNTHETIC=1`, para pruebas; en operación normal los datos sintéticos se ocultan y no pueden entrenarse ni publicarse); subir CSV/Excel (canónico) o archivos SENAMHI diarios (TXT por espacios tal como se descarga, CSV o Excel; indicar el código de estación) con «Sólo validar» o «Importar»; ver versiones, calidad, ETL y procedencia; filtrar registros y exportarlos a Excel.
   - **Datos e imágenes** (nuevo, ver [07_modulo_imagenes.md](07_modulo_imagenes.md)): registrar un dataset público de imágenes (fuente, licencia, URL/DOI), cargar JPEG/PNG/GeoTIFF/JP2 validados por contenido, editar metadatos con historial, explorar la galería, validar grupos y particiones sin fuga y consultar estadística descriptiva por imagen y por píxel con exportación a Excel y PNG 600 ppp.
   - **Entrenamiento anidado 5×3** (menú IA, ver [08_entrenamiento_anidado.md](08_entrenamiento_anidado.md)): elegir fuente (SPI mensual o serie de caudal en m³/s), dataset con su SHA-256, tarea, horizonte (1, 2 o 4 periodos), modelo o modo comparativo, métrica primaria, ensayos y semilla; «Verificar datos para 5×3» antes de iniciar; seguir el progreso en «Monitoreo» (cancelable) y revisar tablas, figuras y el reporte Excel en «Resultados». CLI equivalente: `python -m ml.nested.cli train-nested --help`.
4. **Análisis exploratorio**: pestañas de descriptivos, distribuciones, faltantes/atípicos, correlaciones, temporal, espacial y grupos, variable objetivo, sesgos.
5. **Entrenamiento**: elegir tarea (regresión SPI-3 / clasificación sequía), horizonte, dataset, ensayos de Optuna, pliegues, inicio de la prueba, LOSO y CV anidada; seguir el progreso; comparar experimentos.
6. **Evaluación y explicabilidad**: matriz comparativa con IC95, curvas (pronóstico vs. observado y residuos en regresión; ROC, PR, matriz de confusión y calibración en clasificación), pruebas estadísticas, criterios de selección, robustez, sobreajuste, sensibilidad, SHAP/LIME, errores y transferencia.
7. **Predicción**: individual (punto, mes de referencia, tarea, horizonte) con valor, intervalo, nivel de alerta, explicación en lenguaje natural, contribuciones y advertencias; por lotes (todas las estaciones o archivo `station_code, ref_date`); registro consultable y exportable.
8. **Reportes**: elegir tipo y formato; descargar.
9. **Figuras y tablas**: cada figura tiene número, título, fuente e interpretación; «Preparar PNG/SVG» habilita la descarga en alta resolución (además de HTML interactivo y el ícono de cámara). Cada tabla tiene número, unidades, fuente, interpretación y botón «Exportar a Excel».

**Interpretación de niveles**: NORMAL (SPI > −0,5), VIGILANCIA (−1 < SPI ≤ −0,5), ALERTA MODERADA (≤ −1), SEVERA (≤ −1,5), EXTREMA (≤ −2). En clasificación: ALERTA si la probabilidad supera el umbral operativo. **Las alertas son de apoyo y no sustituyen avisos oficiales.**

## 4.4 Manual del administrador

* **Usuarios y roles**: crear usuarios (con contraseña inicial que deberán cambiar), editar roles, desactivar (baja lógica), generar contraseña temporal; matriz de permisos editable (los cambios se aplican sin reiniciar ni modificar código); crear roles nuevos.
* **Roles iniciales**: Superadministrador, Administrador, Científico de datos, Analista, Operador, Auditor, Usuario de consulta (ver `backend/security/rbac.py`).
* **Bitácora**: filtros por usuario, módulo, estado, operación, fechas, texto/ID de correlación; detalle de entrada/salida; exportación a Excel; verificación de integridad de la cadena HMAC; retención (`AUDIT_RETENTION_DAYS`, mínimo 365 días, aplicada por la función `audit_purge`).
* **Administración**: estado de servicios y tablas; parámetros de negocio (umbral de sequía, factor de degradación, PSI de alerta, periodo de referencia); catálogos (niveles de alerta, cuencas, ODS); respaldos y restauración (la restauración reemplaza toda la base, incluidos los registros de bitácora posteriores al respaldo: exporte la bitácora antes).
* **MLOps**: promover una versión, revertir, analizar deriva, reentrenar.
* **Notificaciones**: las solicitudes de restablecimiento de contraseña llegan como notificación de sistema visible sólo para administradores.

## 4.5 Documentación de la API (resumen; detalle en `/docs`)

| Método y ruta | Permiso | Descripción |
|---|---|---|
| `POST /api/v1/auth/login` · `logout` · `GET me` · `PUT me/profile` · `POST change-password` · `forgot-password` · `reset-password` · `GET sessions` | — / sesión | Autenticación y perfil |
| `GET/POST /users`, `PUT /users/{id}`, `POST /users/{id}/reset-password`, `DELETE /users/{id}` | `usuarios:*` | Usuarios |
| `GET /roles`, `GET /permissions`, `POST /roles`, `PUT /roles/{id}/permissions` | `roles:*` | RBAC |
| `GET /audit`, `GET /audit/export`, `GET /audit/verify`, `POST /audit/purge` | `auditoria:*` | Bitácora |
| `GET /stations`, `GET /data-dictionary`, `GET /datasets`, `POST /datasets/seed`, `POST /datasets/import-public`, `POST /datasets/upload`, `POST /datasets/validate`, `POST /datasets/{id}/activate`, `DELETE /datasets/versions/{id}`, `GET /datasets/versions/{id}/observations`, `GET .../export` | `datos:*` | Datos |
| `GET /eda/{version_id}`, `GET /eda-active` | `eda:ver` | EDA |
| `POST/GET /experiments`, `GET /experiments/{id}`, `.../results`, `.../predictions`, `.../trials/{modelo}` | `modelos:*` | Experimentos |
| `GET /models`, `POST /models/{id}/promote`, `POST /models/rollback`, `GET /deployments` | `modelos`, `monitoreo` | Registro y despliegue |
| `POST /predictions`, `POST /predictions/batch-file`, `GET /predictions`, `GET /predictions/{id}`, `GET /predictions-export` | `prediccion:*` | Inferencia |
| `POST/GET /monitoring/drift`, `POST /monitoring/retrain`, `GET /monitoring/performance` | `monitoreo:*` | Monitoreo |
| `GET /dashboard` | `dashboard:ver` | Dashboard por rol |
| `POST /reports`, `GET /reports`, `GET /reports/{id}/download` | `reportes:*` | Reportes |
| `GET/PUT /admin/settings`, `GET/POST /admin/catalogs`, `GET /admin/status`, `POST /admin/backup`, `GET /admin/backups`, `POST /admin/restore/{archivo}` | `admin:*` | Administración |
| `GET /notifications`, `POST /notifications/{id}/read`, `GET /jobs/{id}`, `GET /health` | sesión / público | Sistema |

Errores: `{"detail": ..., "correlation_id": ...}`; validación 422 con `detail.errores[]`. Cada respuesta incluye `X-Correlation-ID`.

## 4.6 Guía de despliegue en producción

1. Servidor Linux con Docker; `.env` con `APP_ENV=produccion` y secretos robustos.
2. `docker compose up -d --build`; la API ejecuta migraciones y la carga de referencia al iniciar.
3. Proxy inverso con TLS (Nginx/Traefik) delante de `frontend:8501` y `api:8000`; restringir `CORS_ORIGINS` al dominio.
4. Programar respaldos diarios (`POST /api/v1/admin/backup` o `pg_dump` del contenedor) y copiar `artifacts/`.
5. Importar el dataset público (`docker compose exec api python scripts/cli.py importar-publico`) y entrenar (`... cli.py entrenar ...`).
6. Monitorear `/api/v1/health` y la bitácora; ejecutar el análisis de deriva al incorporar datos nuevos.
