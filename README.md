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

> Las alertas de esta plataforma son de apoyo a la decisión y **no sustituyen** los avisos oficiales de SENAMHI, ANA o INDECI.
