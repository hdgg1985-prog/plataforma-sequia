# 6. Limitaciones, funciones no verificadas y recomendaciones

## 6.1 Limitaciones científicas

1. **El SPI no es disponibilidad hídrica.** Mide el déficit de precipitación relativo a la climatología; no incluye caudales, glaciares, almacenamiento en reservorios (p. ej., Gallito Ciego, Palo Redondo), aguas subterráneas ni demanda. Cumple la advertencia del documento original.
2. **Datos de reanálisis/grilla.** NASA POWER representa promedios de celda (~50 km); subestima los totales andinos y suaviza extremos locales; la costa hiperárida tiene SPI poco informativo en meses secos. Cuatro puntos compartían celda y se excluyeron dos (OTU y SCH).
3. **Representatividad espacial.** 8 celdas únicas (dataset público) para ~25 500 km²; la vertiente oriental (Pataz, Bolívar) tiene muy pocos puntos.
4. **Supuesto de estacionariedad.** El SPI usa un periodo de referencia fijo; el cambio climático puede desplazar la climatología (se recomienda re-ajustar cada década).
5. **Explicaciones ≠ causalidad.** SHAP y LIME describen el comportamiento del modelo; las correlaciones con ONI son asociaciones.
6. **Pruebas estadísticas.** Friedman/Wilcoxon con 5 pliegues tienen baja potencia; Diebold–Mariano asume estacionariedad de la diferencia de pérdidas; McNemar asume independencia (aproximado con autocorrelación).
7. **Intervalos conformales** asumen intercambiabilidad de residuos entre periodos; la cobertura empírica en prueba se informa para verificarlo.
8. **Pronóstico del ONI.** El modelo usa ONI observado hasta *t*; no incorpora pronósticos ENSO oficiales (mejora posible).

## 6.2 Funciones no verificadas o parcialmente verificadas

| Componente | Estado |
|---|---|
| Docker Compose (`docker-compose.yml`, `docker/Dockerfile`, `database/docker-init.sh`) | **No ejecutado**: el equipo de desarrollo no tiene Docker. Escrito según las imágenes oficiales; debe probarse antes de producción. |
| Importador SENAMHI (`ml/data/senamhi.py`) | **Parcialmente verificado.** Admite los formatos que documenta SENAMHI: texto separado por espacios sin encabezado (año, mes, día, precipitación, Tmáx, Tmín; −99.9 = faltante), según su tutorial de descarga, y tablas con «AÑO / MES / DÍA», «S/D» (sin datos) y «T» (trazas → 0), según sus reportes de estación; también columnas AÑO/MES/DIA separadas en Excel. Se probó con archivos construidos en esos formatos (`tests/test_senamhi.py` y `test_upload_senamhi_txt`), **no con una descarga real**: confírmese con la primera estación descargada. |
| Envío de correos de recuperación | No implementado (sin servidor SMTP): el código se entrega por notificación a administradores. |
| TLS/HTTPS | Responsabilidad del proxy inverso en producción; en local se usa HTTP en 127.0.0.1. |
| Restauración de respaldos (`/admin/restore`) | **Verificada en la base de pruebas** (`test_backup_and_restore_roundtrip`): respaldo → cambio → restauración; el cambio desaparece, la cadena de la bitácora sigue íntegra, el trigger de inmutabilidad se conserva y la restauración queda auditada. Los registros de bitácora posteriores al respaldo se pierden al restaurar (propio de una restauración lógica): exporte la bitácora antes de restaurar. Los respaldos de prueba se guardan aparte (`backups/_pruebas`). No se ejecutó sobre la base principal. |
| CV anidada | Implementada como opción; no forma parte de los experimentos documentados por su costo computacional (ver `05_resultados.md`). |
| Python 3.12 | El entorno verificado es Python 3.11.9; la imagen Docker usa 3.12 (no ejecutada). |
| LightGBM / CatBoost | No se incluyeron: XGBoost ya representa el *boosting* y el prompt los indica «según pertinencia». |
| Concurrencia de entrenamiento | Un solo trabajador de entrenamiento por instancia de la API (cola en memoria). Si el servicio se reinicia durante un entrenamiento, al arrancar los procesos huérfanos se marcan como ERROR (verificado por `test_orphan_experiments_are_recovered`) y deben relanzarse. Para varias réplicas se requiere una cola externa (p. ej., Celery/Redis). |
| Persistencia de sesión del frontend al recargar la página | Streamlit pierde `session_state` al recargar el navegador: el usuario debe volver a iniciar sesión (la sesión del backend expira por inactividad). |

## 6.3 Recomendaciones

1. Incorporar series de estaciones SENAMHI y caudales de la ANA (SNIRH) y comparar con la grilla.
2. Usar productos de precipitación de mayor resolución (CHIRPS 0,05°, PISCO de SENAMHI) mediante el mismo esquema canónico.
3. Agregar pronósticos ENSO (IRI/NMME) como predictores para horizontes ≥ 3 meses.
4. Extender a un índice hídrico (SPEI con evapotranspiración o balance con caudales).
5. Programar reentrenamiento anual y análisis de deriva mensual; publicar el modelo sólo tras revisión del experimento.
6. Desplegar detrás de TLS, con SMTP para recuperación de contraseñas y respaldos automáticos fuera del servidor.
