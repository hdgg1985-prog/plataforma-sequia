# 7. Módulo «Datos e imágenes» (Fase 1 – MVP)

Menú **Datos → Datos e imágenes** (`frontend/views/imagenes.py`). Carga de imágenes de **datasets públicos**
aportados por el usuario, con procedencia, metadatos, validación de grupos, partición sin fuga y estadística
descriptiva. Las imágenes son información visual **complementaria**: la plataforma no infiere sequía, caudal ni
disponibilidad hídrica a partir del color y no calcula índices espectrales (NDVI, NDWI, NDMI) sin bandas, escalas y
calibración documentadas. No reemplaza los avisos de SENAMHI o ANA.

## 7.1 Arquitectura

| Capa | Archivo | Responsabilidad |
|---|---|---|
| Ingestión | `ml/images/ingest.py` | Detección del formato **por firma binaria**, coincidencia con la extensión, límites, SHA-256, dHash, lectura reducida y vistas previas |
| Metadatos | `ml/images/metadata.py` | Campos obligatorios / opcionales / calculados y su validación |
| Grupos | `ml/images/groups.py` | Integridad de grupos, duplicados, redundancia aproximada, `GroupShuffleSplit`, `GroupKFold`, diagnóstico de fuga |
| Estadística | `ml/images/stats.py` | Nivel de archivo y nivel de píxel con notas de 7 elementos |
| Figuras | `ml/viz/image_figures.py` | Barras, dispersión de dimensiones, mapa de faltantes, histogramas por banda, cobertura |
| API | `backend/api/images.py` | `/api/v1/images/*` con RBAC y bitácora |
| Persistencia | `image_datasets`, `image_items`, `metadata_changes` | Migración `c3d4e5f6a7b8` |

Los archivos se guardan en `IMAGES_DIR` (por defecto `datasets/imagenes/ds_<id>/<uid>.<ext>`), **nunca como BLOB**.
La base guarda la ruta lógica relativa, el SHA-256 y los metadatos. El nombre original se conserva como dato; el
nombre interno es un UUID. La API no acepta rutas locales del usuario y verifica que toda ruta resuelta quede dentro del almacén.

## 7.2 Formatos y límites

| Formato | Lector | Estado en este equipo |
|---|---|---|
| JPEG / PNG | Pillow 12.3.0 | Habilitado |
| TIFF / GeoTIFF | Rasterio 1.4.4 (GDAL 3.10.3 incluido en la rueda) | Habilitado y comprobado (CRS, resolución, extensión, no-dato) |
| JPEG 2000 (JP2) | Rasterio – controlador JP2OpenJPEG | Habilitado (controlador presente). Sin prueba automatizada con un archivo JP2 real |

La interfaz muestra en cada momento qué formatos están realmente habilitados (`GET /images/config`).

Los límites se configuran en `.env` (ver `.env.example`):
- `IMG_MAX_FILE_MB` = 50
- `IMG_MAX_TOTAL_MB` = 200
- `IMG_MAX_FILES` = 100
- `IMG_MAX_MEGAPIXELS` = 120

Las dimensiones se comprueban **antes** de decodificar píxeles, como defensa contra bombas de descompresión. La lectura de cada archivo se corta al superar el límite. **No se admiten ZIP** en esta fase: las imágenes se cargan de forma individual.

## 7.3 Flujo de uso

1. **Identificar el dataset**: nombre, institución, URL o DOI, licencia, versión, fecha de descarga, región, cuenca, propósito y criterio de agrupación. Se registra como *borrador*.
2. **Seleccionar archivos**: carga múltiple.
3. **Prevalidar**: nombre, tamaño, formato real, dimensiones, bandas, tipo de dato, georreferenciación/CRS, SHA-256 y problemas detectados. También identifica los duplicados exactos.
4. **Metadatos**: comunes a todas las imágenes y por imagen (se editan en una tabla).
5. **Grupos**: obligatorios. Se pueden sugerir por sitio, fecha o prefijo del nombre, o marcar `SIN_GRUPO` de forma expresa.
6. **Confirmar y guardar**: resumen y casilla de confirmación de origen y licencia.

**Estados del dataset:**
- *borrador*
- *validado*: exige URL o DOI y licencia, y que no haya errores bloqueantes de grupos.
- *activo*: además exige confirmación; puede reemplazar a otro dataset activo, que se archiva.
- *archivado*: exige el permiso de eliminar.

Cualquier cambio de metadatos devuelve un dataset *validado* a *borrador*.

## 7.4 Validación de grupos y particiones

**Errores bloqueantes:**
- Imágenes activas sin grupo.
- Duplicados exactos en grupos distintos.
- Un mismo grupo repartido en varias particiones.

**Advertencias:**
- Imágenes `SIN_GRUPO`.
- Grupos con licencia, fuente, sensor, plataforma, sitio o cuenca heterogéneos.
- Fechas que abarcan más de 366 días.
- Pares casi idénticos entre grupos. Es una comprobación **aproximada** con dHash de 64 bits y una distancia de Hamming de hasta 5.
- Imágenes sin etiqueta o sin partición.

Si no hay etiquetas, el informe dice que la validación de clases **no se realizó**.

**Particiones:**
- La propuesta usa `GroupShuffleSplit` por grupo, con proporciones y semilla configurables.
- `GroupKFold` se ofrece solo como diagnóstico.
- No se usa partición aleatoria por imagen.

**Criterios para considerar válida una partición:**
- Ninguna fuga entre particiones y ninguna partición vacía.
- Al menos 2 grupos en la prueba.
- Al menos 2 imágenes por clase en cada partición.
- Ninguna imagen `SIN_GRUPO`.

Si falla alguno, la partición se marca como **exploratoria**.

## 7.5 Estadística descriptiva

**Nivel de archivo:**
- Cobertura.
- Tamaños, dimensiones y bandas.
- Faltantes, no-dato y duplicados.
- Conteos por grupo y etiqueta.
- Barras por grupo, clase, mes y formato.
- Mapa de calor de disponibilidad de metadatos.
- Dispersión de dimensiones.
- Cobertura geográfica por CRS. No se reproyecta; solo se dibujan en el mapa las imágenes en EPSG:4326.

**Nivel de píxel:**
- Por banda: mínimo, percentiles 2, 25, 50, 75 y 98, media, máximo y desviación estándar, más histogramas.
- Se calculan sobre una versión reducida (lado de 1024 px como máximo, vecino más cercano), excluyendo no-dato y transparencia.
- Muestreo de hasta 50 000 píxeles por banda con semilla 42.
- Solo se agregan imágenes con el mismo **perfil radiométrico** (formato, tipo de dato, número de bandas y sensor).
- Los píxeles no se tratan como observaciones independientes y los valores digitales no se interpretan como reflectancia.

Cada tabla y figura lleva una nota con 7 elementos:
1. qué representa,
2. unidad de análisis,
3. tamaño,
4. resumen empleado,
5. conclusión descriptiva,
6. limitación,
7. relevancia operativa.

**Exportación:**
- Las tablas se exportan a Excel con su nota.
- Las figuras se exportan en PNG a 600 ppp (la resolución va incrustada en el archivo), SVG o HTML.
- El libro Excel completo trae una hoja por bloque, cada una con su interpretación.

## 7.6 Permisos y auditoría

| Rol | Permisos `imagenes:*` |
|---|---|
| Superadministrador, Administrador | todos |
| Científico de datos | todos (ver, crear, editar, eliminar, ejecutar, exportar) |
| Analista (incluye al invitado del enlace en esta instalación) | ver, exportar |
| Operador | ver, crear (cargar) |
| Auditor | ver |
| Consulta | ninguno |

Los permisos de un módulo nuevo se otorgan a los roles existentes al ejecutar `scripts/init_db.py`. Se aplica la matriz inicial y no se tocan los permisos ya personalizados.

**Eventos que se registran en la bitácora:**
- `crear_dataset`
- `carga_iniciada` y `carga_completada`, con cantidades, SHA-256 abreviados y rechazos
- `editar_metadatos_dataset`, `editar_metadatos_imagen` y `editar_metadatos_lote`, con los valores anteriores y nuevos resumidos
- `cambiar_estado_*`
- `excluir_imagen`
- `validar_grupos`
- `proponer_particion` y `aplicar_particion`
- `exportar_tabla`, `exportar_figura` y `exportar_estadisticas_excel`

No se registran contenidos de archivos ni secretos. La tabla `metadata_changes` guarda el historial campo por campo, y el rol de la aplicación no tiene permiso UPDATE ni DELETE sobre ella. Las miniaturas de la galería (`GET …/preview`) no se registran una a una para no saturar la bitácora.

## 7.7 Verificación (07/11/2026)

**Pruebas automatizadas:**
- `tests/test_images_unit.py`: 17 pruebas. Formatos, archivos inválidos (vacío, texto disfrazado, extensión que no coincide, truncado), límites, hash, GeoTIFF con CRS y no-dato, reescalado de vistas previas, metadatos, grupos, fuga, particiones reproducibles y estadística.
- `tests/test_images_api.py`: 9 pruebas. RBAC, carga, rechazo de duplicados, archivos en disco y no en la base, historial, validación, partición, activación, exportaciones y bitácora íntegra.
- La suite rápida completa (`pytest -m "not lento"`) pasa con 83 pruebas. Las 17 pruebas `lento` y las de interfaz (`test_frontend.py`, que requieren el usuario de pruebas de UI, hoy desactivado) no se ejecutaron.

**Verificación en el navegador:**
- **Base principal, como invitado:** estado vacío informativo, formatos habilitados y carga oculta por rol.
- **Base de prueba, con los datos de las pruebas:** galería con miniaturas (incluido un GeoTIFF multibanda con estiramiento), detalle, tablas, figuras e histogramas separados por perfil, sin errores.
- **No verificado en el navegador:** la carga de archivos desde la interfaz, porque exige una cuenta con permiso de carga. El mismo flujo está cubierto por la API y sus pruebas.

## 7.8 Limitaciones y siguiente fase

- No hay descarga automática desde APIs públicas ni scraping. Las imágenes las aporta el usuario, que declara la fuente y la licencia.
- No se entrenan clasificadores de imágenes ni se calculan índices espectrales.
- La redundancia aproximada es O(n²) y se omite con más de 3000 imágenes.
- La cobertura geográfica no reproyecta entre CRS.
- JPEG 2000 está habilitado, pero falta una prueba con un archivo JP2 real.
- La validación depende de los metadatos declarados: no se inspecciona el contenido semántico de las imágenes.

**Fase 2 sugerida:**
- Conectores verificados para fuentes con API documentada (por ejemplo, catálogos STAC de Sentinel-2).
- Índices espectrales con metadatos de bandas y calibración.
- Reproyección con PyProj.
- Etiquetado asistido con trazabilidad del anotador.
- Integración de los grupos validados con los experimentos de modelado.
