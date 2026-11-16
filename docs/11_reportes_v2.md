# 11. Reportes v2 (Fase 5)

Menú **Reportes → «Ejecuciones anidadas 5×3 (v2)»**. Los reportes generales v1 (operacional, gestión, científico y auditoría) se conservan.

## 11.1 Tipos

Los tres tipos se derivan de **los mismos resultados guardados**: el `results.json` de la Fase 2 y su evaluación de la Fase 3. Solo cambian la selección y el orden de las secciones; nunca se reentrena ni se alteran métricas.

| Tipo | Secciones |
|---|---|
| Operacional | Dataset y procedencia · calidad y completitud · último observado y pronosticado por estación con su serie · indicadores de vigilancia (puntaje ≥ umbral registrado) · incertidumbre (no disponible) · limitaciones |
| Gestión | Dataset y cobertura · métricas por modelo y pliegue con su resumen · comparación con persistencia y climatología · calidad · limitaciones y necesidades de datos |
| Técnico/científico | Propósito · dataset · validación 5×3 con diagrama · calidad · métricas por pliegue y resumen · desempeño por estación · referencias · curvas, matrices y errores · pruebas estadísticas · hiperparámetros · interpretabilidad · incertidumbre · versiones · limitaciones |

**Secciones sin datos:** se marcan como **«No disponible»** con su motivo, por ejemplo intervalos no almacenados o ausencia de umbrales de alerta en regresión. Los valores no calculables aparecen como «no evaluable»; nunca como un número supuesto.

**Filtros de estación y periodo:** solo afectan a las tablas y figuras descriptivas (observado frente a pronosticado e indicadores). Las métricas comparativas usan siempre la población completa.

## 11.2 Tablas

Cada tabla incluye:
- título y qué representa;
- unidad de análisis y unidades;
- alcance (periodo, dataset y filtros) y número de registros;
- definiciones;
- **Resultado / Interpretación / Límite**;
- fuente y fecha.

**Excel:**
- una hoja por tabla, con título, fecha, fuente, dataset, SHA-256, run_id y nota interpretativa;
- encabezado congelado, autofiltro, formato numérico `0.0000` y valores numéricos editables;
- protección contra inyección de fórmulas: el texto que empieza con `= + - @`, tabulador o retorno de carro se prefija con `'`.

## 11.3 Figuras a 600 ppp efectivos

- Se renderizan con Kaleido a **6,5 pulgadas × 600 ppp = 3900 px de ancho**, conservando la proporción, y la densidad de 600 ppp se incrusta en el PNG.
- La verificación (`png_info`) se guarda en los parámetros del reporte. Ejemplo: 3900 × 2184 px a 600 ppp.
- En PDF y Word se insertan a 6,5 pulgadas, así que conservan los 600 ppp sin ampliar.
- En Excel se incrustan a la misma resolución; Excel puede reescalarlas en pantalla.
- El SVG (`figure_svg`) es un complemento vectorial y **no tiene DPI intrínseco**.
- No se grafican ROC/PR de pliegues con una sola clase: se informan.

## 11.4 Formatos

- **PDF:**
  - Encabezado con tipo, fecha, responsable, procedencia, dataset, SHA-256, run_id, filtros y versión.
  - Resumen ejecutivo, advertencias, índice y secciones numeradas.
  - Las tablas repiten el encabezado en cada página y las anchas se **dividen por columnas** (manteniendo la primera) en lugar de reducir la letra.
  - Pie con número de página, procedencia y aviso «no es alerta oficial».
  - Se puede elegir A4 o Carta y orientación vertical u horizontal. El run_id y la huella del dataset van también en los metadatos del archivo.
- **Word:**
  - Estilos de título y «Caption»; tablas editables con la fila de encabezado repetida.
  - Figuras con caption y texto separado, títulos que no quedan huérfanos al final de la página.
  - Encabezado con el nombre y la procedencia; pie con el campo de página.
  - Metadatos: run_id y SHA-256.
- **Excel:**
  - Hojas de Resumen, una por tabla, Figuras (incrustadas con sus captions), Metadatos y metodología, y «Fuentes, límites, advertencias».

## 11.5 API, caché, auditoría y permisos

- **Endpoints:** `POST /api/v1/reports/v2/preview` (índice, advertencias, no disponibles, estaciones y periodo) y `POST /api/v1/reports/v2` (generación).
  - Antes de generar se valida que la ejecución esté finalizada, que tenga resultados, que el SHA-256 coincida entre resultados y registro, que las estaciones existan y que el periodo sea válido.
- **Caché:** la clave combina SHA-256, run_id, tipo, filtros, formato y versión de plantilla. Si se repite exactamente la misma combinación, se reutiliza el archivo.
- **Archivos:**
  - Cada generación produce un nombre único `{tipo}_{run8}_{fecha}_{uuid6}.{fmt}`.
  - Se escriben con modo `xb`, así que nunca sobrescriben.
  - El documento se genera en memoria: si falla, no queda ningún archivo ni registro.
- **Auditoría:** `generar_reporte_v2` registra run_id, tipo, formato, filtros y SHA-256; el error se registra sin trazas. La descarga se audita con el endpoint existente.
- **Permisos:**
  - Generar: `reportes:crear` + `anidado:ver`.
  - Reporte técnico: además `modelos:ver`.
  - Vista previa: `reportes:ver` + `anidado:ver`.

## 11.6 Verificación (07/11/2026)

- `tests/test_reports_v2.py`: 7 pruebas que cubren las obligatorias 1 a 14:
  - apertura e integridad de los tres formatos; tablas editables, captions, fuentes, advertencias y figuras en los tres;
  - PNG de 3900 px a 600 ppp y SVG;
  - no disponible / no evaluable; procedencia sintética frente a importada;
  - inyección de fórmulas;
  - filtros y run_id en los metadatos;
  - generación sin internet (conexiones externas bloqueadas);
  - permisos, nombres únicos, caché, no sobrescritura y limpieza tras un error simulado.
- Tiempos de generación medidos para el reporte técnico (1 modelo): PDF 4 s, Word 1 s, Excel 23 s (incluye renderizar las figuras a 600 ppp por primera vez).

## 11.7 Limitaciones

- Solo hay ejecuciones con datos **sintéticos**, en la base de prueba: los reportes actuales son demostrativos.
- No hay intervalos de incertidumbre ni umbrales de alerta para regresión: esas secciones aparecen como «No disponible».
- Los reportes v2 cubren ejecuciones anidadas. Los experimentos holdout y la auditoría siguen en la v1, que mantiene figuras a 300 ppp.
