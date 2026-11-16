# 10. Explicabilidad de imágenes (Fase 4)

Menú **Datos → Explicabilidad de imágenes** (`frontend/views/explicabilidad_imagenes.py`).

## 10.1 Puerta de compatibilidad (resultado de la inspección, 07/11/2026)

| Elemento | Hallazgo |
|---|---|
| Modelos de visión (CNN, ViT) | **Ninguno** entrenado ni registrado; no hay checkpoints `.pt`, `.pth`, `.onnx`, `.h5` ni `.safetensors` |
| Modelos existentes | 40 modelos **tabulares** (RF, XGBoost, SVM, regresión logística, stacking, votación, Ridge, LightGBM) sobre variables hidrometeorológicas |
| Imágenes etiquetadas o máscaras | No hay en la base principal |
| PyTorch | No estaba instalado; se instaló como rama **opcional** (`requirements-vision.txt`, torch 2.15.0+cpu, sin GPU) |

En consecuencia:
- El módulo está **PENDIENTE** en la base principal: no se generan mapas para los modelos tabulares ni mapas simulados.
- La página muestra el requisito que falta y una tabla de compatibilidad. Los métodos válidos para los modelos tabulares son coeficientes, importancia por permutación o SHAP, disponibles en el menú Evaluación.
- La maquinaria de Grad-CAM++, atención y máscaras está implementada y **verificada con modelos pequeños deterministas en las pruebas**, que no son resultados científicos. Se activa solo cuando un administrador registra un checkpoint firmado.

## 10.2 Implementación (`ml/vision/`)

- **Compatibilidad (`compat.py`):** las capacidades se verifican sobre el objeto del modelo, no por su nombre.
  - Grad-CAM++ requiere un `nn.Module` con capas `Conv2d` y parámetros con gradiente.
  - Los mapas de atención requieren módulos `nn.MultiheadAttention`.
  - Cualquier otro objeto, como un modelo de sklearn, XGBoost o LightGBM, se rechaza con su motivo.
- **Grad-CAM++ (`explain.gradcampp`):**
  - Usa ganchos de activación y gradiente sobre la capa elegida y el logit de la clase objetivo, con la fórmula de Chattopadhay et al. (2018).
  - El mapa se normaliza a [0, 1] por imagen y se reescala de forma bilineal al tamaño de entrada. El overlay se reescala al tamaño original, porque la transformación registrada es un redimensionado directo sin recorte.
  - Estados «No evaluable»: capa inexistente, salida no espacial, capa sin gradientes, gradientes nulos, valores no finitos, mapa vacío y clase fuera de rango. También se avisa si el mapa está saturado.
- **Atención (`explain.capture_attention`, `attention_maps`):**
  - Captura los **pesos reales** de cada `nn.MultiheadAttention` llamándolo con `need_weights=True, average_attn_weights=False`.
  - Desactiva la ruta rápida de PyTorch durante la captura; el cálculo es el mismo y la salida no cambia, como verifica una prueba.
  - Ofrece la atención del token CLS hacia los parches, por cabeza o promediada, y el *attention rollout* de Abnar y Zuidema (2020): residual 0,5, filas renormalizadas y producto en orden de capas.
  - La correspondencia token→parche se hace sin interpolación: cada token cubre exactamente su bloque `patch×patch`.
  - Las arquitecturas por ventanas (tipo Swin) no están soportadas.
- **Máscaras (`masks.py`):**
  - Hay tres tipos que no se intercambian: **referencia** (ground truth), **predicha** (segmentación) y **explicación**. La de explicación se deriva de un mapa, siempre con su umbral de visualización y rotulada «DERIVADA».
  - Dice, IoU, precisión, recall y soporte por clase se calculan solo con una referencia válida y alineada.
  - Si se compara una máscara de explicación, se rotula como localización, que no mide fidelidad ni causalidad.
  - Las máscaras categóricas se exportan en PNG sin interpolación (vecino más cercano).
- **Checkpoints (`models.py`, `cli.py`):**
  - Las arquitecturas se definen en código (`tiny_cnn`, `tiny_vit`).
  - El administrador registra un checkpoint en el servidor con `python -m ml.vision.cli register …`, que copia el archivo al almacén de confianza, lo valida con `torch.load(weights_only=True)`, lo firma con HMAC y guarda su SHA-256.
  - Al cargarlo se verifican el SHA-256 y la firma. El navegador nunca suministra rutas ni archivos de modelo.
- **Reproducibilidad (`service.py`):**
  - `explicacion_id` es el SHA-256 de: imagen, checkpoint, método, clase, capa, transformación y parámetros. La misma entrada produce el mismo identificador y la caché se reutiliza; si cambia cualquiera de esos elementos, se recalcula.
  - Los derivados (`heatmap.png`, `overlay.png`, `mapa.npy`, `meta.json` con hashes) se guardan en `artifacts/vision/explicaciones/<id>/`. La imagen original no se modifica.
  - Retención: los derivados se pueden regenerar y borrar; se recomienda conservarlos 1 año.

## 10.3 API y RBAC (`/api/v1/vision`)

| Endpoint | Permiso | Descripción |
|---|---|---|
| `GET /status`, `/models` | `imagenes:ver` | Estado del módulo, PyTorch, modelos de visión y sus capacidades, modelos tabulares (sin CAM ni atención) |
| `POST /explain` | `imagenes:ejecutar` | Calcula o reutiliza una explicación; rechaza capas o métodos incompatibles |
| `GET /explanations`, `/explanations/{id}/{heatmap\|overlay}.png` | `imagenes:ver` / `imagenes:exportar` | Consulta y descarga, con nombres de archivo restringidos |
| `POST /masks/{uid}` | `imagenes:editar` | Máscara de referencia en PNG de un canal, alineada con la imagen, con fuente y licencia |
| `GET /masks/{uid}/metrics` | `imagenes:ver` | Localización de la máscara de explicación frente a la referencia |

La bitácora registra las explicaciones (imagen, modelo, método y estado) y las descargas, sin el contenido de las imágenes ni secretos. La tabla `vision_models` solo la escribe la CLI del servidor; para la aplicación es de solo lectura.

## 10.4 Verificación

- **`tests/test_vision.py` (8 pruebas):**
  - compatibilidad: el modelo tabular queda sin CAM ni atención;
  - dimensiones de activaciones y gradientes, mapa finito y alineado, dependencia de la clase objetivo;
  - capas sin gradiente → «No evaluable»;
  - pesos de atención iguales a los del módulo real y salida inalterada;
  - geometría parche→mapa;
  - tipos y métricas de máscaras y exportación categórica sin interpolación;
  - identificador reproducible e invalidación de caché;
  - captions;
  - checkpoints firmados.
- **`tests/test_vision_api.py` (2 pruebas):** puerta de compatibilidad, RBAC, explicación con un modelo **de prueba sin entrenar rotulado como sintético** (solo en la base de prueba), caché, descarga alineada, máscaras alineadas o no, métricas de localización y bitácora sin contenido de imagen.

## 10.5 Limitaciones y requisitos para utilidad real

- **Sin modelo de visión real no hay explicaciones reales.** Para usar el módulo en cuencas de La Libertad se necesita:
  1. un dataset de imágenes públicas con **etiquetas de referencia** de una fuente independiente (por ejemplo, cobertura de agua o estado de embalses o cauces, validado con la ANA);
  2. un modelo CNN o ViT **entrenado y validado** con particiones por grupo sin fuga (Fase 1);
  3. su registro firmado;
  4. si se quiere evaluar localización, máscaras de referencia alineadas.
- Los mapas no prueban causalidad, no validan la precisión del modelo y no miden precipitación, caudal ni disponibilidad hídrica.
- **No implementado en esta fase:**
  - sanity checks por aleatorización de pesos o etiquetas, pruebas de estabilidad y de borrado/inserción, comentarios del analista;
  - overlays georreferenciados;
  - modelos de segmentación (máscara predicha);
  - exportación de las explicaciones a PDF/DOCX.
