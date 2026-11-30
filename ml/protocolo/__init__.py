"""Protocolo de entrenamiento, optimización, validación y evaluación de modelos de IA para el pronóstico del SPI-3.

Módulos:
    datos           carga y validación de CSV/Excel
    particion       partición cronológica 70/15/15 con purga
    validacion      validación cruzada de ventana expansiva con brecha
    modelos         RF, XGBoost, SVR-RBF, apilamiento temporal y votación ponderada
    espacios        parámetros iniciales y espacios de búsqueda
    optimizacion    búsqueda TPE con Optuna y poda por mediana
    metricas        métricas de regresión, de sequía y referencias
    estadistica     bootstrap por bloques, Diebold-Mariano, Holm, Friedman, deriva
    explicabilidad  valores SHAP
    registro        configuración, versiones y huellas SHA-256
    flujo           orquestación del protocolo completo
"""
__version__ = "1.0.0"
