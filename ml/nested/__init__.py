"""Entrenamiento con validación cruzada anidada temporal estricta (5 externos × 3 internos).

Objetivo de generalización: periodos FUTUROS de estaciones ya observadas. Las fronteras
entrenamiento/validación se definen por fecha común a todas las estaciones y se purgan por el
horizonte (una fila sólo entrena si su fecha objetivo es anterior al inicio de la validación).
"""
