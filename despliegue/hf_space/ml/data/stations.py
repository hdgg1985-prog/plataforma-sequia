"""Catálogo de puntos de observación en la región La Libertad (Perú).

Las coordenadas son aproximadas a la capital de cada distrito/provincia y se usan
para consultar celdas de grilla de NASA POWER (≈0,5°). NO son estaciones de
SENAMHI: cuando se disponga de series de estaciones, se cargan con el importador
``ml.data.senamhi`` usando el mismo esquema canónico.
"""
from __future__ import annotations

STATIONS: list[dict] = [
    {"code": "TRU", "name": "Trujillo", "basin": "Moche", "province": "Trujillo",
     "latitude": -8.11, "longitude": -79.03, "elevation_m": 34, "region_type": "costa"},
    {"code": "VIR", "name": "Virú", "basin": "Virú", "province": "Virú",
     "latitude": -8.41, "longitude": -78.75, "elevation_m": 70, "region_type": "costa"},
    {"code": "CHE", "name": "Chepén", "basin": "Jequetepeque", "province": "Chepén",
     "latitude": -7.22, "longitude": -79.43, "elevation_m": 130, "region_type": "costa"},
    {"code": "ASC", "name": "Ascope", "basin": "Chicama", "province": "Ascope",
     "latitude": -7.70, "longitude": -79.20, "elevation_m": 150, "region_type": "costa"},
    {"code": "CAS", "name": "Cascas", "basin": "Chicama", "province": "Gran Chimú",
     "latitude": -7.48, "longitude": -78.82, "elevation_m": 1270, "region_type": "sierra"},
    {"code": "OTU", "name": "Otuzco", "basin": "Moche", "province": "Otuzco",
     "latitude": -7.90, "longitude": -78.57, "elevation_m": 2640, "region_type": "sierra"},
    {"code": "HUA", "name": "Huamachuco", "basin": "Crisnejas (Marañón)", "province": "Sánchez Carrión",
     "latitude": -7.81, "longitude": -78.05, "elevation_m": 3180, "region_type": "sierra"},
    {"code": "SCH", "name": "Santiago de Chuco", "basin": "Santa (Tablachaca)", "province": "Santiago de Chuco",
     "latitude": -8.14, "longitude": -78.17, "elevation_m": 3115, "region_type": "sierra"},
    {"code": "TAY", "name": "Tayabamba", "basin": "Marañón", "province": "Pataz",
     "latitude": -8.28, "longitude": -77.30, "elevation_m": 3300, "region_type": "sierra"},
    {"code": "BOL", "name": "Bolívar", "basin": "Marañón", "province": "Bolívar",
     "latitude": -7.15, "longitude": -77.70, "elevation_m": 3100, "region_type": "sierra"},
]

STATION_BY_CODE = {s["code"]: s for s in STATIONS}
