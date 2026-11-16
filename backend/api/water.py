"""Disponibilidad hídrica superficial observada (caudal de los ríos frente a lo normal).

Usa caudales de ANA descargados con la cuenta del usuario: NO se muestran al invitado (enlace público) ni se exportan."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from backend.core.config import get_settings
from backend.core.database import get_db
from backend.security.deps import Principal, require

router = APIRouter(tags=["Disponibilidad hídrica"])
_cache: dict[tuple, dict] = {}

NOTA_PRONOSTICO = ("Pronóstico de caudal: en evaluación. A 1 mes reduce el error frente a la climatología entre 10 % y 34 % "
                   "según el río, pero ningún río ni horizonte superó a la climatología y a la persistencia con la prueba "
                   "estadística exigida (Diebold–Mariano + Holm), por eso no se ofrece como pronóstico operativo.")


@router.get("/water/status")
def water_status(p: Principal = Depends(require("dashboard:ver")), db: Session = Depends(get_db)):
    if p.user.username == get_settings().guest_username:
        raise HTTPException(403, "Datos de caudal de ANA: no disponibles en el acceso de invitado")
    from ml.data.cuencas import observed_flow, water_status as status
    try:
        q, h = observed_flow(db)
    except ValueError as e:
        raise HTTPException(404, str(e)) from e
    import pandas as pd
    key = (h.id, h.sha256, pd.Timestamp.today().strftime("%Y-%m"))
    if key not in _cache:
        _cache.clear()
        _cache[key] = status(q)
    return {**_cache[key], "fuente": h.name, "organizacion": h.organization,
            "advertencia": "Caudales observados de ANA descargados por el usuario: uso interno, no publicar.",
            "alcance": ("Disponibilidad hídrica SUPERFICIAL (oferta del río en la estación de aforo). No incluye almacenamiento "
                        "en reservorios, aguas subterráneas ni demanda."), "pronostico": NOTA_PRONOSTICO}
