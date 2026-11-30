"""Aplicación FastAPI: API REST v1, middleware de correlación/auditoría y manejo de errores."""
from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import text

from backend.api import auth, data, images, inference, ml, nested, protocolo, reports_v2, system, users, vision, water
from backend.audit import service as audit
from backend.core.config import get_settings
from backend.core.database import get_engine

settings = get_settings()
logging.basicConfig(level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("api")

class SafeJSONResponse(JSONResponse):
    """Convierte NaN/±Inf (no válidos en JSON) en null antes de serializar."""

    def render(self, content) -> bytes:
        import json
        import math

        def clean(o):
            if isinstance(o, float):
                return None if (math.isnan(o) or math.isinf(o)) else o
            if isinstance(o, dict):
                return {k: clean(v) for k, v in o.items()}
            if isinstance(o, (list, tuple)):
                return [clean(v) for v in o]
            return o

        return json.dumps(clean(content), ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")


@asynccontextmanager
async def lifespan(_app):
    try:
        from backend.services.mlops import recover_orphans
        n = recover_orphans()
        if n:
            log.warning("%d experimento(s) huérfano(s) marcados como ERROR al iniciar", n)
    except Exception:  # noqa: BLE001 – la API debe iniciar aunque la BD aún no esté migrada
        log.exception("No se pudo ejecutar la recuperación de procesos huérfanos")
    try:
        from backend.services import nested as nested_svc
        if nested_svc.recover():
            log.warning("Ejecuciones anidadas huérfanas marcadas como fallidas al iniciar")
    except Exception:  # noqa: BLE001
        log.exception("No se pudo recuperar ejecuciones anidadas")
    try:
        from backend.services import protocolo as protocolo_svc
        if protocolo_svc.recover():
            log.warning("Ejecuciones del protocolo 70/15/15 huérfanas marcadas como fallidas al iniciar")
    except Exception:  # noqa: BLE001
        log.exception("No se pudo recuperar ejecuciones del protocolo")
    import threading
    from backend.api.system import warm_dashboard_cache
    threading.Thread(target=warm_dashboard_cache, name="precalculo-dashboard", daemon=True).start()
    yield
    try:
        from backend.services import nested as nested_svc
        nested_svc.shutdown()            # sin subprocesos huérfanos al apagar
    except Exception:  # noqa: BLE001
        log.exception("No se pudieron terminar las ejecuciones anidadas")
    try:
        from backend.services import protocolo as protocolo_svc
        protocolo_svc.shutdown()
    except Exception:  # noqa: BLE001
        log.exception("No se pudieron terminar las ejecuciones del protocolo")


app = FastAPI(title=settings.app_name, version=settings.app_version, default_response_class=SafeJSONResponse, lifespan=lifespan,
              description="API REST de la plataforma de pronóstico de sequía (SPI) para cuencas de La Libertad. "
                          "Autenticación Bearer (token de sesión) y autorización RBAC por módulo:acción.",
              docs_url="/docs", redoc_url="/redoc", openapi_url="/openapi.json")
app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["*"], allow_headers=["*"], allow_credentials=False)

PREFIX = "/api/v1"
for r in (auth.router, users.router, data.router, ml.router, system.router, images.router, nested.router, protocolo.router, vision.router, reports_v2.router, inference.router, water.router):
    app.include_router(r, prefix=PREFIX)

MODULE_BY_PATH = {"auth": "auth", "users": "usuarios", "roles": "roles", "permissions": "roles", "audit": "auditoria",
                  "datasets": "datos", "stations": "datos", "data-dictionary": "datos", "eda": "eda", "eda-active": "eda",
                  "experiments": "modelos", "models": "modelos", "deployments": "monitoreo", "predictions": "prediccion",
                  "predictions-export": "prediccion", "monitoring": "monitoreo", "dashboard": "dashboard", "reports": "reportes",
                  "admin": "admin", "notifications": "admin", "jobs": "admin", "health": "sistema", "images": "imagenes", "nested": "anidado", "protocolo": "protocolo", "vision": "imagenes", "inference": "prediccion",
                  "water": "disponibilidad"}


@app.middleware("http")
async def correlation_and_audit(request: Request, call_next):
    """Asigna un identificador de correlación y registra en la bitácora la entrada y salida
    de cada operación de la API (sin cuerpos: sólo ruta, parámetros y estado)."""
    cid = request.headers.get("X-Correlation-ID") or uuid.uuid4().hex
    request.state.correlation_id = cid
    t0 = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:  # noqa: BLE001
        log.exception("Error no controlado")
        response = JSONResponse({"detail": "Error interno del servidor", "correlation_id": cid}, status_code=500)
    dur = (time.perf_counter() - t0) * 1000
    response.headers["X-Correlation-ID"] = cid
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    path = request.url.path
    if path.startswith(PREFIX) and not path.endswith("/health"):
        seg = path[len(PREFIX):].strip("/").split("/")[0]
        principal = getattr(request.state, "principal", None)
        # El login/logout se audita explícitamente con más detalle
        # Las miniaturas de la galería (lecturas repetitivas) no se registran una a una para no saturar la bitácora
        thumb = seg == "images" and request.method == "GET" and path.endswith("/preview")
        # El sondeo de progreso de ejecuciones anidadas (cada 2 s) tampoco se registra petición por petición:
        # inicio, cancelación, fin y fallo se auditan explícitamente
        thumb = thumb or (seg == "nested" and request.method == "GET" and "/runs/" in path and not path.endswith(".xlsx"))
        if not (seg == "auth" and path.rsplit("/", 1)[-1] in ("login", "logout")) and not thumb:
            try:
                audit.record(module=MODULE_BY_PATH.get(seg, seg)[:40], operation=f"{request.method} {path}"[:120],
                             status="EXITO" if response.status_code < 400 else "ERROR",
                             user=principal.user if principal else None,
                             session_id=str(principal.session.id) if principal else None,
                             input_summary={"query": dict(request.query_params)},
                             output_summary={"http": response.status_code}, correlation_id=cid,
                             ip=request.client.host if request.client else None, duration_ms=round(dur, 1))
            except Exception:  # noqa: BLE001 – la auditoría nunca debe romper la respuesta
                log.exception("No se pudo registrar el evento de auditoría")
    return response


@app.exception_handler(HTTPException)
async def http_error(request: Request, exc: HTTPException):
    return JSONResponse({"detail": exc.detail, "correlation_id": getattr(request.state, "correlation_id", None)},
                        status_code=exc.status_code, headers=getattr(exc, "headers", None))


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    errors = [{"campo": ".".join(str(x) for x in e["loc"][1:]), "mensaje": e["msg"]} for e in exc.errors()]
    return JSONResponse({"detail": {"mensaje": "Datos de entrada inválidos", "errores": errors},
                         "correlation_id": getattr(request.state, "correlation_id", None)}, status_code=422)


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception):
    log.exception("Excepción no controlada")
    return JSONResponse({"detail": "Error interno del servidor", "correlation_id": getattr(request.state, "correlation_id", None)},
                        status_code=500)


@app.get(f"{PREFIX}/health", tags=["Sistema"])
def health():
    try:
        with get_engine().connect() as c:
            c.execute(text("select 1"))
        db = "operativa"
    except Exception:  # noqa: BLE001
        db = "no disponible"
    return {"estado": "ok" if db == "operativa" else "degradado", "base_datos": db, "version": settings.app_version}
