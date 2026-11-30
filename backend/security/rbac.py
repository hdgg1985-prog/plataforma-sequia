"""Catálogo de permisos (módulo:acción) y matriz inicial de roles (RBAC).

La matriz sólo se usa para la carga inicial: después los permisos se administran
desde la interfaz/API (tablas ``roles``, ``permissions`` y ``role_permissions``),
sin modificar el código fuente.
"""
from __future__ import annotations

MODULES = {
    "usuarios": "Usuarios y perfiles", "roles": "Roles y permisos", "auditoria": "Bitácora y auditoría",
    "datos": "Gestión de datos", "eda": "Análisis exploratorio", "modelos": "Entrenamiento y modelos",
    "prediccion": "Predicción e inferencia", "dashboard": "Dashboard", "reportes": "Reportes",
    "admin": "Administración del sistema", "monitoreo": "Monitoreo y MLOps",
    "imagenes": "Datos e imágenes",
    "anidado": "Entrenamiento anidado 5×3",
    "protocolo": "Protocolo de entrenamiento 70/15/15",
}
ACTIONS = {"ver": "Consultar", "crear": "Crear/importar", "editar": "Modificar", "eliminar": "Eliminar",
           "ejecutar": "Ejecutar procesos", "exportar": "Exportar/descargar"}

ALL = [f"{m}:{a}" for m in MODULES for a in ACTIONS]


def _mod(module: str, actions: str = "ver,crear,editar,eliminar,ejecutar,exportar") -> list[str]:
    return [f"{module}:{a}" for a in actions.split(",")]


ROLES: dict[str, dict] = {
    "superadmin": {"name": "Superadministrador", "description": "Control total del sistema", "perms": ALL},
    "administrador": {"name": "Administrador", "description": "Administra usuarios, datos y configuración",
                      "perms": [p for p in ALL if p not in ("roles:editar", "roles:eliminar")]},
    "cientifico_datos": {"name": "Científico de datos", "description": "Gestiona datos, entrena y despliega modelos",
                         "perms": _mod("datos") + _mod("eda") + _mod("modelos") + _mod("prediccion")
                         + _mod("monitoreo") + _mod("reportes", "ver,crear,exportar") + ["dashboard:ver", "dashboard:exportar"]
                         + _mod("imagenes") + _mod("anidado") + _mod("protocolo", "ver,ejecutar,exportar")},
    "analista": {"name": "Analista", "description": "Analiza datos, consulta modelos y genera reportes",
                 "perms": ["datos:ver", "datos:exportar", "eda:ver", "eda:exportar", "modelos:ver",
                           "prediccion:ver", "prediccion:ejecutar", "prediccion:exportar", "dashboard:ver",
                           "dashboard:exportar", "reportes:ver", "reportes:crear", "reportes:exportar", "monitoreo:ver",
                           "imagenes:ver", "imagenes:exportar",
                           "anidado:ver", "anidado:crear", "anidado:ejecutar", "anidado:exportar",
                           "protocolo:ver", "protocolo:exportar"]},
    "operador": {"name": "Operador", "description": "Carga datos operativos y ejecuta predicciones",
                 "perms": ["datos:ver", "datos:crear", "prediccion:ver", "prediccion:ejecutar", "prediccion:exportar",
                           "dashboard:ver", "reportes:ver", "reportes:crear", "monitoreo:ver",
                           "imagenes:ver", "imagenes:crear"]},
    "auditor": {"name": "Auditor", "description": "Revisa la bitácora y los accesos",
                "perms": ["auditoria:ver", "auditoria:exportar", "usuarios:ver", "roles:ver", "dashboard:ver",
                          "reportes:ver", "reportes:crear", "reportes:exportar", "modelos:ver", "monitoreo:ver",
                          "imagenes:ver", "anidado:ver", "protocolo:ver"]},
    "consulta": {"name": "Usuario de consulta", "description": "Consulta dashboard, pronósticos y reportes",
                 "perms": ["dashboard:ver", "prediccion:ver", "reportes:ver"]},
}

# Tipos de reporte que puede generar cada permiso adicional (restricción por operación)
REPORT_TYPE_PERMISSION = {"operacional": "reportes:crear", "gestion": "reportes:crear",
                          "cientifico": "modelos:ver", "auditoria": "auditoria:ver"}
