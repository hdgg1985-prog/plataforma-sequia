"""Usuarios, roles, permisos y bitácora."""
from __future__ import annotations

import io
from datetime import datetime, timezone

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from sqlalchemy import func, or_, select, text
from sqlalchemy.orm import Session

from backend.api.auth import user_out
from backend.audit import service as audit
from backend.core.config import get_settings
from backend.core.database import get_db
from backend.models.entities import AuditLog, Permission, Role, User, UserSession
from backend.schemas.schemas import RoleIn, RolePermsIn, UserCreate, UserUpdate
from backend.security.deps import Principal, require
from backend.security.passwords import generate_password, hash_password, policy_errors

router = APIRouter(tags=["Usuarios, roles y auditoría"])


def _cid(r: Request):
    return getattr(r.state, "correlation_id", None)


def _roles(db: Session, codes: list[str], actor: Principal) -> list[Role]:
    roles = db.execute(select(Role).where(Role.code.in_(codes))).scalars().all()
    if len(roles) != len(set(codes)):
        raise HTTPException(422, "Rol inexistente en la lista")
    if "superadmin" in codes and "superadmin" not in actor.role_codes:
        raise HTTPException(403, "Sólo un superadministrador puede asignar el rol superadmin")
    return list(roles)


@router.get("/users")
def list_users(p: Principal = Depends(require("usuarios:ver")), db: Session = Depends(get_db)):
    return [user_out(u) for u in db.execute(select(User).order_by(User.id)).scalars()]


@router.post("/users", status_code=201)
def create_user(body: UserCreate, request: Request, p: Principal = Depends(require("usuarios:crear")), db: Session = Depends(get_db)):
    errs = policy_errors(body.password, body.username)
    if errs:
        raise HTTPException(422, {"mensaje": "La contraseña no cumple la política", "errores": errs})
    if db.execute(select(User).where(or_(User.username == body.username, User.email == body.email))).scalar():
        raise HTTPException(409, "Usuario o correo ya registrado")
    u = User(username=body.username, email=body.email, full_name=body.full_name, password_hash=hash_password(body.password),
             must_change_password=True, roles=_roles(db, body.roles, p))
    db.add(u)
    db.commit()
    audit.record(module="usuarios", operation="crear_usuario", user=p.user, correlation_id=_cid(request),
                 input_summary=body.model_dump(exclude={"password"}), output_summary={"id": u.id})
    return user_out(u)


@router.put("/users/{user_id}")
def update_user(user_id: int, body: UserUpdate, request: Request, p: Principal = Depends(require("usuarios:editar")),
                db: Session = Depends(get_db)):
    u = db.get(User, user_id)
    if u is None:
        raise HTTPException(404, "Usuario no encontrado")
    if "superadmin" in [r.code for r in u.roles] and "superadmin" not in p.role_codes:
        raise HTTPException(403, "No puede modificar a un superadministrador")
    before = user_out(u)
    data = body.model_dump(exclude_none=True)
    if "roles" in data:
        u.roles = _roles(db, data.pop("roles"), p)
    if data.get("is_active") is False and u.id == p.user.id:
        raise HTTPException(400, "No puede desactivarse a sí mismo")
    for k, v in data.items():
        setattr(u, k, v)
    if body.is_active is False:
        for s in db.execute(select(UserSession).where(UserSession.user_id == u.id, UserSession.revoked_at.is_(None))).scalars():
            s.revoked_at = datetime.now(timezone.utc)
    db.commit()
    audit.record(module="usuarios", operation="editar_usuario", user=p.user, correlation_id=_cid(request),
                 input_summary={"id": user_id, **body.model_dump(exclude_none=True)},
                 output_summary={"antes": {"roles": before["roles"], "activo": before["is_active"]}, "despues": {"roles": [r.code for r in u.roles], "activo": u.is_active}})
    return user_out(u)


@router.post("/users/{user_id}/reset-password")
def admin_reset(user_id: int, request: Request, p: Principal = Depends(require("usuarios:editar")), db: Session = Depends(get_db)):
    u = db.get(User, user_id)
    if u is None:
        raise HTTPException(404, "Usuario no encontrado")
    pwd = generate_password()
    u.password_hash, u.must_change_password, u.failed_attempts, u.locked_until = hash_password(pwd), True, 0, None
    db.commit()
    audit.record(module="usuarios", operation="restablecer_contrasena_admin", user=p.user, correlation_id=_cid(request),
                 input_summary={"id": user_id})
    return {"contrasena_temporal": pwd, "mensaje": "Entregue la contraseña temporal por un canal seguro; se exigirá cambiarla"}


@router.delete("/users/{user_id}")
def deactivate(user_id: int, request: Request, p: Principal = Depends(require("usuarios:eliminar")), db: Session = Depends(get_db)):
    """Baja lógica: se conserva el usuario por trazabilidad de auditoría."""
    return update_user(user_id, UserUpdate(is_active=False), request, p, db)


@router.get("/roles")
def list_roles(p: Principal = Depends(require("roles:ver")), db: Session = Depends(get_db)):
    return [{"id": r.id, "code": r.code, "name": r.name, "description": r.description, "is_system": r.is_system,
             "permissions": sorted(x.code for x in r.permissions)} for r in db.execute(select(Role).order_by(Role.id)).scalars()]


@router.get("/permissions")
def list_permissions(p: Principal = Depends(require("roles:ver")), db: Session = Depends(get_db)):
    return [{"code": x.code, "module": x.module, "action": x.action, "description": x.description}
            for x in db.execute(select(Permission).order_by(Permission.module, Permission.action)).scalars()]


@router.post("/roles", status_code=201)
def create_role(body: RoleIn, request: Request, p: Principal = Depends(require("roles:crear")), db: Session = Depends(get_db)):
    if db.execute(select(Role).where(Role.code == body.code)).scalar():
        raise HTTPException(409, "El rol ya existe")
    perms = db.execute(select(Permission).where(Permission.code.in_(body.permissions))).scalars().all()
    r = Role(code=body.code, name=body.name, description=body.description, permissions=list(perms))
    db.add(r)
    db.commit()
    audit.record(module="roles", operation="crear_rol", user=p.user, correlation_id=_cid(request), input_summary=body.model_dump())
    return {"id": r.id, "code": r.code}


@router.put("/roles/{role_id}/permissions")
def set_permissions(role_id: int, body: RolePermsIn, request: Request, p: Principal = Depends(require("roles:editar")),
                    db: Session = Depends(get_db)):
    r = db.get(Role, role_id)
    if r is None:
        raise HTTPException(404, "Rol no encontrado")
    if r.code == "superadmin":
        raise HTTPException(400, "Los permisos del superadministrador no se modifican")
    perms = db.execute(select(Permission).where(Permission.code.in_(body.permissions))).scalars().all()
    if len(perms) != len(set(body.permissions)):
        raise HTTPException(422, "Permiso inexistente en la lista")
    before = sorted(x.code for x in r.permissions)
    r.permissions = list(perms)
    db.commit()
    audit.record(module="roles", operation="editar_permisos", user=p.user, correlation_id=_cid(request),
                 input_summary={"rol": r.code}, output_summary={"agregados": sorted(set(body.permissions) - set(before)),
                                                                 "retirados": sorted(set(before) - set(body.permissions))})
    return {"code": r.code, "permissions": sorted(body.permissions)}


# ------------------------------------------------------------------ auditoría
def _audit_query(username, module, status, operation, start, end, q):
    stmt = select(AuditLog)
    if username:
        stmt = stmt.where(AuditLog.username == username)
    if module:
        stmt = stmt.where(AuditLog.module == module)
    if status:
        stmt = stmt.where(AuditLog.status == status)
    if operation:
        stmt = stmt.where(AuditLog.operation.ilike(f"%{operation}%"))
    if start:
        stmt = stmt.where(AuditLog.ts >= start)
    if end:
        stmt = stmt.where(AuditLog.ts <= end)
    if q:
        stmt = stmt.where(or_(AuditLog.result.ilike(f"%{q}%"), AuditLog.correlation_id == q, AuditLog.operation.ilike(f"%{q}%")))
    return stmt


def _row(a: AuditLog) -> dict:
    return {"id": a.id, "event_id": str(a.event_id), "ts": a.ts, "username": a.username, "role": a.role, "session_id": a.session_id,
            "module": a.module, "operation": a.operation, "status": a.status, "input": a.input_summary, "output": a.output_summary,
            "result": a.result, "correlation_id": a.correlation_id, "ip": a.ip_address, "duration_ms": a.duration_ms}


@router.get("/audit")
def audit_list(username: str | None = None, module: str | None = None, status: str | None = None, operation: str | None = None,
               start: datetime | None = None, end: datetime | None = None, q: str | None = None,
               page: int = Query(1, ge=1), size: int = Query(50, ge=1, le=500),
               p: Principal = Depends(require("auditoria:ver")), db: Session = Depends(get_db)):
    stmt = _audit_query(username, module, status, operation, start, end, q)
    total = db.execute(select(func.count()).select_from(stmt.subquery())).scalar()
    rows = db.execute(stmt.order_by(AuditLog.id.desc()).offset((page - 1) * size).limit(size)).scalars()
    return {"total": total, "page": page, "items": [_row(a) for a in rows]}


@router.get("/audit/export")
def audit_export(request: Request, username: str | None = None, module: str | None = None, status: str | None = None,
                 start: datetime | None = None, end: datetime | None = None, p: Principal = Depends(require("auditoria:exportar")),
                 db: Session = Depends(get_db)):
    rows = db.execute(_audit_query(username, module, status, None, start, end, None).order_by(AuditLog.id).limit(100000)).scalars()
    df = pd.DataFrame([_row(a) for a in rows])
    if len(df):
        df["ts"] = df["ts"].astype(str)
        df["input"] = df["input"].astype(str)
        df["output"] = df["output"].astype(str)
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        df.to_excel(w, index=False, sheet_name="Bitácora")
        pd.DataFrame({"Campo": ["Fuente", "Generado", "Filtros", "Registros"],
                      "Valor": ["audit_log (PostgreSQL)", datetime.now(timezone.utc).isoformat(), str(dict(request.query_params)), len(df)]}
                     ).to_excel(w, index=False, sheet_name="Metadatos")
    audit.record(module="auditoria", operation="exportar_bitacora", user=p.user, correlation_id=_cid(request),
                 input_summary=dict(request.query_params), output_summary={"registros": len(df)})
    return StreamingResponse(io.BytesIO(buf.getvalue()), media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                             headers={"Content-Disposition": "attachment; filename=bitacora.xlsx"})


@router.get("/audit/verify")
def audit_verify(p: Principal = Depends(require("auditoria:ver")), db: Session = Depends(get_db)):
    return audit.verify_chain(db)


@router.post("/audit/purge")
def audit_purge(request: Request, p: Principal = Depends(require("auditoria:eliminar", "admin:eliminar")), db: Session = Depends(get_db)):
    """Aplica la política de retención mediante una función SECURITY DEFINER (el rol de la
    aplicación no tiene permiso DELETE sobre audit_log)."""
    days = get_settings().audit_retention_days
    n = db.execute(text("SELECT audit_purge(:d)"), {"d": days}).scalar()
    db.commit()
    audit.record(module="auditoria", operation="aplicar_retencion", user=p.user, correlation_id=_cid(request),
                 input_summary={"dias_retencion": days}, output_summary={"eliminados": n})
    return {"eliminados": n, "dias_retencion": days}
