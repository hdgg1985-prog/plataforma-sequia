"""Autenticación, sesiones, perfil y recuperación de contraseña."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.audit import service as audit
from backend.core.config import get_settings
from backend.core.database import get_db
from backend.models.entities import Notification, PasswordResetToken, Profile, User, UserSession
from backend.schemas.schemas import ChangePasswordIn, ForgotIn, LoginIn, ProfileIn, ResetIn
from backend.security.deps import Principal, client_ip, get_principal, hash_token, new_token, permissions_of
from backend.security.passwords import hash_password, needs_rehash, policy_errors, verify_password

router = APIRouter(prefix="/auth", tags=["Autenticación"])
_DUMMY = hash_password("ContraseñaFicticia#2026")  # iguala tiempos cuando el usuario no existe


def user_out(u: User) -> dict:
    return {"id": u.id, "username": u.username, "email": u.email, "full_name": u.full_name, "is_active": u.is_active,
            "must_change_password": u.must_change_password, "roles": [r.code for r in u.roles],
            "role_names": [r.name for r in u.roles], "last_login_at": u.last_login_at,
            "permissions": sorted(permissions_of(u)),
            "profile": None if u.profile is None else {"position": u.profile.position, "institution": u.profile.institution,
                                                        "phone": u.profile.phone, "preferences": u.profile.preferences or {}}}


@router.post("/login")
def login(body: LoginIn, request: Request, db: Session = Depends(get_db)):
    s = get_settings()
    cid = getattr(request.state, "correlation_id", None)
    ip = client_ip(request)
    user = db.execute(select(User).where(User.username == body.username)).scalar()
    now = datetime.now(timezone.utc)
    if _is_guest(user):  # el invitado no tiene contraseña utilizable ni puede bloquearse
        audit.record(module="auth", operation="login", status="ERROR", input_summary={"username": body.username},
                     result="El invitado sólo ingresa por el acceso directo", correlation_id=cid, ip=ip)
        raise HTTPException(401, "Credenciales inválidas")
    if user is None:
        verify_password(body.password, _DUMMY)
        audit.record(module="auth", operation="login", status="ERROR", input_summary={"username": body.username},
                     result="Usuario inexistente", correlation_id=cid, ip=ip)
        raise HTTPException(401, "Credenciales inválidas")
    if user.locked_until and user.locked_until > now:
        audit.record(module="auth", operation="login", status="ERROR", user=user, result="Cuenta bloqueada temporalmente", correlation_id=cid, ip=ip)
        raise HTTPException(423, f"Cuenta bloqueada hasta {user.locked_until:%H:%M} UTC por intentos fallidos")
    if not user.is_active or not verify_password(body.password, user.password_hash):
        user.failed_attempts += 1
        msg = "Credenciales inválidas"
        if user.failed_attempts >= s.max_failed_logins:
            user.locked_until = now + timedelta(minutes=s.lockout_minutes)
            user.failed_attempts = 0
            msg = f"Cuenta bloqueada {s.lockout_minutes} min por {s.max_failed_logins} intentos fallidos"
        db.commit()
        audit.record(module="auth", operation="login", status="ERROR", user=user, result=msg, correlation_id=cid, ip=ip)
        raise HTTPException(401, msg)
    if needs_rehash(user.password_hash):
        user.password_hash = hash_password(body.password)
    token = new_token()
    sess = UserSession(user_id=user.id, token_hash=hash_token(token), expires_at=now + timedelta(minutes=s.session_ttl_minutes),
                       ip_address=ip, user_agent=(request.headers.get("user-agent") or "")[:255])
    user.failed_attempts, user.locked_until, user.last_login_at = 0, None, now
    db.add(sess)
    db.commit()
    audit.record(module="auth", operation="login", user=user, session_id=str(sess.id), correlation_id=cid, ip=ip,
                 output_summary={"sesion": str(sess.id), "expira": sess.expires_at.isoformat()})
    return {"access_token": token, "token_type": "bearer", "expires_at": sess.expires_at, "user": user_out(user)}


def _is_guest(user: User | None) -> bool:
    s = get_settings()
    return user is not None and user.username == s.guest_username


@router.get("/guest")
def guest_status():
    """Indica si el acceso directo como invitado está habilitado (GUEST_ACCESS=1)."""
    return {"habilitado": get_settings().guest_access}


@router.post("/guest")
def guest_login(request: Request, db: Session = Depends(get_db)):
    """Abre una sesión de invitado sin contraseña. Sólo funciona con GUEST_ACCESS=1 y si el usuario
    invitado existe y está activo; sus permisos son los de su rol (por defecto, consulta: sólo lectura).
    No usa contraseña, así que no puede bloquearse por intentos fallidos."""
    s = get_settings()
    if not s.guest_access:
        raise HTTPException(404, "El acceso de invitado no está habilitado")
    user = db.execute(select(User).where(User.username == s.guest_username, User.is_active.is_(True))).scalar()
    if user is None:
        raise HTTPException(404, "El usuario invitado no existe o está desactivado")
    now = datetime.now(timezone.utc)
    ip = client_ip(request)
    token = new_token()
    sess = UserSession(user_id=user.id, token_hash=hash_token(token), expires_at=now + timedelta(minutes=s.session_ttl_minutes),
                       ip_address=ip, user_agent=(request.headers.get("user-agent") or "")[:255])
    user.last_login_at = now
    db.add(sess)
    db.commit()
    audit.record(module="auth", operation="login_invitado", user=user, session_id=str(sess.id),
                 correlation_id=getattr(request.state, "correlation_id", None), ip=ip)
    return {"access_token": token, "token_type": "bearer", "expires_at": sess.expires_at, "user": user_out(user)}


@router.post("/logout")
def logout(request: Request, p: Principal = Depends(get_principal), db: Session = Depends(get_db)):
    sess = db.get(UserSession, p.session.id)
    sess.revoked_at = datetime.now(timezone.utc)
    db.commit()
    audit.record(module="auth", operation="logout", user=p.user, session_id=str(sess.id),
                 correlation_id=getattr(request.state, "correlation_id", None), ip=client_ip(request))
    return {"mensaje": "Sesión cerrada"}


@router.get("/me")
def me(p: Principal = Depends(get_principal)):
    return user_out(p.user)


@router.put("/me/profile")
def update_profile(body: ProfileIn, p: Principal = Depends(get_principal), db: Session = Depends(get_db)):
    if _is_guest(p.user):
        raise HTTPException(403, "La cuenta de invitado no puede modificar su perfil")
    user = db.get(User, p.user.id)
    prof = user.profile or Profile(user_id=user.id, preferences={})
    for k, v in body.model_dump(exclude_none=True).items():
        setattr(prof, k, v)
    db.add(prof)
    db.commit()
    db.refresh(user)
    return user_out(user)


@router.post("/change-password")
def change_password(body: ChangePasswordIn, request: Request, p: Principal = Depends(get_principal), db: Session = Depends(get_db)):
    if _is_guest(p.user):
        raise HTTPException(403, "La cuenta de invitado no tiene contraseña")
    user = db.get(User, p.user.id)
    if not verify_password(body.current_password, user.password_hash):
        raise HTTPException(400, "La contraseña actual no es correcta")
    errs = policy_errors(body.new_password, user.username)
    if errs:
        raise HTTPException(422, {"mensaje": "La contraseña no cumple la política", "errores": errs})
    if verify_password(body.new_password, user.password_hash):
        raise HTTPException(422, "La nueva contraseña debe ser distinta de la actual")
    user.password_hash = hash_password(body.new_password)
    user.must_change_password = False
    user.password_changed_at = datetime.now(timezone.utc)
    # Revoca las demás sesiones
    for s in db.execute(select(UserSession).where(UserSession.user_id == user.id, UserSession.id != p.session.id,
                                                  UserSession.revoked_at.is_(None))).scalars():
        s.revoked_at = datetime.now(timezone.utc)
    db.commit()
    audit.record(module="auth", operation="cambio_contrasena", user=user, correlation_id=getattr(request.state, "correlation_id", None))
    return {"mensaje": "Contraseña actualizada; las demás sesiones fueron cerradas"}


@router.post("/forgot-password")
def forgot(body: ForgotIn, request: Request, db: Session = Depends(get_db)):
    """Genera un token de un solo uso (30 min). Sin servidor de correo configurado, el token
    se entrega como notificación interna visible por administradores (canal fuera de banda)."""
    s = get_settings()
    user = db.execute(select(User).where(User.username == body.username, User.is_active.is_(True))).scalar()
    if user is not None and not _is_guest(user):
        token = new_token()
        db.add(PasswordResetToken(user_id=user.id, token_hash=hash_token(token),
                                  expires_at=datetime.now(timezone.utc) + timedelta(minutes=s.reset_token_minutes)))
        db.add(Notification(level="aviso", title=f"Solicitud de restablecimiento – {user.username}",
                            message=f"Entregue al usuario por un canal verificado el código: {token} (vence en {s.reset_token_minutes} min)",
                            user_id=None))
        db.commit()
    audit.record(module="auth", operation="solicitud_restablecimiento", user=user, input_summary={"username": body.username},
                 correlation_id=getattr(request.state, "correlation_id", None), ip=client_ip(request))
    return {"mensaje": "Si el usuario existe, se generó un código de restablecimiento que un administrador le hará llegar"}


@router.post("/reset-password")
def reset(body: ResetIn, request: Request, db: Session = Depends(get_db)):
    now = datetime.now(timezone.utc)
    t = db.execute(select(PasswordResetToken).where(PasswordResetToken.token_hash == hash_token(body.token))).scalar()
    if t is None or t.used_at is not None or t.expires_at < now:
        audit.record(module="auth", operation="restablecer_contrasena", status="ERROR", result="Código inválido o vencido",
                     correlation_id=getattr(request.state, "correlation_id", None), ip=client_ip(request))
        raise HTTPException(400, "Código inválido o vencido")
    user = db.get(User, t.user_id)
    errs = policy_errors(body.new_password, user.username)
    if errs:
        raise HTTPException(422, {"mensaje": "La contraseña no cumple la política", "errores": errs})
    user.password_hash = hash_password(body.new_password)
    user.must_change_password, user.failed_attempts, user.locked_until = False, 0, None
    t.used_at = now
    for s in db.execute(select(UserSession).where(UserSession.user_id == user.id, UserSession.revoked_at.is_(None))).scalars():
        s.revoked_at = now
    db.commit()
    audit.record(module="auth", operation="restablecer_contrasena", user=user, correlation_id=getattr(request.state, "correlation_id", None))
    return {"mensaje": "Contraseña restablecida"}


@router.get("/sessions")
def my_sessions(p: Principal = Depends(get_principal), db: Session = Depends(get_db)):
    rows = db.execute(select(UserSession).where(UserSession.user_id == p.user.id).order_by(UserSession.created_at.desc()).limit(20)).scalars()
    return [{"id": str(s.id), "creada": s.created_at, "expira": s.expires_at, "ultima_actividad": s.last_seen_at, "ip": s.ip_address,
             "revocada": s.revoked_at, "actual": s.id == p.session.id} for s in rows]
