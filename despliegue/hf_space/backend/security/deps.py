"""Autenticación por token opaco de sesión y autorización RBAC en el backend."""
from __future__ import annotations

import hashlib
import secrets
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.core.config import get_settings
from backend.core.database import get_db
from backend.models.entities import User, UserSession

bearer = HTTPBearer(auto_error=False)


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def new_token() -> str:
    return secrets.token_urlsafe(32)


@dataclass
class Principal:
    user: User
    session: UserSession
    permissions: set[str]

    @property
    def role_codes(self) -> list[str]:
        return [r.code for r in self.user.roles]


def permissions_of(user: User) -> set[str]:
    return {p.code for r in user.roles for p in r.permissions}


def client_ip(request: Request) -> str | None:
    return request.client.host if request.client else None


def get_principal(request: Request, creds: HTTPAuthorizationCredentials | None = Depends(bearer),
                  db: Session = Depends(get_db)) -> Principal:
    if creds is None or creds.scheme.lower() != "bearer":
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Autenticación requerida")
    sess = db.execute(select(UserSession).where(UserSession.token_hash == hash_token(creds.credentials))).scalar()
    now = datetime.now(timezone.utc)
    s = get_settings()
    if sess is None or sess.revoked_at is not None or sess.expires_at < now:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Sesión inválida o expirada")
    if sess.last_seen_at < now - timedelta(minutes=s.session_idle_minutes):
        sess.revoked_at = now
        db.commit()
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Sesión cerrada por inactividad")
    user = sess.user
    if not user.is_active:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Usuario desactivado")
    sess.last_seen_at = now
    db.commit()
    principal = Principal(user=user, session=sess, permissions=permissions_of(user))
    request.state.principal = principal
    return principal


def require(*perms: str):
    """Dependencia: exige TODOS los permisos indicados (módulo:acción)."""

    def checker(principal: Principal = Depends(get_principal)) -> Principal:
        missing = [p for p in perms if p not in principal.permissions]
        if missing:
            raise HTTPException(status.HTTP_403_FORBIDDEN, f"Permiso denegado: {', '.join(missing)}")
        return principal

    return checker


def require_any(*perms: str):
    def checker(principal: Principal = Depends(get_principal)) -> Principal:
        if not any(p in principal.permissions for p in perms):
            raise HTTPException(status.HTTP_403_FORBIDDEN, f"Se requiere alguno de: {', '.join(perms)}")
        return principal

    return checker
