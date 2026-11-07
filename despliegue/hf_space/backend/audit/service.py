"""Servicio de bitácora: registro encadenado (HMAC-SHA256), saneamiento y verificación."""
from __future__ import annotations

import hashlib
import hmac
import json
import logging
import re
import uuid
from datetime import datetime, timezone

from sqlalchemy import select, text
from sqlalchemy.orm import Session

from backend.core.config import get_settings
from backend.core.database import session_scope
from backend.models.entities import AuditLog

log = logging.getLogger("auditoria")
SENSITIVE = re.compile(r"(pass|contrase|token|secret|clave|authorization|cookie|api[_-]?key)", re.I)
MAX_LEN = 500


def sanitize(obj, depth: int = 0):
    """Elimina secretos y recorta contenido voluminoso antes de registrarlo."""
    if depth > 4:
        return "…"
    if isinstance(obj, dict):
        return {k: ("***" if SENSITIVE.search(str(k)) else sanitize(v, depth + 1)) for k, v in list(obj.items())[:40]}
    if isinstance(obj, (list, tuple)):
        items = [sanitize(v, depth + 1) for v in list(obj)[:20]]
        if len(obj) > 20:
            items.append(f"… (+{len(obj) - 20} elementos)")
        return items
    if isinstance(obj, str):
        return obj if len(obj) <= MAX_LEN else obj[:MAX_LEN] + "…"
    if isinstance(obj, (int, float, bool)) or obj is None:
        return obj
    return str(obj)[:MAX_LEN]


def _canonical(entry: dict) -> bytes:
    return json.dumps(entry, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")


def _digest(prev_hash: str | None, payload: dict) -> str:
    key = (get_settings().secret_key or "clave-desarrollo").encode()
    return hmac.new(key, (prev_hash or "GENESIS").encode() + _canonical(payload), hashlib.sha256).hexdigest()


def _payload(row: AuditLog) -> dict:
    return {"event_id": str(row.event_id), "ts": row.ts.astimezone(timezone.utc).isoformat(), "user_id": row.user_id,
            "username": row.username, "role": row.role, "session_id": row.session_id, "module": row.module,
            "operation": row.operation, "input": row.input_summary, "output": row.output_summary, "result": row.result,
            "status": row.status, "correlation_id": row.correlation_id, "ip": row.ip_address}


def record(db: Session | None = None, *, module: str, operation: str, status: str = "EXITO", user=None,
           session_id: str | None = None, input_summary=None, output_summary=None, result: str | None = None,
           correlation_id: str | None = None, ip: str | None = None, duration_ms: float | None = None) -> None:
    """Inserta un evento. Si se pasa ``db`` se usa una transacción propia (no depende del
    commit del llamador para que los errores también queden registrados)."""
    with session_scope() as s:
        # Serializa la cadena de hashes entre procesos concurrentes
        s.execute(text("SELECT pg_advisory_xact_lock(724001)"))
        prev = s.execute(select(AuditLog.row_hash).order_by(AuditLog.id.desc()).limit(1)).scalar()
        row = AuditLog(
            event_id=uuid.uuid4(), ts=datetime.now(timezone.utc).replace(microsecond=0),
            user_id=getattr(user, "id", None), username=getattr(user, "username", None),
            role=",".join(r.code for r in getattr(user, "roles", []) or []) or None,
            session_id=session_id, module=module, operation=operation,
            input_summary=sanitize(input_summary) if input_summary is not None else None,
            output_summary=sanitize(output_summary) if output_summary is not None else None,
            result=(result or "")[:2000] or None, status=status, correlation_id=correlation_id,
            ip_address=ip, duration_ms=duration_ms, prev_hash=prev,
        )
        row.row_hash = _digest(prev, _payload(row))
        s.add(row)
    log.info("%s %s.%s %s", status, module, operation, getattr(user, "username", "-"))


def verify_chain(db: Session, limit: int | None = None) -> dict:
    q = select(AuditLog).order_by(AuditLog.id)
    rows = db.execute(q).scalars().all()
    if limit:
        rows = rows[-limit:]
    broken = []
    prev = rows[0].prev_hash if rows else None
    for r in rows:
        if r.prev_hash != prev or _digest(r.prev_hash, _payload(r)) != r.row_hash:
            broken.append(r.id)
        prev = r.row_hash
    return {"eventos_verificados": len(rows), "integra": not broken, "eventos_alterados": broken[:50]}
