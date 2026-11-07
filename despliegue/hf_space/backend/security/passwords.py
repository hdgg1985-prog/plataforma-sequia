"""Hash de contraseñas con Argon2id y política de contraseñas."""
from __future__ import annotations

import re
import secrets
import string

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError

from backend.core.config import get_settings

# Parámetros OWASP 2024 para Argon2id: m=19 MiB, t=2, p=1 (mínimo recomendado); usamos 64 MiB, t=3.
_hasher = PasswordHasher(time_cost=3, memory_cost=65536, parallelism=2, hash_len=32, salt_len=16)


def hash_password(password: str) -> str:
    return _hasher.hash(password)


def verify_password(password: str, hashed: str) -> bool:
    try:
        return _hasher.verify(hashed, password)
    except (VerifyMismatchError, VerificationError, InvalidHashError):
        return False


def needs_rehash(hashed: str) -> bool:
    return _hasher.check_needs_rehash(hashed)


def policy_errors(password: str, username: str | None = None) -> list[str]:
    s = get_settings()
    errs = []
    if len(password) < s.password_min_length:
        errs.append(f"Debe tener al menos {s.password_min_length} caracteres")
    if not re.search(r"[A-ZÁÉÍÓÚÑ]", password):
        errs.append("Debe incluir una letra mayúscula")
    if not re.search(r"[a-záéíóúñ]", password):
        errs.append("Debe incluir una letra minúscula")
    if not re.search(r"\d", password):
        errs.append("Debe incluir un dígito")
    if not re.search(r"[^\w\s]", password):
        errs.append("Debe incluir un símbolo")
    if username and username.lower() in password.lower():
        errs.append("No debe contener el nombre de usuario")
    return errs


def generate_password(length: int = 16) -> str:
    alphabet = string.ascii_letters + string.digits + "!#$%&*+-=?@_"
    while True:
        pwd = "".join(secrets.choice(alphabet) for _ in range(length))
        if not policy_errors(pwd):
            return pwd
