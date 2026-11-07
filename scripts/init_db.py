"""Inicializa la base de datos: migraciones Alembic + datos de referencia + superadministrador.

Uso:
  python scripts/init_db.py                 # migraciones, permisos, roles, catálogos, estaciones, superadmin
  python scripts/init_db.py --semilla       # además carga los datos semilla SINTÉTICOS y los activa
  python scripts/init_db.py --demo-usuarios # además crea un usuario por rol (contraseñas en secrets/usuarios_demo.txt)
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from sqlalchemy import select  # noqa: E402

from backend.core.config import get_settings  # noqa: E402
from backend.core.database import session_scope  # noqa: E402
from backend.models.entities import AppSetting, CatalogItem, Dataset, Permission, Profile, Role, User  # noqa: E402
from backend.security.passwords import generate_password, hash_password, policy_errors  # noqa: E402
from backend.security.rbac import ACTIONS, MODULES, ROLES  # noqa: E402

CATALOGS = [
    ("nivel_alerta", "NORMAL", "Normal", {"color": "#009E73"}),
    ("nivel_alerta", "VIGILANCIA", "Vigilancia (−1 < SPI ≤ −0,5)", {"color": "#F0E442"}),
    ("nivel_alerta", "ALERTA MODERADA", "Alerta moderada (SPI ≤ −1)", {"color": "#E69F00"}),
    ("nivel_alerta", "ALERTA SEVERA", "Alerta severa (SPI ≤ −1,5)", {"color": "#D55E00"}),
    ("nivel_alerta", "ALERTA EXTREMA", "Alerta extrema (SPI ≤ −2)", {"color": "#882255"}),
    ("cuenca", "MOCHE", "Cuenca del río Moche", {}), ("cuenca", "VIRU", "Cuenca del río Virú", {}),
    ("cuenca", "CHICAMA", "Cuenca del río Chicama", {}), ("cuenca", "JEQUETEPEQUE", "Cuenca del río Jequetepeque", {}),
    ("cuenca", "SANTA", "Cuenca del río Santa (Tablachaca)", {}), ("cuenca", "MARANON", "Cuenca del río Marañón", {}),
    ("ods", "6.4", "ODS 6.4 – Uso eficiente de recursos hídricos y escasez de agua", {}),
    ("ods", "13.1", "ODS 13.1 – Resiliencia y adaptación a riesgos climáticos", {}),
    ("ods", "2.4", "ODS 2.4 – Sistemas de producción de alimentos sostenibles", {}),
    ("ods", "11.5", "ODS 11.5 – Reducir afectados y pérdidas por desastres", {}),
]
SETTINGS = {
    "umbral_sequia_spi": ({"valor": -1.0}, "Umbral de SPI-3 que define sequía (McKee et al., 1993)"),
    "factor_degradacion": ({"valor": 1.25}, "Alerta si el MAE operacional supera este factor × MAE de validación"),
    "psi_alerta": ({"valor": 0.25, "variables_minimas": 3}, "Umbral PSI y n.º de variables para alerta de deriva"),
    "periodo_referencia_spi": ({"inicio": "1991-01-01", "fin": "2020-12-31"}, "Periodo normal OMM para el SPI de monitoreo"),
}


def migrate() -> None:
    r = subprocess.run([sys.executable, "-m", "alembic", "upgrade", "head"], cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit("Fallo de migración:\n" + r.stderr)
    print("Migraciones aplicadas (alembic upgrade head)")


def seed_reference() -> None:
    with session_scope() as db:
        perms, new_codes = {}, set()
        for m, mlabel in MODULES.items():
            for a, alabel in ACTIONS.items():
                code = f"{m}:{a}"
                p = db.execute(select(Permission).where(Permission.code == code)).scalar()
                if p is None:
                    p = Permission(code=code, module=m, action=a, description=f"{alabel} – {mlabel}")
                    db.add(p)
                    new_codes.add(code)
                perms[code] = p
        db.flush()
        for code, spec in ROLES.items():
            r = db.execute(select(Role).where(Role.code == code)).scalar()
            if r is None:  # sólo carga inicial: después se administran desde la API
                db.add(Role(code=code, name=spec["name"], description=spec["description"], is_system=True,
                            permissions=[perms[p] for p in spec["perms"]]))
            elif new_codes:
                # Permisos de un módulo NUEVO: se otorgan según la matriz inicial sin tocar los ya personalizados
                for pc in spec["perms"]:
                    if pc in new_codes and perms[pc] not in r.permissions:
                        r.permissions.append(perms[pc])
        for cat, code, label, extra in CATALOGS:
            if not db.execute(select(CatalogItem).where(CatalogItem.catalog == cat, CatalogItem.code == code)).scalar():
                db.add(CatalogItem(catalog=cat, code=code, label=label, extra=extra))
        for k, (v, d) in SETTINGS.items():
            if db.get(AppSetting, k) is None:
                db.add(AppSetting(key=k, value=v, description=d))
        from backend.services.datasets import ensure_reference_data
        ensure_reference_data(db)
    print("Permisos, roles, catálogos, parámetros, fuentes y estaciones cargados")


def seed_admin() -> None:
    user = os.environ.get("INITIAL_ADMIN_USER", "superadmin")
    pwd = os.environ.get("INITIAL_ADMIN_PASSWORD")
    if not pwd:
        raise SystemExit("Defina INITIAL_ADMIN_PASSWORD en .env")
    if policy_errors(pwd, user):
        raise SystemExit("INITIAL_ADMIN_PASSWORD no cumple la política de contraseñas")
    with session_scope() as db:
        if db.execute(select(User).where(User.username == user)).scalar():
            print(f"Superadministrador «{user}» ya existe")
            return
        role = db.execute(select(Role).where(Role.code == "superadmin")).scalar_one()
        u = User(username=user, email=f"{user}@plataforma.local", full_name="Superadministrador del sistema",
                 password_hash=hash_password(pwd), roles=[role])
        db.add(u)
        db.flush()
        db.add(Profile(user_id=u.id, position="Administración", institution="Plataforma CDS", preferences={}))
    print(f"Superadministrador «{user}» creado (contraseña: variable INITIAL_ADMIN_PASSWORD de .env)")


def seed_demo_users(filename: str = "usuarios_demo.txt") -> None:
    out = ROOT / "secrets" / filename
    out.parent.mkdir(exist_ok=True)
    lines = ["# Usuarios de demostración (uno por rol). Archivo local, NO versionar.\n"]
    with session_scope() as db:
        for code in ROLES:
            if code == "superadmin":
                continue
            uname = f"demo_{code}"
            if db.execute(select(User).where(User.username == uname)).scalar():
                continue
            pwd = generate_password(16)
            role = db.execute(select(Role).where(Role.code == code)).scalar_one()
            db.add(User(username=uname, email=f"{uname}@plataforma.local", full_name=f"Demo {ROLES[code]['name']}",
                        password_hash=hash_password(pwd), roles=[role]))
            lines.append(f"{uname}\t{pwd}\n")
    with open(out, "a", encoding="utf-8") as f:
        f.writelines(lines)
    print(f"Usuarios demo creados; credenciales en {out}")


def seed_guest() -> None:
    """Crea el usuario invitado (rol «consulta», sólo lectura) para el acceso directo por enlace.
    Su contraseña es aleatoria y no se guarda: sólo ingresa por POST /auth/guest con GUEST_ACCESS=1."""
    uname = get_settings().guest_username
    with session_scope() as db:
        if db.execute(select(User).where(User.username == uname)).scalar():
            print(f"Invitado «{uname}» ya existe")
            return
        role = db.execute(select(Role).where(Role.code == "consulta")).scalar_one()
        db.add(User(username=uname, email=f"{uname}@plataforma.local", full_name="Invitado (sólo lectura)",
                    password_hash=hash_password(generate_password(32)), roles=[role], must_change_password=False))
    print(f"Invitado «{uname}» creado (rol consulta)")


def seed_data() -> None:
    from backend.services.datasets import register_version
    from ml.data.synthetic import generate
    with session_scope() as db:
        if db.execute(select(Dataset).where(Dataset.name == "Semilla sintética La Libertad")).scalar():
            print("Datos semilla ya cargados")
            return
        admin = db.execute(select(User).order_by(User.id)).scalars().first()
        dv = register_version(db, dataset_name="Semilla sintética La Libertad", df_raw=generate(seed=get_settings().random_seed),
                              source_code="SEMILLA", user_id=admin.id if admin else None,
                              provenance={"generador": "ml.data.synthetic.generate", "semilla": get_settings().random_seed,
                                          "advertencia": "DATOS SINTÉTICOS – no representan observaciones reales"},
                              notes="Datos semilla reproducibles", activate=True)
        print(f"Datos semilla cargados: versión {dv.id}, {dv.n_rows} filas (activos)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--semilla", action="store_true")
    ap.add_argument("--demo-usuarios", action="store_true")
    ap.add_argument("--invitado", action="store_true", help="crea el usuario invitado para el acceso directo")
    a = ap.parse_args()
    get_settings()
    migrate()
    seed_reference()
    seed_admin()
    if a.invitado or get_settings().guest_access:
        seed_guest()
    if a.demo_usuarios:
        seed_demo_users()
    if a.semilla:
        seed_data()
