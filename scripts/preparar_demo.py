"""Prepara la DEMOSTRACIÓN PÚBLICA (Hugging Face Spaces u otro hosting con Docker).

Uso:  python scripts/preparar_demo.py   →  despliegue/hf_space/

1. Copia la base principal a una base temporal, la ANONIMIZA y exporta sólo datos:
   - excluye bitácora, sesiones, códigos de restablecimiento, notificaciones y reportes;
   - deja todas las contraseñas inutilizables (la del superadministrador se fija al arrancar
     con el secreto ADMIN_PASSWORD; el invitado entra sin contraseña);
   - desactiva y renombra los usuarios distintos de superadmin/invitado y borra teléfonos;
   - convierte las rutas absolutas de Windows en rutas relativas al proyecto.
2. Copia código, migraciones, datasets procesados y artefactos de experimentos (con rutas
   relativas) y escribe Dockerfile, requirements y README del Space.
No incluye .env, secrets/, la bitácora ni respaldos.
"""
from __future__ import annotations

import gzip
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from backend.core.config import _load_dotenv  # noqa: E402

_load_dotenv(ROOT / ".env")
import pg_local  # noqa: E402

OUT = ROOT / "despliegue" / "hf_space"
TMP_DB = "cds_demo_export"
KEEP_USERS = ("superadmin", os.environ.get("GUEST_USERNAME", "invitado"))
EXCLUDE_DATA = ["audit_log", "sessions", "password_reset_tokens", "notifications", "alembic_version", "reports", "jobs"]
WIN_ROOT = str(ROOT) + "\\"


def _pgenv() -> dict:
    return {**os.environ, "PGPASSWORD": os.environ["PG_SUPERUSER_PASSWORD"]}


def _conn(db: str):
    import psycopg
    return psycopg.connect(host="127.0.0.1", port=pg_local.PORT, user="postgres",
                           password=os.environ["PG_SUPERUSER_PASSWORD"], dbname=db, autocommit=True)


def export_sql() -> bytes:
    main_db = os.environ["DB_NAME"]
    with _conn("postgres") as c:
        c.execute(f"DROP DATABASE IF EXISTS {TMP_DB}")
        c.execute(f"CREATE DATABASE {TMP_DB} OWNER {os.environ['DB_OWNER']}")
    base = ["-h", "127.0.0.1", "-p", pg_local.PORT, "-U", "postgres"]
    import tempfile
    tmpf = Path(tempfile.gettempdir()) / "cds_demo_export.dump"
    try:
        dump = subprocess.run([pg_local.exe("pg_dump"), *base, "-d", main_db, "-Fc", "-f", str(tmpf)], capture_output=True, env=_pgenv())
        if dump.returncode != 0:
            raise SystemExit(dump.stderr.decode(errors="replace"))
        rest = subprocess.run([pg_local.exe("pg_restore"), *base, "-d", TMP_DB, "--exit-on-error", str(tmpf)],
                              capture_output=True, env=_pgenv())
        if rest.returncode != 0:
            raise SystemExit(rest.stderr.decode(errors="replace"))
    finally:
        tmpf.unlink(missing_ok=True)
    try:
        with _conn(TMP_DB) as c:
            for t in EXCLUDE_DATA:
                if t != "alembic_version":
                    c.execute(f"ALTER TABLE {t} DISABLE TRIGGER ALL")
                    c.execute(f"DELETE FROM {t}")
            c.execute("UPDATE users SET password_hash = '!deshabilitada', failed_attempts = 0, locked_until = NULL")
            c.execute("""UPDATE users SET is_active = false, username = 'usuario_' || id, email = 'usuario_' || id || '@demo.local',
                         full_name = 'Usuario ' || id WHERE username <> ALL(%s)""", (list(KEEP_USERS),))
            c.execute("UPDATE profiles SET phone = NULL")
            # rutas absolutas → relativas
            cols = c.execute("""SELECT table_name, column_name, data_type FROM information_schema.columns
                                WHERE table_schema='public' AND data_type IN ('character varying','text','json','jsonb')""").fetchall()
            n = 0
            esc = WIN_ROOT.replace("\\", "\\\\")
            for t, col, typ in cols:
                if t in EXCLUDE_DATA:
                    continue
                if typ in ("json", "jsonb"):
                    cur = c.execute(f"""UPDATE {t} SET "{col}" = replace(replace("{col}"::text, %s, ''), '\\\\', '/')::{typ}
                                        WHERE strpos("{col}"::text, %s) > 0""", (esc, esc))
                else:
                    cur = c.execute(f"""UPDATE {t} SET "{col}" = replace(replace("{col}", %s, ''), '\\', '/')
                                        WHERE strpos("{col}", %s) > 0""", (WIN_ROOT, WIN_ROOT))
                n += cur.rowcount
            left = []
            for t, col, typ in cols:
                if t in EXCLUDE_DATA:
                    continue
                r = c.execute(f"""SELECT count(*) FROM {t} WHERE "{col}"::text LIKE %s""", ("%MAESTRIAS%",)).fetchone()[0]
                if r:
                    left.append(f"{t}.{col}={r}")
            print(f"Rutas convertidas: {n} filas; restos de rutas absolutas: {left or 'ninguno'}")
            if left:
                raise SystemExit("Quedaron rutas absolutas en la base de demostración")
            for t in EXCLUDE_DATA:
                if t != "alembic_version":
                    c.execute(f"ALTER TABLE {t} ENABLE TRIGGER ALL")
        cmd = [pg_local.exe("pg_dump"), "-h", "127.0.0.1", "-p", pg_local.PORT, "-U", "postgres", "-d", TMP_DB,
               "--data-only", "--disable-triggers", "--no-owner", "--no-privileges"]
        for t in EXCLUDE_DATA:
            cmd += [f"--exclude-table-data={t}"]
        r = subprocess.run(cmd, capture_output=True, env=_pgenv())
        if r.returncode != 0:
            raise SystemExit(r.stderr.decode(errors="replace"))
        sql = r.stdout
        for bad in (b"MAESTRIAS", b"$argon2"):
            if bad in sql:
                raise SystemExit(f"El volcado contiene {bad!r}; se aborta")
        return sql
    finally:
        with _conn("postgres") as c:
            c.execute(f"DROP DATABASE IF EXISTS {TMP_DB}")


def _ignore(_d, names):
    return {n for n in names if n in {"__pycache__", ".pytest_cache", "_pruebas", "generados"} or n.endswith((".pyc", ".log"))}


def build(sql: bytes) -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    for d in ("backend", "ml", "reporting", "frontend", "docs"):
        shutil.copytree(ROOT / d, OUT / d, ignore=_ignore)
    shutil.copytree(ROOT / "database" / "migrations", OUT / "database" / "migrations", ignore=_ignore)
    (OUT / "scripts").mkdir()
    for f in ("arranque_demo.py", "pg_local.py", "init_db.py"):
        shutil.copy2(ROOT / "scripts" / f, OUT / "scripts" / f)
    for f in ("alembic.ini", "pyproject.toml"):
        shutil.copy2(ROOT / f, OUT / f)
    for sub in ("processed", "synthetic"):
        if (ROOT / "datasets" / sub).exists():
            shutil.copytree(ROOT / "datasets" / sub, OUT / "datasets" / sub, ignore=_ignore)
    # artefactos con rutas relativas
    src = ROOT / "artifacts" / "experimentos"
    shutil.copytree(src, OUT / "artifacts" / "experimentos", ignore=_ignore)
    esc = WIN_ROOT.replace("\\", "\\\\")
    for rj in (OUT / "artifacts" / "experimentos").rglob("resultados.json"):
        txt = rj.read_text(encoding="utf-8")
        txt = txt.replace(esc, "").replace(ROOT.as_posix() + "/", "")
        data = json.loads(txt)

        def fix(o):
            if isinstance(o, dict):
                return {k: fix(v) for k, v in o.items()}
            if isinstance(o, list):
                return [fix(v) for v in o]
            if isinstance(o, str) and ("artifacts\\" in o or "datasets\\" in o):
                return o.replace("\\", "/")
            return o
        rj.write_text(json.dumps(fix(data), ensure_ascii=False), encoding="utf-8")
    leftovers = [str(p) for p in OUT.rglob("*.json") if "MAESTRIAS" in p.read_text(encoding="utf-8", errors="ignore")]
    if leftovers:
        raise SystemExit(f"Quedaron rutas absolutas en: {leftovers[:5]}")
    (OUT / "database" / "demo").mkdir(parents=True)
    (OUT / "database" / "demo" / "datos_demo.sql.gz").write_bytes(gzip.compress(sql, 9))
    req = [ln for ln in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
           if ln.strip() and not ln.startswith("#") and not ln.startswith(("pgserver", "pytest", "pypdf"))]
    req.append("pgserver==0.1.4")
    (OUT / "requirements.txt").write_text("\n".join(req) + "\n", encoding="utf-8")
    (OUT / "Dockerfile").write_text(DOCKERFILE, encoding="utf-8")
    (OUT / "README.md").write_text(README, encoding="utf-8")
    (OUT / ".gitignore").write_text(".env\n__pycache__/\n", encoding="utf-8")
    size = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file()) / 1e6
    print(f"Paquete de demostración listo en {OUT} ({size:.1f} MB)")


DOCKERFILE = """# Demostración pública en un solo contenedor (PostgreSQL 16 de pgserver + API FastAPI + Streamlit)
FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH PYTHONUNBUFFERED=1 MLFLOW_DISABLE_AGENT_HINT=1
WORKDIR /home/user/app
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt
COPY --chown=user . .
EXPOSE 7860
CMD ["python", "scripts/arranque_demo.py"]
"""

README = """---
title: IA Sequía La Libertad
emoji: 💧
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
short_description: Pronóstico de sequía (SPI-3) en cuencas de La Libertad
---

# Plataforma IA – Riesgo de sequía en La Libertad (demostración)

Demostración pública de la plataforma desarrollada con CRISP-DM: pronóstico del SPI-3 y alerta
de sequía con Random Forest, XGBoost, SVM y dos modelos híbridos, entrenados con NASA POWER +
ONI (NOAA), 1981–2024.

* Al abrir el enlace se ingresa como **invitado de sólo lectura** (dashboard, predicción, reportes).
* La base se reconstruye en cada reinicio: los cambios no persisten.
* Datos sin control de calidad oficial. **Las alertas son de apoyo y no sustituyen los avisos
  oficiales de SENAMHI, ANA o INDECI.**
"""


if __name__ == "__main__":
    build(export_sql())
