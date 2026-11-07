"""Crea un paquete ZIP organizado del proyecto, sin secretos ni archivos regenerables.

Uso: python scripts/empaquetar.py  → ../plataforma_hidrica_<fecha>.zip
Excluye: .env, secrets/, .venv/, database/pgdata/, logs/, backups/, cachés, modelos .joblib,
mlflow.db y artefactos de pruebas. Incluye código, documentación, migraciones, datasets procesados,
resultados de los experimentos definitivos y los reportes de muestra."""
from __future__ import annotations

import zipfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXCLUDE_DIRS = {".venv", "__pycache__", ".pytest_cache", "pgdata", "secrets", "logs", "backups", "_pruebas", "generados", "raw", "tools", "despliegue",
                "imagenes"}   # imágenes cargadas por usuarios: nunca en el paquete de código
EXCLUDE_FILES = {".env", "mlflow.db"}
EXCLUDE_SUFFIX = {".joblib", ".pyc", ".log"}


def keep(p: Path) -> bool:
    rel = p.relative_to(ROOT)
    if any(part in EXCLUDE_DIRS for part in rel.parts):
        return False
    if p.name in EXCLUDE_FILES or p.suffix in EXCLUDE_SUFFIX:
        return False
    return p.is_file()


def main() -> None:
    out = ROOT.parent / f"plataforma_hidrica_{datetime.now():%Y%m%d_%H%M}.zip"
    n = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(ROOT.rglob("*")):
            if keep(p):
                z.write(p, Path("plataforma_hidrica") / p.relative_to(ROOT))
                n += 1
    print(f"{out} – {n} archivos, {out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
