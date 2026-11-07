"""Publica la demostración (despliegue/hf_space) como Space de Hugging Face (Docker).

Requisitos: cuenta en https://huggingface.co e inicio de sesión previo en este equipo con
    .venv\\Scripts\\hf.exe auth login
(el token lo ingresa el usuario; este script sólo usa la sesión guardada).

Uso:  python scripts/publicar_hf.py [nombre-del-space]
      → https://huggingface.co/spaces/<usuario>/<nombre>  (enlace directo: https://<usuario>-<nombre>.hf.space)
"""
from __future__ import annotations

import re
import sys
import time
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "despliegue" / "hf_space"


def main() -> None:
    if not (SRC / "Dockerfile").exists():
        raise SystemExit("Primero ejecute: python scripts/preparar_demo.py")
    api = HfApi()
    try:
        user = api.whoami()["name"]
    except Exception as e:  # noqa: BLE001
        raise SystemExit("No hay sesión de Hugging Face. Ejecute: .venv\\Scripts\\hf.exe auth login") from e
    name = sys.argv[1] if len(sys.argv) > 1 else "ia-sequia-la-libertad"
    repo = f"{user}/{name}"
    api.create_repo(repo, repo_type="space", space_sdk="docker", exist_ok=True, private=False)
    api.upload_folder(folder_path=str(SRC), repo_id=repo, repo_type="space", commit_message="Publicar demostración",
                      ignore_patterns=[".env", "**/__pycache__/**", "*.pyc"], delete_patterns=["*"])
    sub = re.sub(r"[^a-z0-9-]", "-", f"{user}-{name}".lower())
    print(f"Space: https://huggingface.co/spaces/{repo}")
    print(f"Enlace directo: https://{sub}.hf.space")
    for _ in range(90):  # espera la construcción (hasta ~15 min)
        stage = api.get_space_runtime(repo).stage
        print("Estado:", stage, flush=True)
        if stage in ("RUNNING", "BUILD_ERROR", "RUNTIME_ERROR", "CONFIG_ERROR"):
            break
        time.sleep(10)


if __name__ == "__main__":
    main()
