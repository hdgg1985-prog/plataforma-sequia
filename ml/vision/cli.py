"""Registro de checkpoints de visión por el ADMINISTRADOR en el servidor (nunca desde el navegador).

    python -m ml.vision.cli register --name "CNN cobertura v1" --arch tiny_cnn --weights D:/modelos/cnn.pt \
        --classes "sin_agua,agua" --size 32 --mean 0.5,0.5,0.5 --std 0.25,0.25,0.25 --source "entrenado por …" [--synthetic]

El archivo se copia al almacén de confianza, se valida contra la arquitectura definida en código
(``torch.load(weights_only=True)``), se firma con HMAC y se registra con su SHA-256.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def register(args) -> int:
    import torch
    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session

    from backend.core.config import get_settings
    from backend.models.entities import VisionModel
    from ml.nested.artifacts import sign_file
    from ml.vision.models import build, file_sha256
    s = get_settings()
    kwargs = {"num_classes": len(args.classes.split(","))}
    model = build(args.arch, **kwargs)
    state = torch.load(args.weights, map_location="cpu", weights_only=True)
    model.load_state_dict(state)                                  # falla si no corresponde a la arquitectura
    root = s.artifacts_dir / "vision" / "checkpoints"
    root.mkdir(parents=True, exist_ok=True)
    dst = root / f"{uuid.uuid4().hex}.pt"
    shutil.copyfile(args.weights, dst)
    sign_file(dst)
    extra = {"kwargs": kwargs}
    if args.arch == "tiny_vit":
        extra.update(grid=list(model.grid), patch=model.patch)
    vm = VisionModel(name=args.name, arch=args.arch, task="clasificacion", classes=args.classes.split(","),
                     transform={"size": args.size, "mean": [float(v) for v in args.mean.split(",")], "std": [float(v) for v in args.std.split(",")],
                                "descripcion": f"redimensionado directo bilineal a {args.size}×{args.size} (sin recorte), escala [0,1], normalización media/DE por canal"},
                     extra=extra, file_path=str(dst.relative_to(s.artifacts_dir / "vision")).replace("\\", "/"), sha256=file_sha256(dst),
                     provenance={"fuente": args.source, "archivo_original": Path(args.weights).name}, is_synthetic=args.synthetic)
    eng = create_engine(s.database_owner_url)
    with Session(eng) as db:
        db.add(vm)
        db.commit()
        print(f"Modelo registrado: id {vm.id}, SHA-256 {vm.sha256}")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m ml.vision.cli")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("register")
    r.add_argument("--name", required=True)
    r.add_argument("--arch", required=True, choices=["tiny_cnn", "tiny_vit"])
    r.add_argument("--weights", required=True)
    r.add_argument("--classes", required=True)
    r.add_argument("--size", type=int, required=True)
    r.add_argument("--mean", default="0.5,0.5,0.5")
    r.add_argument("--std", default="0.25,0.25,0.25")
    r.add_argument("--source", required=True)
    r.add_argument("--synthetic", action="store_true")
    a = p.parse_args(argv)
    return register(a)


if __name__ == "__main__":
    sys.exit(main())
