"""Configuración centralizada de la plataforma.

Lee variables de entorno y, si existe, el archivo ``.env`` en la raíz del
proyecto. No contiene secretos: los valores sensibles se definen en ``.env``
(excluido del control de versiones) a partir de ``.env.example``.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]


def _load_dotenv(path: Path) -> None:
    """Carga un archivo .env simple (CLAVE=valor) sin sobrescribir variables ya definidas."""
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


def _env(key: str, default: str | None = None) -> str | None:
    return os.environ.get(key, default)


def _env_int(key: str, default: int) -> int:
    try:
        return int(os.environ.get(key, default))
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class Settings:
    app_name: str = "Plataforma IA – Riesgo de sequía en La Libertad"
    app_version: str = "1.0.0"
    app_env: str = "desarrollo"
    database_url: str = ""
    database_owner_url: str = ""
    secret_key: str = ""
    session_ttl_minutes: int = 480
    session_idle_minutes: int = 60
    reset_token_minutes: int = 30
    max_failed_logins: int = 5
    lockout_minutes: int = 15
    password_min_length: int = 10
    audit_retention_days: int = 1825
    artifacts_dir: Path = ROOT_DIR / "artifacts"
    datasets_dir: Path = ROOT_DIR / "datasets"
    reports_dir: Path = ROOT_DIR / "reports" / "generados"
    backups_dir: Path = ROOT_DIR / "backups"
    mlflow_tracking_uri: str = ""
    api_url: str = "http://127.0.0.1:8000"
    cors_origins: list[str] = field(default_factory=list)
    optuna_trials: int = 15
    cv_splits: int = 5
    random_seed: int = 42
    test_start: str = "2015-01-01"
    pg_bin_dir: str = ""
    pg_data_dir: Path = ROOT_DIR / "database" / "pgdata"
    pg_port: int = 5433
    log_level: str = "INFO"
    max_upload_mb: int = 20
    guest_access: bool = False      # acceso directo por enlace como invitado de sólo lectura
    guest_username: str = "invitado"
    allow_synthetic: bool = False   # datos semilla SINTÉTICOS: sólo para pruebas (ALLOW_SYNTHETIC=1); la app opera sólo con datos reales
    # Módulo «Datos e imágenes»: almacenamiento en disco (no BLOB) y límites de carga
    images_dir: Path = ROOT_DIR / "datasets" / "imagenes"
    img_max_file_mb: int = 50
    img_max_total_mb: int = 200
    img_max_files: int = 100
    img_max_megapixels: int = 120

    @property
    def is_production(self) -> bool:
        return self.app_env.lower() in {"produccion", "production"}


@lru_cache
def get_settings() -> Settings:
    _load_dotenv(ROOT_DIR / ".env")
    artifacts = Path(_env("ARTIFACTS_DIR", str(ROOT_DIR / "artifacts")))
    s = Settings(
        app_env=_env("APP_ENV", "desarrollo"),
        database_url=_env("DATABASE_URL", ""),
        database_owner_url=_env("DATABASE_OWNER_URL", _env("DATABASE_URL", "")),
        secret_key=_env("SECRET_KEY", ""),
        session_ttl_minutes=_env_int("SESSION_TTL_MINUTES", 480),
        session_idle_minutes=_env_int("SESSION_IDLE_MINUTES", 60),
        reset_token_minutes=_env_int("RESET_TOKEN_MINUTES", 30),
        max_failed_logins=_env_int("MAX_FAILED_LOGINS", 5),
        lockout_minutes=_env_int("LOCKOUT_MINUTES", 15),
        password_min_length=_env_int("PASSWORD_MIN_LENGTH", 10),
        audit_retention_days=_env_int("AUDIT_RETENTION_DAYS", 1825),
        artifacts_dir=artifacts,
        datasets_dir=Path(_env("DATASETS_DIR", str(ROOT_DIR / "datasets"))),
        reports_dir=Path(_env("REPORTS_DIR", str(ROOT_DIR / "reports" / "generados"))),
        backups_dir=Path(_env("BACKUPS_DIR", str(ROOT_DIR / "backups"))),
        mlflow_tracking_uri=_env(
            "MLFLOW_TRACKING_URI", "sqlite:///" + (artifacts / "mlflow.db").as_posix()
        ),
        api_url=_env("API_URL", "http://127.0.0.1:8000"),
        cors_origins=[o for o in (_env("CORS_ORIGINS", "http://localhost:8501") or "").split(",") if o],
        optuna_trials=_env_int("OPTUNA_TRIALS", 15),
        cv_splits=_env_int("CV_SPLITS", 5),
        random_seed=_env_int("RANDOM_SEED", 42),
        test_start=_env("TEST_START", "2015-01-01"),
        pg_bin_dir=_env("PG_BIN_DIR", ""),
        pg_data_dir=Path(_env("PG_DATA_DIR", str(ROOT_DIR / "database" / "pgdata"))),
        pg_port=_env_int("PG_PORT", 5433),
        log_level=_env("LOG_LEVEL", "INFO"),
        max_upload_mb=_env_int("MAX_UPLOAD_MB", 20),
        guest_access=(_env("GUEST_ACCESS", "0") or "0").strip().lower() in {"1", "true", "si", "sí", "yes"},
        guest_username=_env("GUEST_USERNAME", "invitado"),
        allow_synthetic=(_env("ALLOW_SYNTHETIC", "0") or "0").strip().lower() in {"1", "true", "si", "sí", "yes"},
        images_dir=Path(_env("IMAGES_DIR", str(Path(_env("DATASETS_DIR", str(ROOT_DIR / "datasets"))) / "imagenes"))),
        img_max_file_mb=_env_int("IMG_MAX_FILE_MB", 50),
        img_max_total_mb=_env_int("IMG_MAX_TOTAL_MB", 200),
        img_max_files=_env_int("IMG_MAX_FILES", 100),
        img_max_megapixels=_env_int("IMG_MAX_MEGAPIXELS", 120),
    )
    for d in (s.artifacts_dir, s.datasets_dir, s.reports_dir, s.backups_dir, s.images_dir):
        d.mkdir(parents=True, exist_ok=True)
    return s
