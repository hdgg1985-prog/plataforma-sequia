"""Modelo relacional normalizado (SQLAlchemy 2.0).

Los binarios de modelos y los archivos de datasets se guardan en ``artifacts/`` y
``datasets/``; en PostgreSQL sólo se conservan sus rutas, huellas SHA-256 y metadatos.
"""
from __future__ import annotations

import uuid
from datetime import date, datetime

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    CheckConstraint,
    Column,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Table,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.core.database import Base

JSONType = JSON().with_variant(JSONB(), "postgresql")


def _uuid() -> uuid.UUID:
    return uuid.uuid4()


# --------------------------------------------------------------------------- seguridad
user_roles = Table(
    "user_roles",
    Base.metadata,
    Column("user_id", ForeignKey("users.id", ondelete="CASCADE"), primary_key=True),
    Column("role_id", ForeignKey("roles.id", ondelete="CASCADE"), primary_key=True),
)

role_permissions = Table(
    "role_permissions",
    Base.metadata,
    Column("role_id", ForeignKey("roles.id", ondelete="CASCADE"), primary_key=True),
    Column("permission_id", ForeignKey("permissions.id", ondelete="CASCADE"), primary_key=True),
)


class Role(Base):
    __tablename__ = "roles"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    code: Mapped[str] = mapped_column(String(40), unique=True, index=True)
    name: Mapped[str] = mapped_column(String(80))
    description: Mapped[str | None] = mapped_column(Text)
    is_system: Mapped[bool] = mapped_column(Boolean, default=False)
    permissions: Mapped[list[Permission]] = relationship(secondary=role_permissions, lazy="selectin")


class Permission(Base):
    __tablename__ = "permissions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    code: Mapped[str] = mapped_column(String(80), unique=True, index=True)  # modulo:accion
    module: Mapped[str] = mapped_column(String(40), index=True)
    action: Mapped[str] = mapped_column(String(40))
    description: Mapped[str | None] = mapped_column(Text)


class User(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    username: Mapped[str] = mapped_column(String(60), unique=True, index=True)
    email: Mapped[str] = mapped_column(String(160), unique=True)
    full_name: Mapped[str] = mapped_column(String(160))
    password_hash: Mapped[str] = mapped_column(String(255))
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    must_change_password: Mapped[bool] = mapped_column(Boolean, default=False)
    failed_attempts: Mapped[int] = mapped_column(Integer, default=0)
    locked_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    last_login_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    password_changed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )
    roles: Mapped[list[Role]] = relationship(secondary=user_roles, lazy="selectin")
    profile: Mapped[Profile | None] = relationship(back_populates="user", uselist=False, lazy="selectin")


class Profile(Base):
    """Perfil configurable del usuario (preferencias de interfaz y del dashboard)."""

    __tablename__ = "profiles"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), unique=True)
    position: Mapped[str | None] = mapped_column(String(120))
    institution: Mapped[str | None] = mapped_column(String(160))
    phone: Mapped[str | None] = mapped_column(String(40))
    preferences: Mapped[dict] = mapped_column(JSONType, default=dict)
    user: Mapped[User] = relationship(back_populates="profile")


class UserSession(Base):
    __tablename__ = "sessions"
    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=_uuid)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    token_hash: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    last_seen_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    ip_address: Mapped[str | None] = mapped_column(String(64))
    user_agent: Mapped[str | None] = mapped_column(String(255))
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    user: Mapped[User] = relationship(lazy="joined")


class PasswordResetToken(Base):
    __tablename__ = "password_reset_tokens"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    token_hash: Mapped[str] = mapped_column(String(64), unique=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


# --------------------------------------------------------------------------- auditoría
class AuditLog(Base):
    """Bitácora inmutable. Un trigger de PostgreSQL impide UPDATE/DELETE y cada fila
    se encadena con la anterior mediante HMAC-SHA256 (evidencia de manipulación)."""

    __tablename__ = "audit_log"
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    event_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), unique=True, default=_uuid)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), index=True)
    user_id: Mapped[int | None] = mapped_column(Integer, index=True)
    username: Mapped[str | None] = mapped_column(String(60), index=True)
    role: Mapped[str | None] = mapped_column(String(200))
    session_id: Mapped[str | None] = mapped_column(String(64))
    module: Mapped[str] = mapped_column(String(40), index=True)
    operation: Mapped[str] = mapped_column(String(120), index=True)
    input_summary: Mapped[dict | None] = mapped_column(JSONType)
    output_summary: Mapped[dict | None] = mapped_column(JSONType)
    result: Mapped[str | None] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(10), index=True)  # EXITO | ERROR
    correlation_id: Mapped[str | None] = mapped_column(String(64), index=True)
    ip_address: Mapped[str | None] = mapped_column(String(64))
    duration_ms: Mapped[float | None] = mapped_column(Float)
    prev_hash: Mapped[str | None] = mapped_column(String(64))
    row_hash: Mapped[str] = mapped_column(String(64))
    __table_args__ = (CheckConstraint("status IN ('EXITO','ERROR')", name="ck_audit_status"),)


# --------------------------------------------------------------------------- datos
class DataSource(Base):
    __tablename__ = "data_sources"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    code: Mapped[str] = mapped_column(String(40), unique=True)
    name: Mapped[str] = mapped_column(String(200))
    institution: Mapped[str] = mapped_column(String(200))
    url: Mapped[str | None] = mapped_column(String(500))
    license: Mapped[str | None] = mapped_column(String(300))
    kind: Mapped[str] = mapped_column(String(20))  # SINTETICO | PUBLICO | USUARIO
    description: Mapped[str | None] = mapped_column(Text)
    __table_args__ = (CheckConstraint("kind IN ('SINTETICO','PUBLICO','USUARIO')", name="ck_source_kind"),)


class Station(Base):
    """Punto de observación: estación o celda de grilla (p. ej. NASA POWER)."""

    __tablename__ = "stations"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    code: Mapped[str] = mapped_column(String(20), unique=True, index=True)
    name: Mapped[str] = mapped_column(String(120))
    basin: Mapped[str] = mapped_column(String(120))
    province: Mapped[str] = mapped_column(String(120))
    latitude: Mapped[float] = mapped_column(Float)
    longitude: Mapped[float] = mapped_column(Float)
    elevation_m: Mapped[float] = mapped_column(Float)
    region_type: Mapped[str] = mapped_column(String(20))  # costa | sierra
    __table_args__ = (
        CheckConstraint("latitude BETWEEN -90 AND 90", name="ck_station_lat"),
        CheckConstraint("longitude BETWEEN -180 AND 180", name="ck_station_lon"),
    )


class Dataset(Base):
    __tablename__ = "datasets"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(160), unique=True)
    description: Mapped[str | None] = mapped_column(Text)
    source_id: Mapped[int] = mapped_column(ForeignKey("data_sources.id"))
    is_synthetic: Mapped[bool] = mapped_column(Boolean)
    is_active: Mapped[bool] = mapped_column(Boolean, default=False)
    created_by: Mapped[int | None] = mapped_column(ForeignKey("users.id"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    source: Mapped[DataSource] = relationship(lazy="joined")
    versions: Mapped[list[DatasetVersion]] = relationship(
        back_populates="dataset", order_by="DatasetVersion.version", lazy="selectin"
    )


class DatasetVersion(Base):
    __tablename__ = "dataset_versions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    dataset_id: Mapped[int] = mapped_column(ForeignKey("datasets.id", ondelete="CASCADE"), index=True)
    version: Mapped[int] = mapped_column(Integer)
    file_path: Mapped[str] = mapped_column(String(500))
    sha256: Mapped[str] = mapped_column(String(64))
    n_rows: Mapped[int] = mapped_column(Integer)
    n_cols: Mapped[int] = mapped_column(Integer)
    schema_info: Mapped[dict] = mapped_column(JSONType, default=dict)
    quality: Mapped[dict] = mapped_column(JSONType, default=dict)
    provenance: Mapped[dict] = mapped_column(JSONType, default=dict)
    date_start: Mapped[date | None] = mapped_column(Date)
    date_end: Mapped[date | None] = mapped_column(Date)
    notes: Mapped[str | None] = mapped_column(Text)
    created_by: Mapped[int | None] = mapped_column(ForeignKey("users.id"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    dataset: Mapped[Dataset] = relationship(back_populates="versions")
    __table_args__ = (UniqueConstraint("dataset_id", "version", name="uq_dataset_version"),)


class Observation(Base):
    """Registro operacional mensual por estación y versión de dataset."""

    __tablename__ = "observations"
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    dataset_version_id: Mapped[int] = mapped_column(
        ForeignKey("dataset_versions.id", ondelete="CASCADE")
    )
    station_id: Mapped[int] = mapped_column(ForeignKey("stations.id"))
    obs_date: Mapped[date] = mapped_column(Date)
    precip_mm: Mapped[float | None] = mapped_column(Float)
    t2m_c: Mapped[float | None] = mapped_column(Float)
    tmax_c: Mapped[float | None] = mapped_column(Float)
    tmin_c: Mapped[float | None] = mapped_column(Float)
    rh_pct: Mapped[float | None] = mapped_column(Float)
    wind_ms: Mapped[float | None] = mapped_column(Float)
    radiation_mj: Mapped[float | None] = mapped_column(Float)
    evap_flux_mj: Mapped[float | None] = mapped_column(Float)
    oni: Mapped[float | None] = mapped_column(Float)
    __table_args__ = (
        UniqueConstraint("dataset_version_id", "station_id", "obs_date", name="uq_obs_key"),
        Index("ix_obs_version_date", "dataset_version_id", "obs_date"),
        CheckConstraint("precip_mm IS NULL OR precip_mm >= 0", name="ck_obs_precip"),
        CheckConstraint("rh_pct IS NULL OR (rh_pct >= 0 AND rh_pct <= 100)", name="ck_obs_rh"),
    )


# --------------------------------------------------------------------------- imágenes
class ImageDataset(Base):
    """Dataset público de imágenes (procedencia, licencia y estado). Los archivos se guardan
    en ``IMAGES_DIR``; aquí sólo se conservan rutas lógicas, huellas y metadatos."""

    __tablename__ = "image_datasets"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    code: Mapped[str] = mapped_column(String(40), unique=True, index=True)
    name: Mapped[str] = mapped_column(String(200), unique=True)
    organization: Mapped[str] = mapped_column(String(200))
    url: Mapped[str | None] = mapped_column(String(500))
    doi: Mapped[str | None] = mapped_column(String(120))
    license: Mapped[str] = mapped_column(String(200))
    license_terms: Mapped[str | None] = mapped_column(Text)
    citation: Mapped[str | None] = mapped_column(Text)
    version: Mapped[str | None] = mapped_column(String(60))
    acquired_on: Mapped[date] = mapped_column(Date)
    country: Mapped[str | None] = mapped_column(String(80))
    region: Mapped[str | None] = mapped_column(String(120))
    basin: Mapped[str | None] = mapped_column(String(160))
    purpose: Mapped[str | None] = mapped_column(Text)
    description: Mapped[str | None] = mapped_column(Text)
    limitations: Mapped[str | None] = mapped_column(Text)
    notes: Mapped[str | None] = mapped_column(Text)
    group_criterion: Mapped[str | None] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(20), default="borrador", index=True)
    package_sha256: Mapped[str | None] = mapped_column(String(64))
    last_validation: Mapped[dict] = mapped_column(JSONType, default=dict)
    created_by: Mapped[int | None] = mapped_column(ForeignKey("users.id"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())
    __table_args__ = (
        CheckConstraint("status IN ('borrador','validado','activo','archivado')", name="ck_imgds_status"),
    )


class ImageItem(Base):
    __tablename__ = "image_items"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    uid: Mapped[str] = mapped_column(String(36), unique=True, index=True)
    dataset_id: Mapped[int] = mapped_column(ForeignKey("image_datasets.id", ondelete="CASCADE"), index=True)
    original_name: Mapped[str] = mapped_column(String(255))
    internal_name: Mapped[str] = mapped_column(String(80))
    storage_path: Mapped[str] = mapped_column(String(300))      # ruta lógica relativa a IMAGES_DIR
    sha256: Mapped[str] = mapped_column(String(64), index=True)
    size_bytes: Mapped[int] = mapped_column(BigInteger)
    fmt: Mapped[str] = mapped_column(String(10))
    width: Mapped[int] = mapped_column(Integer)
    height: Mapped[int] = mapped_column(Integer)
    bands: Mapped[int] = mapped_column(Integer)
    dtype: Mapped[str | None] = mapped_column(String(20))
    is_georef: Mapped[bool] = mapped_column(Boolean, default=False)
    crs: Mapped[str | None] = mapped_column(Text)
    epsg: Mapped[int | None] = mapped_column(Integer)
    computed: Mapped[dict] = mapped_column(JSONType, default=dict)    # calculado por la aplicación
    provided: Mapped[dict] = mapped_column(JSONType, default=dict)    # proporcionado por la fuente/usuario
    group_id: Mapped[str | None] = mapped_column(String(120), index=True)
    partition: Mapped[str | None] = mapped_column(String(20))
    label: Mapped[str | None] = mapped_column(String(120), index=True)
    status: Mapped[str] = mapped_column(String(20), default="activa")
    uploaded_by: Mapped[int | None] = mapped_column(ForeignKey("users.id"))
    uploaded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    __table_args__ = (
        UniqueConstraint("dataset_id", "sha256", name="uq_img_dataset_sha"),
        CheckConstraint("status IN ('activa','excluida')", name="ck_img_status"),
        CheckConstraint("partition IS NULL OR partition IN ('entrenamiento','validacion','prueba')", name="ck_img_partition"),
    )


class MetadataChange(Base):
    """Historial de cambios de metadatos (valor anterior y nuevo por campo)."""

    __tablename__ = "metadata_changes"
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    entity: Mapped[str] = mapped_column(String(20), index=True)       # dataset | imagen
    entity_id: Mapped[str] = mapped_column(String(40), index=True)
    field: Mapped[str] = mapped_column(String(60))
    old_value: Mapped[str | None] = mapped_column(Text)
    new_value: Mapped[str | None] = mapped_column(Text)
    reason: Mapped[str | None] = mapped_column(Text)
    user_id: Mapped[int | None] = mapped_column(ForeignKey("users.id"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), index=True)


# --------------------------------------------------------------------------- entrenamiento anidado
class HydroDataset(Base):
    """Serie hidrométrica (caudal en m³/s) semanal o mensual. El archivo vive en ``DATASETS_DIR``."""

    __tablename__ = "hydro_datasets"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(200), unique=True)
    organization: Mapped[str | None] = mapped_column(String(200))
    url: Mapped[str | None] = mapped_column(String(500))
    license: Mapped[str | None] = mapped_column(String(200))
    frequency: Mapped[str] = mapped_column(String(4))            # W | MS
    unit: Mapped[str] = mapped_column(String(20), default="m3/s")
    file_path: Mapped[str] = mapped_column(String(300))
    sha256: Mapped[str] = mapped_column(String(64))
    n_rows: Mapped[int] = mapped_column(Integer)
    stations: Mapped[list] = mapped_column(JSONType, default=list)
    date_start: Mapped[date | None] = mapped_column(Date)
    date_end: Mapped[date | None] = mapped_column(Date)
    is_synthetic: Mapped[bool] = mapped_column(Boolean, default=False)
    quality: Mapped[dict] = mapped_column(JSONType, default=dict)
    created_by: Mapped[int | None] = mapped_column(ForeignKey("users.id"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    __table_args__ = (CheckConstraint("frequency IN ('W','MS')", name="ck_hydro_freq"),)


class NestedRun(Base):
    """Ejecución de validación cruzada anidada 5×3 (configuración, estado y resultados)."""

    __tablename__ = "nested_runs"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    run_id: Mapped[str] = mapped_column(String(36), unique=True, index=True)
    user_id: Mapped[int | None] = mapped_column(ForeignKey("users.id"))
    username: Mapped[str | None] = mapped_column(String(60))
    roles: Mapped[str | None] = mapped_column(String(200))
    source: Mapped[str] = mapped_column(String(10))
    dataset_id: Mapped[int] = mapped_column(Integer)
    dataset_sha256: Mapped[str | None] = mapped_column(String(64))
    task: Mapped[str] = mapped_column(String(20))
    target: Mapped[str] = mapped_column(String(40))
    horizon: Mapped[int] = mapped_column(Integer)
    models: Mapped[list] = mapped_column(JSONType, default=list)
    seed: Mapped[int] = mapped_column(Integer)
    trials: Mapped[int] = mapped_column(Integer)
    outer_splits: Mapped[int] = mapped_column(Integer, default=5)
    inner_splits: Mapped[int] = mapped_column(Integer, default=3)
    primary_metric: Mapped[str] = mapped_column(String(20))
    config: Mapped[dict] = mapped_column(JSONType, default=dict)
    config_hash: Mapped[str] = mapped_column(String(64), index=True)
    status: Mapped[str] = mapped_column(String(12), default="queued", index=True)
    folds_done: Mapped[int] = mapped_column(Integer, default=0)
    summary: Mapped[dict] = mapped_column(JSONType, default=dict)
    results_path: Mapped[str | None] = mapped_column(String(300))
    log_path: Mapped[str | None] = mapped_column(String(300))
    versions: Mapped[dict] = mapped_column(JSONType, default=dict)
    error: Mapped[str | None] = mapped_column(Text)
    pid: Mapped[int | None] = mapped_column(Integer)
    is_synthetic: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    __table_args__ = (
        CheckConstraint("status IN ('queued','running','completed','failed','cancelled')", name="ck_nested_status"),
        CheckConstraint("task IN ('clasificacion','regresion')", name="ck_nested_task"),
    )


class ProtocolRun(Base):
    """Ejecución del protocolo 70/15/15 (partición cronológica con purga, CV expansiva, TPE, prueba única)."""

    __tablename__ = "protocol_runs"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    run_id: Mapped[str] = mapped_column(String(36), unique=True, index=True)
    user_id: Mapped[int | None] = mapped_column(ForeignKey("users.id"))
    username: Mapped[str | None] = mapped_column(String(60))
    roles: Mapped[str | None] = mapped_column(String(200))
    input_version_id: Mapped[int] = mapped_column(ForeignKey("dataset_versions.id"))
    target_version_id: Mapped[int | None] = mapped_column(ForeignKey("dataset_versions.id"))
    data_sha256: Mapped[str | None] = mapped_column(String(64))       # huellas de las versiones de entrada y objetivo
    horizon: Mapped[int] = mapped_column(Integer)
    models: Mapped[list] = mapped_column(JSONType, default=list)
    seed: Mapped[int] = mapped_column(Integer, default=42)
    config: Mapped[dict] = mapped_column(JSONType, default=dict)
    config_hash: Mapped[str] = mapped_column(String(64), index=True)
    status: Mapped[str] = mapped_column(String(12), default="queued", index=True)
    summary: Mapped[dict] = mapped_column(JSONType, default=dict)
    run_dir: Mapped[str | None] = mapped_column(String(300))
    versions: Mapped[dict] = mapped_column(JSONType, default=dict)
    error: Mapped[str | None] = mapped_column(Text)
    pid: Mapped[int | None] = mapped_column(Integer)
    is_synthetic: Mapped[bool] = mapped_column(Boolean, default=False)
    is_smoke: Mapped[bool] = mapped_column(Boolean, default=False)   # presupuesto mínimo: sin valor experimental
    model_version_id: Mapped[int | None] = mapped_column(ForeignKey("model_versions.id"))   # ganador registrado
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    __table_args__ = (
        CheckConstraint("status IN ('queued','running','completed','failed','cancelled')", name="ck_protocol_status"),
        CheckConstraint("horizon BETWEEN 1 AND 12", name="ck_protocol_horizon"),
    )


class NestedEvaluation(Base):
    """Registro de una evaluación (Fase 3) ligado a la ejecución anidada; no modifica la ejecución."""

    __tablename__ = "nested_evaluations"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    run_id: Mapped[str] = mapped_column(String(36), ForeignKey("nested_runs.run_id"), index=True)
    dataset_sha256: Mapped[str | None] = mapped_column(String(64))
    config: Mapped[dict] = mapped_column(JSONType, default=dict)
    config_key: Mapped[str] = mapped_column(String(64), index=True)
    results: Mapped[dict] = mapped_column(JSONType, default=dict)
    statistical_methods: Mapped[str | None] = mapped_column(Text)
    exploratory: Mapped[bool] = mapped_column(Boolean, default=False)
    is_synthetic: Mapped[bool] = mapped_column(Boolean, default=False)
    versions: Mapped[dict] = mapped_column(JSONType, default=dict)
    user_id: Mapped[int | None] = mapped_column(ForeignKey("users.id"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


# --------------------------------------------------------------------------- visión (rama opcional)
class VisionModel(Base):
    """Checkpoint de visión registrado por el servidor (state_dict firmado; arquitectura definida en código)."""

    __tablename__ = "vision_models"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(160), unique=True)
    arch: Mapped[str] = mapped_column(String(40))
    task: Mapped[str] = mapped_column(String(20), default="clasificacion")
    classes: Mapped[list] = mapped_column(JSONType, default=list)
    transform: Mapped[dict] = mapped_column(JSONType, default=dict)
    extra: Mapped[dict] = mapped_column(JSONType, default=dict)
    file_path: Mapped[str] = mapped_column(String(300))
    sha256: Mapped[str] = mapped_column(String(64))
    provenance: Mapped[dict] = mapped_column(JSONType, default=dict)
    is_synthetic: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ImageExplanation(Base):
    __tablename__ = "image_explanations"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    explanation_id: Mapped[str] = mapped_column(String(64), index=True)
    run_id: Mapped[str] = mapped_column(String(64))
    image_uid: Mapped[str] = mapped_column(String(36), index=True)
    model_id: Mapped[int] = mapped_column(ForeignKey("vision_models.id"))
    method: Mapped[str] = mapped_column(String(20))
    target: Mapped[int] = mapped_column(Integer)
    layer: Mapped[str | None] = mapped_column(String(120))
    status: Mapped[str] = mapped_column(String(20))
    meta: Mapped[dict] = mapped_column(JSONType, default=dict)
    user_id: Mapped[int | None] = mapped_column(ForeignKey("users.id"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ReferenceMask(Base):
    """Máscara de REFERENCIA (ground truth) suministrada por una fuente independiente."""

    __tablename__ = "reference_masks"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    image_uid: Mapped[str] = mapped_column(String(36), index=True)
    file_path: Mapped[str] = mapped_column(String(300))
    sha256: Mapped[str] = mapped_column(String(64))
    source: Mapped[str] = mapped_column(String(300))
    license: Mapped[str | None] = mapped_column(String(200))
    classes: Mapped[dict] = mapped_column(JSONType, default=dict)
    created_by: Mapped[int | None] = mapped_column(ForeignKey("users.id"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


# --------------------------------------------------------------------------- inferencia individual (Fase 6)
class ModelRelease(Base):
    """Versión de modelo registrada para inferencia (nunca se usa «el último» automáticamente)."""

    __tablename__ = "model_releases"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    code: Mapped[str] = mapped_column(String(40), unique=True, index=True)
    model_version_id: Mapped[int] = mapped_column(ForeignKey("model_versions.id"))
    task: Mapped[str] = mapped_column(String(20))
    target: Mapped[str] = mapped_column(String(40))
    horizon: Mapped[int] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(String(20), default="experimental", index=True)
    artifact_sha256: Mapped[str] = mapped_column(String(64))
    signature: Mapped[str] = mapped_column(String(64))
    dataset_version_id: Mapped[int] = mapped_column(Integer)
    dataset_sha256: Mapped[str] = mapped_column(String(64))
    is_synthetic: Mapped[bool] = mapped_column(Boolean, default=False)
    trained_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    certification: Mapped[dict] = mapped_column(JSONType, default=dict)
    notes: Mapped[str | None] = mapped_column(Text)
    approved_by: Mapped[int | None] = mapped_column(ForeignKey("users.id"))
    approved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    __table_args__ = (CheckConstraint("status IN ('aprobado','experimental','obsoleto')", name="ck_release_status"),)


class SeverityRule(Base):
    """Regla de severidad versionada (categoría de visualización con fuente documentada; no es aviso oficial)."""

    __tablename__ = "severity_rules"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    rule_set: Mapped[str] = mapped_column(String(60), index=True)
    rule_id: Mapped[str] = mapped_column(String(60))
    version: Mapped[str] = mapped_column(String(20))
    task: Mapped[str] = mapped_column(String(20))
    variable: Mapped[str] = mapped_column(String(60))
    operator: Mapped[str] = mapped_column(String(4))
    threshold: Mapped[float] = mapped_column(Float)
    category: Mapped[str] = mapped_column(String(40))
    rank: Mapped[int] = mapped_column(Integer)
    unit: Mapped[str] = mapped_column(String(30))
    scope: Mapped[dict] = mapped_column(JSONType, default=dict)
    source: Mapped[str] = mapped_column(Text)
    responsible: Mapped[str] = mapped_column(String(160))
    approved_at: Mapped[date | None] = mapped_column(Date)
    valid_from: Mapped[date | None] = mapped_column(Date)
    valid_to: Mapped[date | None] = mapped_column(Date)
    warnings: Mapped[str | None] = mapped_column(Text)
    __table_args__ = (UniqueConstraint("rule_set", "rule_id", "version", name="uq_rule_version"),
                      CheckConstraint("operator IN ('<=','<','>=','>')", name="ck_rule_op"))


class InferenceRecord(Base):
    __tablename__ = "inference_records"
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    inference_id: Mapped[str] = mapped_column(String(36), unique=True, index=True)
    user_id: Mapped[int | None] = mapped_column(ForeignKey("users.id"))
    roles: Mapped[str | None] = mapped_column(String(200))
    release_id: Mapped[int] = mapped_column(ForeignKey("model_releases.id"))
    task: Mapped[str] = mapped_column(String(20))
    target: Mapped[str] = mapped_column(String(40))
    horizon: Mapped[int] = mapped_column(Integer)
    station: Mapped[str] = mapped_column(String(20))
    ref_date: Mapped[date] = mapped_column(Date)
    input_hash: Mapped[str] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(20))
    record: Mapped[dict] = mapped_column(JSONType, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), index=True)


# --------------------------------------------------------------------------- ML
class Experiment(Base):
    __tablename__ = "experiments"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(160))
    task: Mapped[str] = mapped_column(String(20))  # regresion | clasificacion
    horizon: Mapped[int] = mapped_column(Integer)
    dataset_version_id: Mapped[int] = mapped_column(ForeignKey("dataset_versions.id"))
    config: Mapped[dict] = mapped_column(JSONType, default=dict)
    status: Mapped[str] = mapped_column(String(20), default="PENDIENTE", index=True)
    progress: Mapped[float] = mapped_column(Float, default=0.0)
    message: Mapped[str | None] = mapped_column(Text)
    results_path: Mapped[str | None] = mapped_column(String(500))
    summary: Mapped[dict] = mapped_column(JSONType, default=dict)
    mlflow_experiment: Mapped[str | None] = mapped_column(String(120))
    created_by: Mapped[int | None] = mapped_column(ForeignKey("users.id"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    __table_args__ = (
        CheckConstraint("task IN ('regresion','clasificacion')", name="ck_exp_task"),
        CheckConstraint("horizon BETWEEN 1 AND 12", name="ck_exp_horizon"),
    )


class MLModel(Base):
    __tablename__ = "models"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(120))
    algorithm: Mapped[str] = mapped_column(String(40))
    family: Mapped[str] = mapped_column(String(20))  # individual | hibrido
    task: Mapped[str] = mapped_column(String(20))
    horizon: Mapped[int] = mapped_column(Integer)
    __table_args__ = (UniqueConstraint("algorithm", "task", "horizon", name="uq_model_key"),)
    versions: Mapped[list[ModelVersion]] = relationship(back_populates="model", lazy="selectin")


class ModelVersion(Base):
    __tablename__ = "model_versions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    model_id: Mapped[int] = mapped_column(ForeignKey("models.id", ondelete="CASCADE"), index=True)
    experiment_id: Mapped[int] = mapped_column(ForeignKey("experiments.id", ondelete="CASCADE"))
    version: Mapped[int] = mapped_column(Integer)
    artifact_path: Mapped[str] = mapped_column(String(500))
    sha256: Mapped[str] = mapped_column(String(64))
    stage: Mapped[str] = mapped_column(String(20), default="candidato", index=True)
    is_winner: Mapped[bool] = mapped_column(Boolean, default=False)
    selection_score: Mapped[float | None] = mapped_column(Float)
    train_time_s: Mapped[float | None] = mapped_column(Float)
    infer_time_ms: Mapped[float | None] = mapped_column(Float)
    mlflow_run_id: Mapped[str | None] = mapped_column(String(64))
    feature_names: Mapped[list] = mapped_column(JSONType, default=list)
    extra: Mapped[dict] = mapped_column(JSONType, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    model: Mapped[MLModel] = relationship(back_populates="versions", lazy="joined")
    __table_args__ = (
        UniqueConstraint("model_id", "version", name="uq_model_version"),
        CheckConstraint("stage IN ('candidato','produccion','archivado')", name="ck_mv_stage"),
    )


class Hyperparameter(Base):
    __tablename__ = "hyperparameters"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    model_version_id: Mapped[int] = mapped_column(ForeignKey("model_versions.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(80))
    value: Mapped[str] = mapped_column(Text)


class Metric(Base):
    __tablename__ = "metrics"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    model_version_id: Mapped[int] = mapped_column(ForeignKey("model_versions.id", ondelete="CASCADE"), index=True)
    split: Mapped[str] = mapped_column(String(20))  # cv | prueba | entrenamiento
    name: Mapped[str] = mapped_column(String(60))
    value: Mapped[float | None] = mapped_column(Float)
    ci_low: Mapped[float | None] = mapped_column(Float)
    ci_high: Mapped[float | None] = mapped_column(Float)


class Prediction(Base):
    __tablename__ = "predictions"
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    model_version_id: Mapped[int] = mapped_column(ForeignKey("model_versions.id"), index=True)
    user_id: Mapped[int | None] = mapped_column(ForeignKey("users.id"))
    station_id: Mapped[int] = mapped_column(ForeignKey("stations.id"), index=True)
    ref_date: Mapped[date] = mapped_column(Date)
    target_date: Mapped[date] = mapped_column(Date, index=True)
    task: Mapped[str] = mapped_column(String(20))
    horizon: Mapped[int] = mapped_column(Integer)
    input_features: Mapped[dict] = mapped_column(JSONType)
    value: Mapped[float] = mapped_column(Float)
    probability: Mapped[float | None] = mapped_column(Float)
    interval_low: Mapped[float | None] = mapped_column(Float)
    interval_high: Mapped[float | None] = mapped_column(Float)
    alert_level: Mapped[str] = mapped_column(String(20))
    observed: Mapped[float | None] = mapped_column(Float)
    batch_id: Mapped[str | None] = mapped_column(String(64), index=True)
    correlation_id: Mapped[str | None] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), index=True)
    explanation: Mapped[Explanation | None] = relationship(back_populates="prediction", uselist=False, lazy="selectin")


class Explanation(Base):
    __tablename__ = "explanations"
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    prediction_id: Mapped[int] = mapped_column(ForeignKey("predictions.id", ondelete="CASCADE"), unique=True)
    method: Mapped[str] = mapped_column(String(40))
    contributions: Mapped[dict] = mapped_column(JSONType)
    text: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    prediction: Mapped[Prediction] = relationship(back_populates="explanation")


class Deployment(Base):
    __tablename__ = "deployments"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    model_version_id: Mapped[int] = mapped_column(ForeignKey("model_versions.id"))
    previous_version_id: Mapped[int | None] = mapped_column(ForeignKey("model_versions.id"))
    action: Mapped[str] = mapped_column(String(20))  # promover | revertir | retirar
    reason: Mapped[str | None] = mapped_column(Text)
    user_id: Mapped[int | None] = mapped_column(ForeignKey("users.id"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class DriftReport(Base):
    __tablename__ = "drift_reports"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    model_version_id: Mapped[int] = mapped_column(ForeignKey("model_versions.id"))
    dataset_version_id: Mapped[int] = mapped_column(ForeignKey("dataset_versions.id"))
    results: Mapped[dict] = mapped_column(JSONType)
    alert: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


# --------------------------------------------------------------------------- sistema
class Report(Base):
    __tablename__ = "reports"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    report_type: Mapped[str] = mapped_column(String(30))
    fmt: Mapped[str] = mapped_column(String(10))
    title: Mapped[str] = mapped_column(String(250))
    file_path: Mapped[str] = mapped_column(String(500))
    sha256: Mapped[str] = mapped_column(String(64))
    params: Mapped[dict] = mapped_column(JSONType, default=dict)
    created_by: Mapped[int | None] = mapped_column(ForeignKey("users.id"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    __table_args__ = (
        CheckConstraint("fmt IN ('pdf','docx','xlsx')", name="ck_report_fmt"),
        CheckConstraint(
            "report_type IN ('operacional','gestion','cientifico','auditoria')", name="ck_report_type"
        ),
    )


class AppSetting(Base):
    __tablename__ = "settings"
    key: Mapped[str] = mapped_column(String(80), primary_key=True)
    value: Mapped[dict] = mapped_column(JSONType)
    description: Mapped[str | None] = mapped_column(Text)
    updated_by: Mapped[int | None] = mapped_column(ForeignKey("users.id"))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())


class CatalogItem(Base):
    __tablename__ = "catalog_items"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    catalog: Mapped[str] = mapped_column(String(60), index=True)
    code: Mapped[str] = mapped_column(String(60))
    label: Mapped[str] = mapped_column(String(200))
    extra: Mapped[dict] = mapped_column(JSONType, default=dict)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    __table_args__ = (UniqueConstraint("catalog", "code", name="uq_catalog_code"),)


class Notification(Base):
    __tablename__ = "notifications"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int | None] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    level: Mapped[str] = mapped_column(String(10))  # info | aviso | critico
    title: Mapped[str] = mapped_column(String(200))
    message: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    read_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class Job(Base):
    """Estado de procesos en segundo plano (entrenamiento, importación, reportes)."""

    __tablename__ = "jobs"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    kind: Mapped[str] = mapped_column(String(40))
    status: Mapped[str] = mapped_column(String(20), default="PENDIENTE", index=True)
    progress: Mapped[float] = mapped_column(Float, default=0.0)
    message: Mapped[str | None] = mapped_column(Text)
    ref_id: Mapped[int | None] = mapped_column(Integer)
    user_id: Mapped[int | None] = mapped_column(ForeignKey("users.id"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
