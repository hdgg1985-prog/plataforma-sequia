"""Esquemas Pydantic de entrada/salida (validación de entradas de la API)."""
from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, EmailStr, Field, field_validator

Task = Literal["regresion", "clasificacion"]


class LoginIn(BaseModel):
    username: str = Field(min_length=3, max_length=60)
    password: str = Field(min_length=1, max_length=200)


class ChangePasswordIn(BaseModel):
    current_password: str
    new_password: str = Field(min_length=8, max_length=200)


class ForgotIn(BaseModel):
    username: str


class ResetIn(BaseModel):
    token: str = Field(min_length=20, max_length=200)
    new_password: str = Field(min_length=8, max_length=200)


class UserCreate(BaseModel):
    username: str = Field(pattern=r"^[a-zA-Z0-9_.-]{3,60}$")
    email: EmailStr
    full_name: str = Field(min_length=3, max_length=160)
    password: str = Field(min_length=8, max_length=200)
    roles: list[str] = Field(default_factory=lambda: ["consulta"])


class UserUpdate(BaseModel):
    email: EmailStr | None = None
    full_name: str | None = Field(default=None, min_length=3, max_length=160)
    is_active: bool | None = None
    roles: list[str] | None = None


class ProfileIn(BaseModel):
    position: str | None = Field(default=None, max_length=120)
    institution: str | None = Field(default=None, max_length=160)
    phone: str | None = Field(default=None, max_length=40)
    preferences: dict | None = None


class RoleIn(BaseModel):
    code: str = Field(pattern=r"^[a-z_]{3,40}$")
    name: str = Field(min_length=3, max_length=80)
    description: str | None = None
    permissions: list[str] = Field(default_factory=list)


class RolePermsIn(BaseModel):
    permissions: list[str]


class ExperimentIn(BaseModel):
    task: Task = "regresion"
    horizon: int = Field(default=1, ge=1, le=6)
    dataset_version_id: int | None = None
    name: str | None = Field(default=None, max_length=160)
    n_trials: int | None = Field(default=None, ge=2, le=200)
    cv_splits: int | None = Field(default=None, ge=3, le=10)
    test_start: date | None = None
    loso: bool = True
    nested_cv: bool = False


class PredictItem(BaseModel):
    station_code: str = Field(pattern=r"^[A-Za-z]{2,10}$")
    ref_date: date


class PredictIn(BaseModel):
    task: Task = "regresion"
    horizon: int = Field(default=1, ge=1, le=6)
    items: list[PredictItem] = Field(default_factory=list, max_length=500)
    explain: bool = True

    @field_validator("items")
    @classmethod
    def no_dupes(cls, v):
        keys = [(i.station_code.upper(), i.ref_date) for i in v]
        if len(keys) != len(set(keys)):
            raise ValueError("Hay pares (estación, fecha) duplicados")
        return v


class ModelActionIn(BaseModel):
    reason: str | None = Field(default=None, max_length=500)


class RollbackIn(ModelActionIn):
    task: Task
    horizon: int = Field(ge=1, le=6)


class ReportIn(BaseModel):
    report_type: Literal["operacional", "gestion", "cientifico", "auditoria"]
    fmt: Literal["pdf", "docx", "xlsx"]
    experiment_id: int | None = None
    days: int = Field(default=30, ge=1, le=3650)


class SettingIn(BaseModel):
    value: dict
    description: str | None = None


class CatalogIn(BaseModel):
    catalog: str = Field(pattern=r"^[a-z_]{3,60}$")
    code: str = Field(min_length=1, max_length=60)
    label: str = Field(min_length=1, max_length=200)
    extra: dict = Field(default_factory=dict)
    is_active: bool = True


class DriftIn(BaseModel):
    task: Task = "regresion"
    horizon: int = Field(default=1, ge=1, le=6)


class PublicImportIn(BaseModel):
    start_year: int = Field(default=1981, ge=1981, le=2030)
    end_year: int = Field(default=2024, ge=1981, le=2030)
    activate: bool = True
