"""Con ALLOW_SYNTHETIC=0 (operación normal) la plataforma no muestra ni usa datos semilla sintéticos:
no se pueden cargar, entrenar, ejecutar anidados ni promover modelos sobre ellos, y las listas los ocultan."""
from __future__ import annotations

import pytest

from tests.conftest import H

API = "/api/v1"


@pytest.fixture
def solo_reales(monkeypatch):
    import backend.services.datasets as ds
    monkeypatch.setattr(ds, "synthetic_allowed", lambda: False)


def test_sinteticos_visibles_pero_no_ejecutables(client, tokens, solo_reales):
    h = H(tokens["superadmin"])
    ds = client.get(f"{API}/datasets", headers=h).json()
    assert all(d["ejecutable"] is (not d["is_synthetic"]) for d in ds)
    assert client.get(f"{API}/datasets/seed/status", headers=h).json()["habilitado"] is False
    for e in client.get(f"{API}/experiments", headers=h).json():
        assert e["ejecutable"] is (not e["sintetico"])
    nd = client.get(f"{API}/nested/datasets", headers=h).json()
    for v in nd["spi"] + nd["caudal"]:
        assert v["ejecutable"] is (not v["sintetico"]) and (v["ejecutable"] or "no ejecutable" in v["nombre"])
    synth = [d["id"] for d in ds if d["is_synthetic"]]
    if synth:
        assert client.post(f"{API}/datasets/{synth[0]}/activate", headers=h).status_code == 409


def test_no_se_cargan_ni_entrenan_sinteticos(client, tokens, solo_reales):
    h = H(tokens["superadmin"])
    r = client.post(f"{API}/datasets/seed", headers=h)
    assert r.status_code == 403 and "SINTÉTICOS" in r.json()["detail"]
    assert client.post(f"{API}/nested/hydro/seed", headers=h).status_code == 403
    from backend.core.database import session_scope
    from backend.models.entities import Dataset
    with session_scope() as db:
        synth = [v.id for d in db.query(Dataset).filter(Dataset.is_synthetic.is_(True)) for v in d.versions]
    if synth:
        r = client.post(f"{API}/nested/check", json={"source": "spi", "dataset_id": synth[0], "task": "regresion", "horizon": 1}, headers=h)
        assert r.status_code == 409


def test_promover_modelo_sintetico_bloqueado(client, tokens, solo_reales):
    from fastapi import HTTPException

    from backend.core.database import session_scope
    from backend.models.entities import Dataset, DatasetVersion, Experiment, ModelVersion
    from backend.services import mlops
    with session_scope() as db:
        mv = (db.query(ModelVersion).join(Experiment, Experiment.id == ModelVersion.experiment_id)
              .join(DatasetVersion, DatasetVersion.id == Experiment.dataset_version_id).join(Dataset, Dataset.id == DatasetVersion.dataset_id)
              .filter(Dataset.is_synthetic.is_(True), ModelVersion.stage != "produccion").first())
        if mv is None:
            pytest.skip("No hay versiones de modelo sintéticas fuera de producción en la BD de prueba")
        user = db.query(__import__("backend.models.entities", fromlist=["User"]).User).first()
        with pytest.raises(HTTPException) as e:
            mlops.promote(db, mv.id, user, "prueba")
        assert e.value.status_code == 409
