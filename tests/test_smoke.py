import base64
import io

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from api.main import app
from ppe_compliance import LOCATIONS, PPE_LABELS

client = TestClient(app)


def _b64_blank() -> str:
    img = Image.new("RGB", (96, 96), color=(200, 200, 200))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_check_stub():
    r = client.post("/check", json={"image_b64": _b64_blank(), "location_id": "SITE-A1"})
    assert r.status_code == 200
    body = r.json()
    assert set(body["ppe_status"].keys()) == {"helmet", "vest", "gloves"}
    assert body["location_id"] == "SITE-A1"
    for a in body["alerts"]:
        assert a["location_id"] == "SITE-A1"
        assert isinstance(a["missing"], list)


def test_unknown_location_rejected():
    r = client.post("/check", json={"image_b64": _b64_blank(), "location_id": "NOPE"})
    assert r.status_code == 400


def test_label_constants():
    assert len(PPE_LABELS) == 3
    assert len(LOCATIONS) == 6


def test_data_seed_determinism(tmp_path, monkeypatch):
    from ppe_compliance import data as data_mod
    monkeypatch.setattr(data_mod, "PROCESSED", tmp_path)
    monkeypatch.setattr(data_mod, "IMG_DIR", tmp_path / "images")
    monkeypatch.setattr(data_mod, "DATA_DIR", tmp_path)
    df1 = data_mod.make_dataset(n=10, seed=3)
    df2 = data_mod.make_dataset(n=10, seed=3)
    a = df1[list(PPE_LABELS)].to_numpy()
    b = df2[list(PPE_LABELS)].to_numpy()
    assert np.array_equal(a, b)
