# -*- coding: utf-8 -*-
"""
API tests (run with pytest from the server directory):

    python -m pytest tests/test_api.py -v

They use FastAPI's in-process TestClient, so no separate server is needed.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi.testclient import TestClient  # noqa: E402
from app.main import app  # noqa: E402

client = TestClient(app)

LYSOZYME = ("KVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQINSR"
            "WWCNDGRTPGSRNLCNIPCSALLSSDITASVNCAKKIVSDGNGMNAWVAWRNRCKGTDV"
            "QAWIRGCRL")  # hen egg-white lysozyme C, pI ~ 11


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["backend"] in ("int8", "fp32")


def test_predict_basic():
    r = client.post("/predict", json={"sequence": LYSOZYME})
    assert r.status_code == 200
    b = r.json()
    assert b["status"] == "ok"
    assert b["sequence_length"] == len(LYSOZYME)
    # lysozyme is strongly basic
    assert b["pI"] > 9.5
    assert abs(b["pI"] - (b["baseline_pI"] + b["residual"])) < 1e-9
    assert b["residue_counts"]["K"] == LYSOZYME.count("K")


def test_predict_id_echo_and_lowercase():
    r = client.post("/predict", json={"id": "prot-1", "sequence": "mkdkl"})
    assert r.status_code == 200
    assert r.json()["id"] == "prot-1"
    r2 = client.post("/predict", json={"sequence": "MKDkL"})
    assert r2.json()["pI"] == r.json()["pI"]


def test_illegal_character():
    r = client.post("/predict", json={"sequence": "ACDE123"})
    assert r.status_code == 400
    assert "character" in r.json()["detail"]


def test_empty_after_strip():
    r = client.post("/predict", json={"sequence": "   "})
    assert r.status_code == 400  # passes pydantic, rejected by validation
    assert "empty" in r.json()["detail"]


def test_too_long():
    r = client.post("/predict", json={"sequence": "A" * 10001})
    assert r.status_code == 400
    assert "too long" in r.json()["detail"]


def test_batch_with_one_bad():
    r = client.post("/batch_predict", json={"sequences": [
        {"id": "a", "sequence": LYSOZYME},
        {"id": "b", "sequence": "AC9"},
        {"id": "c", "sequence": "MKDKL"},
    ]})
    assert r.status_code == 200
    b = r.json()
    assert b["n"] == 3 and b["n_ok"] == 2 and b["n_error"] == 1
    by_id = {x["id"]: x for x in b["results"]}
    assert by_id["a"]["status"] == "ok" and by_id["a"]["pI"] > 9.5
    assert by_id["b"]["status"] == "error"
    assert by_id["c"]["status"] == "ok"
