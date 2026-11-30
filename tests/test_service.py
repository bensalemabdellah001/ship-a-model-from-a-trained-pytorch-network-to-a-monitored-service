"""Tests for the FastAPI service using TestClient."""


import pytest
from fastapi.testclient import TestClient

from service.app import _load_model_from_bytes, app
from ship_model import FEATURES, load_deliveries, save_artifact, train_model

VALID_PAYLOAD = {
    "distance_km": 4.2,
    "items": 3,
    "hour": 18,
    "driver_rating": 4.8,
    "traffic_index": 0.7,
    "rain": 1,
}


@pytest.fixture(scope="module")
def client():
    X, y = load_deliveries(n=400, seed=42)
    model, _ = train_model(X[:320], y[:320], seed=0)
    blob = save_artifact(model, {"version": "test"})
    _load_model_from_bytes(blob)
    return TestClient(app)


class TestHealth:
    def test_health_200(self, client):
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json() == {"status": "ok"}


class TestPredict:
    def test_valid_request_200(self, client):
        r = client.post("/predict", json={"payload": VALID_PAYLOAD})
        assert r.status_code == 200
        body = r.json()
        assert "probability" in body
        assert 0.0 <= body["probability"] <= 1.0

    def test_missing_field_422(self, client):
        payload = {k: v for k, v in VALID_PAYLOAD.items() if k != "rain"}
        r = client.post("/predict", json={"payload": payload})
        assert r.status_code == 422
        detail = r.json()["detail"]
        assert any("missing: rain" in e for e in detail)

    def test_out_of_range_422(self, client):
        r = client.post("/predict", json={"payload": {**VALID_PAYLOAD, "distance_km": -1}})
        assert r.status_code == 422
        assert any("out of range: distance_km" in e for e in r.json()["detail"])

    def test_bool_value_422(self, client):
        r = client.post("/predict", json={"payload": {**VALID_PAYLOAD, "rain": True}})
        assert r.status_code == 422

    def test_unknown_field_422(self, client):
        r = client.post("/predict", json={"payload": {**VALID_PAYLOAD, "tip": 5}})
        assert r.status_code == 422
        assert any("unknown field: tip" in e for e in r.json()["detail"])

    def test_multiple_errors_all_returned(self, client):
        r = client.post("/predict", json={"payload": {"distance_km": -1, "items": 2.5}})
        assert r.status_code == 422
        detail = r.json()["detail"]
        assert len(detail) > 1

    def test_probability_is_float(self, client):
        r = client.post("/predict", json={"payload": VALID_PAYLOAD})
        assert isinstance(r.json()["probability"], float)

    def test_deterministic(self, client):
        r1 = client.post("/predict", json={"payload": VALID_PAYLOAD})
        r2 = client.post("/predict", json={"payload": VALID_PAYLOAD})
        assert r1.json()["probability"] == r2.json()["probability"]


class TestDrift:
    def test_drift_200(self, client):
        X, _ = load_deliveries(n=100, seed=12, winter=1.0)
        r = client.post("/drift", json={"rows": X.tolist()})
        assert r.status_code == 200
        body = r.json()
        assert "psi" in body
        assert "drifted" in body
        assert set(body["psi"].keys()) == set(FEATURES)

    def test_wrong_feature_count_422(self, client):
        r = client.post("/drift", json={"rows": [[1.0, 2.0]]})
        assert r.status_code == 422

    def test_drifted_list_is_list(self, client):
        X, _ = load_deliveries(n=100, seed=11)
        r = client.post("/drift", json={"rows": X.tolist()})
        assert isinstance(r.json()["drifted"], list)

    def test_winter_data_shows_drift(self, client):
        X, _ = load_deliveries(n=500, seed=12, winter=1.0)
        r = client.post("/drift", json={"rows": X.tolist()})
        assert r.status_code == 200
        assert len(r.json()["drifted"]) > 0
