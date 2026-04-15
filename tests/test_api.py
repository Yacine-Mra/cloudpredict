import json
import pytest
from app.main import app

@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client

class TestHealthEndpoint:
    def test_health_returns_200(self, client):
        assert client.get("/health").status_code == 200
    def test_health_returns_json(self, client):
        data = client.get("/health").get_json()
        assert data is not None and data["status"] == "ok"
    def test_health_contains_service_info(self, client):
        data = client.get("/health").get_json()
        assert data["service"] == "cloudpredict-api"
        assert "version" in data and "model_status" in data

class TestPredictEndpoint:
    def test_predict_with_dict_features(self, client):
        payload = {"features": {"MedInc":8.3252,"HouseAge":41.0,"AveRooms":6.984,"AveBedrms":1.024,"Population":322.0,"AveOccup":2.556,"Latitude":37.88,"Longitude":-122.23}}
        r = client.post("/predict", data=json.dumps(payload), content_type="application/json")
        assert r.status_code == 200
        data = r.get_json()
        assert "prediction" in data and isinstance(data["prediction"], float)
    def test_predict_with_list_features(self, client):
        payload = {"features": [8.3252, 41.0, 6.984, 1.024, 322.0, 2.556, 37.88, -122.23]}
        r = client.post("/predict", data=json.dumps(payload), content_type="application/json")
        assert r.status_code == 200
        assert isinstance(r.get_json()["prediction"], float)
    def test_predict_missing_features(self, client):
        r = client.post("/predict", data=json.dumps({}), content_type="application/json")
        assert r.status_code == 422
    def test_predict_wrong_feature_count(self, client):
        r = client.post("/predict", data=json.dumps({"features": [1.0, 2.0, 3.0]}), content_type="application/json")
        assert r.status_code == 422
    def test_predict_missing_feature_key(self, client):
        r = client.post("/predict", data=json.dumps({"features": {"MedInc": 8.3252, "HouseAge": 41.0}}), content_type="application/json")
        assert r.status_code == 422
    def test_predict_wrong_content_type(self, client):
        r = client.post("/predict", data="not json", content_type="text/plain")
        assert r.status_code == 415
    def test_predict_returns_latency(self, client):
        payload = {"features": [8.3252, 41.0, 6.984, 1.024, 322.0, 2.556, 37.88, -122.23]}
        r = client.post("/predict", data=json.dumps(payload), content_type="application/json")
        assert "latency_ms" in r.get_json()

class TestMetricsEndpoint:
    def test_metrics_returns_200(self, client):
        assert client.get("/metrics").status_code == 200
    def test_metrics_contains_prometheus_data(self, client):
        content = client.get("/metrics").data.decode("utf-8")
        assert "cloudpredict_prediction_total" in content
        assert "cloudpredict_app_info" in content

class TestInfoEndpoint:
    def test_info_returns_200(self, client):
        assert client.get("/info").status_code == 200
    def test_info_contains_features(self, client):
        data = client.get("/info").get_json()
        assert "features" in data and len(data["features"]) == 8
    def test_info_contains_endpoints(self, client):
        assert "endpoints" in client.get("/info").get_json()

class TestRootEndpoint:
    def test_root_returns_200(self, client):
        assert client.get("/").status_code == 200
    def test_root_contains_message(self, client):
        assert "message" in client.get("/").get_json()
