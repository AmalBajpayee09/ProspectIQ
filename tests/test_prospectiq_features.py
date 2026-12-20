"""Integration tests for the two added campaign-planning endpoints."""
import pytest
from fastapi.testclient import TestClient

from api.main import app
from tests.test_api import SAMPLE_CUSTOMER


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as client:
        assert client.get("/ready").json()["model_loaded"], "Run python -m src.bootstrap"
        yield client


def test_what_if_same_setting_has_zero_delta(client):
    response = client.post("/what-if", json={"customer": SAMPLE_CUSTOMER, "changes": {"contact": SAMPLE_CUSTOMER["contact"]}})
    assert response.status_code == 200
    result = response.json()
    assert result["delta_percentage_points"] == 0
    assert result["baseline"] == result["scenario"]


def test_what_if_matches_independent_predictions(client):
    changes = {"contact": "telephone", "month": "nov"}
    response = client.post("/what-if", json={"customer": SAMPLE_CUSTOMER, "changes": changes})
    assert response.status_code == 200
    result = response.json()
    before = client.post("/predict", json=SAMPLE_CUSTOMER).json()
    after = client.post("/predict", json={**SAMPLE_CUSTOMER, **changes}).json()
    assert result["baseline"]["probability_of_subscription"] == before["probability_of_subscription"]
    assert result["scenario"]["probability_of_subscription"] == after["probability_of_subscription"]
    expected = 100 * (after["probability_of_subscription"] - before["probability_of_subscription"])
    assert result["delta_percentage_points"] == pytest.approx(expected, abs=0.011)


@pytest.mark.parametrize("changes,status", [({}, 400), ({"age": 40}, 422), ({"contact": "invalid"}, 422), ({"campaign": 0}, 422)])
def test_what_if_validates_changes(client, changes, status):
    assert client.post("/what-if", json={"customer": SAMPLE_CUSTOMER, "changes": changes}).status_code == status


def test_prioritize_ranks_and_limits_ties_stably(client):
    customers = [SAMPLE_CUSTOMER, {**SAMPLE_CUSTOMER, "poutcome": "success"}, SAMPLE_CUSTOMER]
    response = client.post("/prioritize", json={"customers": customers, "capacity": 2})
    assert response.status_code == 200
    ranked = response.json()["ranked"]
    assert [x["rank"] for x in ranked] == [1, 2, 3]
    assert [x["selected"] for x in ranked] == [True, True, False]
    scores = [x["probability_of_subscription"] for x in ranked]
    assert scores == sorted(scores, reverse=True)
    indices = [x["input_index"] for x in ranked]
    assert indices.index(0) < indices.index(2)


def test_prioritize_validation(client):
    assert client.post("/prioritize", json={"customers": [SAMPLE_CUSTOMER], "capacity": 2}).status_code == 400
    assert client.post("/prioritize", json={"customers": [], "capacity": 1}).status_code == 422
    assert client.post("/prioritize", json={"customers": [SAMPLE_CUSTOMER], "capacity": 0}).status_code == 422


def test_planning_api_key_when_configured(client, monkeypatch):
    monkeypatch.setenv("API_KEY", "test-only")
    assert client.post("/what-if", json={"customer": SAMPLE_CUSTOMER, "changes": {"month": "nov"}}).status_code == 401
    assert client.post("/prioritize", json={"customers": [SAMPLE_CUSTOMER], "capacity": 1}, headers={"X-API-Key": "test-only"}).status_code == 200


def test_packaged_tree_shap_drivers(client):
    # Initialize explicitly so this test is independent of background timing.
    import shap
    app.state.explainer = shap.TreeExplainer(app.state.model)
    response = client.post("/predict", json=SAMPLE_CUSTOMER)
    assert response.status_code == 200
    drivers = response.json()["top_drivers"]
    assert len(drivers) == 3
    assert all("feature" in driver and "impact" in driver for driver in drivers)
