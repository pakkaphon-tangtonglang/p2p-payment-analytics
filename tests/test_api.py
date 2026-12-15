"""API contract (PLAN Verification): 200 with P(late) in [0, 1] and median >= 0; bad input 422."""

import json
from collections.abc import Iterator

import pytest
from api.main import app, load_bundle
from fastapi.testclient import TestClient

from tests.serving_fake import fake_bundle, request


@pytest.fixture
def client() -> Iterator[TestClient]:
    app.dependency_overrides[load_bundle] = fake_bundle
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def test_health(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["landmarks"] == {"L0": "cox", "L1": "lognormal", "L2": "weibull"}


def test_predict_contract(client: TestClient) -> None:
    response = client.post("/predict", json=request(vendor="V1", days_open_today=200.0))
    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["p_slow"] <= 1.0
    assert body["median_days"] is None or body["median_days"] >= 0.0
    assert body["alarm"] is None  # L0 threshold 1.0: the alarm can never fire
    assert body["reasons"][0]["feature"] == "vendor_slow_rate"
    assert body["rule_hits"][0].startswith("d:")


@pytest.mark.parametrize(
    "body",
    [
        request(landmark="L9"),
        request(item_category="Consignment"),
        request(landmark="L2"),  # IR weekday missing
        {"landmark": "L0"},
    ],
)
def test_bad_requests_get_422(client: TestClient, body: dict[str, object]) -> None:
    assert client.post("/predict", json=body).status_code == 422


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity"])
def test_non_finite_numbers_get_422_not_500(client: TestClient, token: str) -> None:
    # a complete request, so only the non-finite number can be the reason for the 422
    body = json.dumps(request()).replace('"value_eur": 100.0', '"value_eur": ' + token)
    assert token in body
    response = client.post("/predict", content=body, headers={"content-type": "application/json"})
    assert response.status_code == 422


def test_422_does_not_echo_the_input(client: TestClient) -> None:
    response = client.post("/predict", json=request(vendor="v" * 5000))
    assert response.status_code == 422
    assert "v" * 5000 not in response.text


def test_whole_numbers_are_accepted_for_decimal_fields(client: TestClient) -> None:
    # strict mode is on for yes/no and count fields only: 100 must still work for value_eur
    assert client.post("/predict", json=request(value_eur=100)).status_code == 200


def test_health_names_the_bundle(client: TestClient) -> None:
    body = client.get("/health").json()
    assert len(body["bundle_sha256"]) == 64
