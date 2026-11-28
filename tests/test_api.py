"""HTTP contract tests against a real model artifact."""

from __future__ import annotations


def test_health_reports_a_loaded_model(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_version"]


def test_model_info_exposes_metrics_and_provenance(client):
    body = client.get("/model").json()
    assert body["n_features"] == 25
    assert 0.0 <= body["metrics"]["roc_auc"] <= 1.0
    assert body["trained_at"].endswith("Z")
    assert body["threshold"] == 0.5


def test_predict_scores_an_obvious_phishing_url(client):
    body = client.post(
        "/predict", json={"url": "http://paypal-secure-verify.account-check.example/login"}
    ).json()
    assert body["label"] == "phishing"
    assert body["score"] > 0.5
    assert body["reasons"]
    assert body["model_version"]


def test_predict_scores_a_normal_url_low(client):
    body = client.post("/predict", json={"url": "https://github.com/features/actions"}).json()
    assert body["label"] == "legitimate"
    assert 0.0 <= body["score"] < 0.5


def test_predict_rejects_empty_url(client):
    assert client.post("/predict", json={"url": ""}).status_code == 422


def test_predict_rejects_overlong_url(client):
    assert (
        client.post("/predict", json={"url": "https://a.example/" + "x" * 2100}).status_code == 422
    )


def test_batch_returns_one_result_per_url(client):
    urls = ["https://example.com", "http://192.168.4.1/login", "https://bit.ly/3xYz"]
    body = client.post("/predict/batch", json={"urls": urls}).json()
    assert body["count"] == 3
    assert [r["url"] for r in body["results"]] == urls


def test_batch_rejects_more_than_the_cap(client):
    urls = ["https://example.com"] * 101
    assert client.post("/predict/batch", json={"urls": urls}).status_code == 422


def test_responses_carry_the_model_version_header(client):
    response = client.post("/predict", json={"url": "https://example.com"})
    assert response.headers["X-Model-Version"] != "unloaded"
    assert "X-Process-Time-Ms" in response.headers


def test_missing_artifact_degrades_instead_of_crashing(tmp_path):
    from fastapi.testclient import TestClient

    from urlrisk.service import create_app

    with TestClient(create_app(model_path=tmp_path / "nope.joblib")) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["model_loaded"] is False
        assert client.post("/predict", json={"url": "https://example.com"}).status_code == 503
