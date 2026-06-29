import pytest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert "uptime_seconds" in data
    assert "model_loaded" in data


def test_train():
    r = client.post("/train")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "trained"
    assert data["samples"] > 0
    assert len(data["classes"]) == 4
    assert data["cv_accuracy"] > 0.7


def test_predict_ml_engineer():
    client.post("/train")
    r = client.post("/predict", json={
        "text": "Build ML training pipelines with PyTorch. Deploy models to production. GPU cluster management."
    })
    assert r.status_code == 200
    data = r.json()
    assert data["label"] == "ml_engineer"
    assert data["confidence"] > 0.5
    assert set(data["scores"].keys()) == {"ml_engineer", "software_engineer", "devops_cloud", "data_scientist"}


def test_predict_devops():
    client.post("/train")
    r = client.post("/predict", json={
        "text": "Manage AWS infrastructure with Terraform. ECS, RDS, VPC design. CI/CD with GitHub Actions. Kubernetes and Helm."
    })
    assert r.status_code == 200
    data = r.json()
    assert data["label"] == "devops_cloud"


def test_predict_software_engineer():
    client.post("/train")
    r = client.post("/predict", json={
        "text": "Build REST APIs with FastAPI and Python. PostgreSQL, Redis. Microservices architecture. API versioning."
    })
    assert r.status_code == 200
    data = r.json()
    assert data["label"] == "software_engineer"


def test_predict_data_scientist():
    client.post("/train")
    r = client.post("/predict", json={
        "text": "Build statistical models for customer churn prediction. A/B test design, causal inference, cohort analysis. Python and SQL."
    })
    assert r.status_code == 200
    data = r.json()
    assert data["label"] == "data_scientist"


def test_metrics():
    r = client.get("/metrics")
    assert r.status_code == 200
    assert "ml_serve_requests_total" in r.text
    assert "ml_serve_uptime_seconds" in r.text


def test_predict_short_text_rejected():
    r = client.post("/predict", json={"text": "too short"})
    assert r.status_code == 422
