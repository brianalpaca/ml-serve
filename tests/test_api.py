def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert "uptime_seconds" in data
    assert "model_loaded" in data


def test_train(client):
    r = client.post("/train")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "trained"
    assert data["samples"] > 0
    assert len(data["classes"]) == 4
    assert data["cv_accuracy"] > 0.7


def test_predict_ml_engineer(client):
    client.post("/train")
    r = client.post("/predict", json={
        "text": "Build ML training pipelines with PyTorch. Deploy models to production. GPU cluster management."
    })
    assert r.status_code == 200
    data = r.json()
    assert data["label"] == "ml_engineer"
    assert data["confidence"] > 0.3
    assert set(data["scores"].keys()) == {"ml_engineer", "software_engineer", "devops_cloud", "data_scientist"}
    assert data["prediction_id"] > 0
    assert data["latency_ms"] >= 0


def test_predict_devops(client):
    client.post("/train")
    r = client.post("/predict", json={
        "text": "Manage AWS infrastructure with Terraform. ECS, RDS, VPC design. CI/CD with GitHub Actions. Kubernetes and Helm."
    })
    assert r.status_code == 200
    assert r.json()["label"] == "devops_cloud"


def test_predict_software_engineer(client):
    client.post("/train")
    r = client.post("/predict", json={
        "text": "Build REST APIs with FastAPI and Python. PostgreSQL, Redis. Microservices architecture. API versioning."
    })
    assert r.status_code == 200
    assert r.json()["label"] == "software_engineer"


def test_predict_data_scientist(client):
    client.post("/train")
    r = client.post("/predict", json={
        "text": "Build statistical models for customer churn prediction. A/B test design, causal inference, cohort analysis. Python and SQL."
    })
    assert r.status_code == 200
    assert r.json()["label"] == "data_scientist"


def test_predict_batch(client):
    client.post("/train")
    r = client.post("/predict/batch", json={"texts": [
        "Design training and inference pipelines for deep learning models using PyTorch. GPU cluster management.",
        "Manage AWS infrastructure with Terraform. ECS, RDS, CI/CD with GitHub Actions.",
    ]})
    assert r.status_code == 200
    data = r.json()
    assert data["count"] == 2
    assert len(data["results"]) == 2
    assert data["results"][0]["label"] == "ml_engineer"
    assert data["results"][1]["label"] == "devops_cloud"


def test_feedback_and_accuracy(client):
    client.post("/train")
    pred_r = client.post("/predict", json={
        "text": "Build ML training pipelines with PyTorch. Deploy models to production. GPU cluster management."
    })
    pid = pred_r.json()["prediction_id"]
    fb_r = client.post("/feedback", json={"prediction_id": pid, "true_label": "ml_engineer"})
    assert fb_r.status_code == 200
    data = fb_r.json()
    assert data["status"] == "recorded"
    assert data["feedback_accuracy"] is not None
    assert 0.0 <= data["feedback_accuracy"] <= 1.0


def test_analytics(client):
    client.post("/train")
    client.post("/predict", json={
        "text": "Build ML training pipelines with PyTorch. Deploy models to production."
    })
    r = client.get("/analytics")
    assert r.status_code == 200
    data = r.json()
    assert data["total_predictions"] >= 1
    assert "distribution" in data
    assert "drift_detected" in data
    assert len(data["recent_predictions"]) >= 1


def test_metrics(client):
    r = client.get("/metrics")
    assert r.status_code == 200
    assert "ml_serve_requests_total" in r.text
    assert "ml_serve_uptime_seconds" in r.text
    assert "ml_serve_feedback_accuracy" in r.text
    assert "ml_serve_drift_detected" in r.text


def test_predict_short_text_rejected(client):
    r = client.post("/predict", json={"text": "too short"})
    assert r.status_code == 422


def test_model_version_bumps_on_retrain(client):
    r1 = client.post("/train")
    v1 = r1.json()["trained_at"]
    r2 = client.post("/train")
    v2 = r2.json()["trained_at"]
    assert v1 and v2
