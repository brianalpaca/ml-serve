# ml-serve

A production-shaped ML serving API: TF-IDF + Logistic Regression classifies job descriptions into four roles — `ml_engineer`, `software_engineer`, `devops_cloud`, `data_scientist`. Built to demonstrate the full loop, not just a model in a notebook: inference API, prediction logging, live feedback accuracy, drift detection, and Prometheus metrics.

## Why this exists

Most portfolio ML projects stop at `model.predict()` in a notebook. This one ships the parts that make a model operable in production: an API that logs every prediction, a feedback endpoint that turns user corrections into a live accuracy signal, basic drift detection on the incoming data distribution, and `/metrics` in Prometheus format so it can be scraped by real monitoring.

## Current numbers

- 80 labeled training samples, balanced across 4 classes
- 85% cross-validated accuracy (`cv_accuracy` from `/train`, verified locally)
- 12/12 tests passing
- CI: lint/test + Docker build + containerized smoke test, all green on GitHub Actions

## API

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | GET | Liveness, model status, uptime, request count |
| `/predict` | POST | Classify a single job description |
| `/predict/batch` | POST | Classify a list of job descriptions |
| `/feedback` | POST | Submit the true label for a prior prediction (drives live accuracy) |
| `/analytics` | GET | Rolling accuracy, class distribution, drift flag |
| `/train` | POST | Retrain the model, bump version |
| `/metrics` | GET | Prometheus-format metrics |

Interactive docs at `/docs` once running.

## Run it

```bash
# Local
make install
make dev              # uvicorn on :8000

# Docker
make docker-up        # builds + runs via docker-compose
make health
```

## Tech

FastAPI, scikit-learn (TF-IDF + LogisticRegression), SQLite for prediction/feedback logging, Streamlit demo UI (`demo/`), Docker multi-stage build (model pre-trained at build time so startup is instant).

## Status

Deployed locally / via Docker. Not yet hosted at a public URL — that's the next step.
