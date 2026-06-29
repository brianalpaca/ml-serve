import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse

from app import db
from app.model import JobDescClassifier
from app.schemas import (
    AnalyticsResponse,
    BatchPredictRequest,
    BatchPredictResponse,
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
    PredictRequest,
    PredictResponse,
    TrainResponse,
)

_model = JobDescClassifier()
_start_time = time.monotonic()
_request_count = 0


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init_db()
    _model.load()
    yield


app = FastAPI(
    title="ml-serve",
    description=(
        "Production ML API — classifies job descriptions into four roles: "
        "`ml_engineer`, `software_engineer`, `devops_cloud`, `data_scientist`. "
        "Includes prediction logging, live feedback accuracy, drift detection, and Prometheus metrics."
    ),
    version="2.0.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse, tags=["ops"])
def health():
    return HealthResponse(
        status="ok",
        uptime_seconds=int(time.monotonic() - _start_time),
        model_loaded=_model.is_loaded(),
        model_version=_model.version(),
        last_trained=_model.trained_at(),
        requests_served=_request_count,
    )


@app.get("/metrics", response_class=PlainTextResponse, tags=["ops"])
def metrics():
    uptime = int(time.monotonic() - _start_time)
    analytics = db.get_analytics()
    lines = [
        "# HELP ml_serve_requests_total Total prediction requests served",
        "# TYPE ml_serve_requests_total counter",
        f"ml_serve_requests_total {_request_count}",
        "# HELP ml_serve_uptime_seconds Seconds since server startup",
        "# TYPE ml_serve_uptime_seconds gauge",
        f"ml_serve_uptime_seconds {uptime}",
        "# HELP ml_serve_model_loaded Whether the model is loaded (1=yes 0=no)",
        "# TYPE ml_serve_model_loaded gauge",
        f"ml_serve_model_loaded {1 if _model.is_loaded() else 0}",
        "# HELP ml_serve_cv_accuracy Cross-validated training accuracy",
        "# TYPE ml_serve_cv_accuracy gauge",
        f"ml_serve_cv_accuracy {_model.cv_accuracy() or 0:.4f}",
        "# HELP ml_serve_feedback_accuracy Live accuracy computed from user feedback",
        "# TYPE ml_serve_feedback_accuracy gauge",
        f"ml_serve_feedback_accuracy {analytics['feedback_accuracy'] or 0:.4f}",
        "# HELP ml_serve_total_logged Total predictions persisted to database",
        "# TYPE ml_serve_total_logged counter",
        f"ml_serve_total_logged {analytics['total_predictions']}",
        "# HELP ml_serve_drift_detected Distribution drift flag (1=drift detected)",
        "# TYPE ml_serve_drift_detected gauge",
        f"ml_serve_drift_detected {1 if analytics['drift_detected'] else 0}",
    ]
    return "\n".join(lines) + "\n"


@app.post("/predict", response_model=PredictResponse, tags=["inference"])
def predict(req: PredictRequest):
    global _request_count
    if not _model.is_loaded():
        raise HTTPException(status_code=503, detail="Model not ready — POST /train first")
    t0 = time.monotonic()
    result = _model.predict(req.text)
    latency_ms = round((time.monotonic() - t0) * 1000, 2)
    _request_count += 1
    pid = db.log_prediction(
        text=req.text,
        label=result["label"],
        confidence=result["confidence"],
        scores=result["scores"],
        latency_ms=latency_ms,
        model_ver=result["model_version"],
    )
    return PredictResponse(prediction_id=pid, latency_ms=latency_ms, **result)


@app.post("/predict/batch", response_model=BatchPredictResponse, tags=["inference"])
def predict_batch(req: BatchPredictRequest):
    global _request_count
    if not _model.is_loaded():
        raise HTTPException(status_code=503, detail="Model not ready — POST /train first")
    results = []
    for text in req.texts:
        t0 = time.monotonic()
        result = _model.predict(text)
        latency_ms = round((time.monotonic() - t0) * 1000, 2)
        _request_count += 1
        pid = db.log_prediction(
            text=text,
            label=result["label"],
            confidence=result["confidence"],
            scores=result["scores"],
            latency_ms=latency_ms,
            model_ver=result["model_version"],
        )
        results.append(PredictResponse(prediction_id=pid, latency_ms=latency_ms, **result))
    return BatchPredictResponse(results=results, count=len(results))


@app.post("/feedback", response_model=FeedbackResponse, tags=["inference"])
def feedback(req: FeedbackRequest):
    db.log_feedback(req.prediction_id, req.true_label)
    analytics = db.get_analytics()
    return FeedbackResponse(
        status="recorded",
        prediction_id=req.prediction_id,
        true_label=req.true_label,
        feedback_accuracy=analytics["feedback_accuracy"],
    )


@app.get("/analytics", response_model=AnalyticsResponse, tags=["ops"])
def analytics(window: int = 100):
    data = db.get_analytics(window=window)
    return AnalyticsResponse(**data)


@app.post("/train", response_model=TrainResponse, tags=["ops"])
def train():
    count = _model.train()
    return TrainResponse(
        status="trained",
        samples=count,
        classes=_model.classes(),
        cv_accuracy=_model.cv_accuracy(),
        trained_at=_model.trained_at(),
    )
