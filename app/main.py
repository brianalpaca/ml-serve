import time
from contextlib import asynccontextmanager
from datetime import datetime

from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse

from app.model import JobDescClassifier
from app.schemas import HealthResponse, PredictRequest, PredictResponse, TrainResponse

_model = JobDescClassifier()
_start_time = time.monotonic()
_request_count = 0


@asynccontextmanager
async def lifespan(app: FastAPI):
    _model.load()
    yield


app = FastAPI(
    title="ml-serve",
    description="Job description classifier API — classifies JDs into ml_engineer, software_engineer, devops_cloud, data_scientist.",
    version="1.0.0",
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
    lines = [
        "# HELP ml_serve_requests_total Total prediction requests served",
        "# TYPE ml_serve_requests_total counter",
        f"ml_serve_requests_total {_request_count}",
        "# HELP ml_serve_uptime_seconds Seconds since startup",
        "# TYPE ml_serve_uptime_seconds gauge",
        f"ml_serve_uptime_seconds {uptime}",
        "# HELP ml_serve_model_loaded Whether the model is loaded (1=yes)",
        "# TYPE ml_serve_model_loaded gauge",
        f"ml_serve_model_loaded {1 if _model.is_loaded() else 0}",
        "# HELP ml_serve_cv_accuracy Cross-validated training accuracy",
        "# TYPE ml_serve_cv_accuracy gauge",
        f"ml_serve_cv_accuracy {_model.cv_accuracy() or 0:.4f}",
    ]
    return "\n".join(lines) + "\n"


@app.post("/predict", response_model=PredictResponse, tags=["inference"])
def predict(req: PredictRequest):
    global _request_count
    if not _model.is_loaded():
        raise HTTPException(status_code=503, detail="Model not ready — POST /train first")
    _request_count += 1
    result = _model.predict(req.text)
    return PredictResponse(**result)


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
