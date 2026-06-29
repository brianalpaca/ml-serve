from pydantic import BaseModel, Field
from typing import Optional


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=10, description="Job description text to classify")


class PredictResponse(BaseModel):
    label: str
    confidence: float
    scores: dict[str, float]
    cv_accuracy: Optional[float] = None
    model_version: str = "unknown"


class TrainResponse(BaseModel):
    status: str
    samples: int
    classes: list[str]
    cv_accuracy: float
    trained_at: str


class HealthResponse(BaseModel):
    status: str
    uptime_seconds: int
    model_loaded: bool
    model_version: str
    last_trained: Optional[str] = None
    requests_served: int
