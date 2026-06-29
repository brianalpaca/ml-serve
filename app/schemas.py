from typing import Optional
from pydantic import BaseModel, ConfigDict, Field


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=10, description="Job description text to classify")


class PredictResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    prediction_id: int
    label: str
    confidence: float
    scores: dict[str, float]
    latency_ms: float
    cv_accuracy: Optional[float] = None
    model_version: str = "unknown"


class BatchPredictRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=50,
                             description="List of job descriptions (max 50)")


class BatchPredictResponse(BaseModel):
    results: list[PredictResponse]
    count: int


class FeedbackRequest(BaseModel):
    prediction_id: int
    true_label: str = Field(
        ...,
        description="Correct label: ml_engineer | software_engineer | devops_cloud | data_scientist",
    )


class FeedbackResponse(BaseModel):
    status: str
    prediction_id: int
    true_label: str
    feedback_accuracy: Optional[float] = None


class RecentPrediction(BaseModel):
    id: int
    timestamp: str
    snippet: str
    label: str
    confidence: float
    latency_ms: float


class AnalyticsResponse(BaseModel):
    total_predictions: int
    window_size: int
    distribution: dict[str, int]
    avg_confidence_by_class: dict[str, float]
    feedback_count: int
    feedback_accuracy: Optional[float] = None
    drift_detected: bool
    recent_predictions: list[RecentPrediction]


class TrainResponse(BaseModel):
    status: str
    samples: int
    classes: list[str]
    cv_accuracy: float
    trained_at: str


class HealthResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    status: str
    uptime_seconds: int
    model_loaded: bool
    model_version: str
    last_trained: Optional[str] = None
    requests_served: int
