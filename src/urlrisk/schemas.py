"""Request and response bodies for the HTTP API."""

from __future__ import annotations

from pydantic import BaseModel, Field

MAX_URL_LENGTH = 2048
MAX_BATCH = 100


class PredictRequest(BaseModel):
    url: str = Field(
        ...,
        min_length=1,
        max_length=MAX_URL_LENGTH,
        description="URL to score. A scheme is optional.",
        examples=["http://paypal-secure-verify.example.com/login"],
    )


class BatchPredictRequest(BaseModel):
    urls: list[str] = Field(
        ...,
        min_length=1,
        max_length=MAX_BATCH,
        description=f"Up to {MAX_BATCH} URLs to score.",
    )


class Prediction(BaseModel):
    url: str
    score: float = Field(..., ge=0, le=1, description="Phishing probability.")
    label: str = Field(..., description="'phishing' or 'legitimate' at the model threshold.")
    reasons: list[str] = Field(default_factory=list, description="Lexical red flags that fired.")
    model_version: str


class BatchPrediction(BaseModel):
    count: int
    results: list[Prediction]


class Health(BaseModel):
    status: str
    model_loaded: bool
    model_version: str | None = None


class ModelInfo(BaseModel):
    version: str
    trained_at: str
    algorithm: str
    dataset: str
    threshold: float
    n_features: int
    metrics: dict
