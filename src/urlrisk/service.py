"""FastAPI service that serves the URL risk model.

Run it:
    uvicorn urlrisk.service:app --host 0.0.0.0 --port 8000

The model is loaded once at startup from MODEL_PATH (default
``models/model.joblib``). If the artifact is missing the service still starts,
``/health`` reports ``model_loaded: false`` and scoring endpoints return 503,
so an orchestrator sees "unhealthy" instead of a crash loop with no reason.
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse

from urlrisk import __version__
from urlrisk.model import DEFAULT_MODEL_PATH, RiskModel
from urlrisk.schemas import (
    BatchPrediction,
    BatchPredictRequest,
    Health,
    ModelInfo,
    Prediction,
    PredictRequest,
)

logger = logging.getLogger("urlrisk")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")


class ModelUnavailable(Exception):
    """Raised when the artifact was never loaded."""


def create_app(model_path: Path | str | None = None) -> FastAPI:
    resolved_path = Path(model_path or DEFAULT_MODEL_PATH)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            app.state.model = RiskModel.load(resolved_path)
            logger.info(
                "loaded model %s (trained %s) from %s",
                app.state.model.version,
                app.state.model.trained_at,
                resolved_path,
            )
        except (FileNotFoundError, OSError) as exc:
            app.state.model = None
            logger.error("no model at %s (%s) - run: python -m urlrisk.train", resolved_path, exc)
        yield

    app = FastAPI(
        title="URL Risk API",
        version=__version__,
        summary="Scores a URL's phishing risk from its lexical structure alone.",
        description=(
            "A gradient-boosted model over 25 features computed from the URL string "
            "itself: no page fetch, no WHOIS, no DNS. A URL can be scored the moment "
            "it appears in an email, a chat message or a log line."
        ),
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def add_headers(request: Request, call_next) -> Response:
        started = time.perf_counter()
        response = await call_next(request)
        response.headers["X-Process-Time-Ms"] = f"{(time.perf_counter() - started) * 1000:.1f}"
        model = getattr(request.app.state, "model", None)
        response.headers["X-Model-Version"] = model.version if model else "unloaded"
        return response

    def require_model() -> RiskModel:
        model = getattr(app.state, "model", None)
        if model is None:
            raise ModelUnavailable
        return model

    @app.exception_handler(ModelUnavailable)
    async def handle_unavailable(request: Request, exc: ModelUnavailable) -> JSONResponse:
        return JSONResponse(
            status_code=503,
            content={"detail": "model not loaded - run `python -m urlrisk.train` first"},
        )

    @app.get("/", include_in_schema=False)
    async def root() -> dict:
        return {
            "service": "url-risk-api",
            "version": __version__,
            "docs": "/docs",
            "endpoints": ["/health", "/model", "/predict", "/predict/batch"],
        }

    @app.get("/health", response_model=Health, tags=["ops"])
    async def health() -> Health:
        model = getattr(app.state, "model", None)
        return Health(
            status="ok" if model else "degraded",
            model_loaded=model is not None,
            model_version=model.version if model else None,
        )

    @app.get("/model", response_model=ModelInfo, tags=["ops"])
    async def model_info() -> ModelInfo:
        return ModelInfo(**require_model().info())

    @app.post("/predict", response_model=Prediction, tags=["scoring"])
    async def predict(payload: PredictRequest) -> Prediction:
        return Prediction(**require_model().score(payload.url))

    @app.post("/predict/batch", response_model=BatchPrediction, tags=["scoring"])
    async def predict_batch(payload: BatchPredictRequest) -> BatchPrediction:
        model = require_model()
        results = [Prediction(**model.score(url)) for url in payload.urls]
        return BatchPrediction(count=len(results), results=results)

    return app


app = create_app()
