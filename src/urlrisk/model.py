"""Load a trained artifact and score URLs with it."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np

from urlrisk.features import explain

DEFAULT_MODEL_PATH = Path(
    os.environ.get(
        "MODEL_PATH",
        Path(__file__).resolve().parents[2] / "models" / "model.joblib",
    )
)


@dataclass
class RiskModel:
    """A loaded model bundle plus the metadata the API reports on /model."""

    model: object
    feature_names: list[str]
    version: str
    trained_at: str
    threshold: float
    metrics: dict = field(default_factory=dict)
    dataset: str = ""
    algorithm: str = ""

    @classmethod
    def load(cls, path: Path | str = DEFAULT_MODEL_PATH) -> RiskModel:
        bundle = joblib.load(path)
        return cls(
            model=bundle["model"],
            feature_names=list(bundle["feature_names"]),
            version=bundle["version"],
            trained_at=bundle["trained_at"],
            threshold=float(bundle["threshold"]),
            metrics=bundle.get("metrics", {}),
            dataset=bundle.get("dataset", ""),
            algorithm=bundle.get("algorithm", ""),
        )

    def score(self, url: str) -> dict:
        """Score one URL: probability, verdict, and the lexical red flags."""
        from urlrisk.features import extract_features

        feats = extract_features(url)
        row = np.asarray([[feats[name] for name in self.feature_names]], dtype=np.float64)
        probability = float(self.model.predict_proba(row)[0, 1])
        return {
            "url": url,
            "score": round(probability, 4),
            "label": "phishing" if probability >= self.threshold else "legitimate",
            "reasons": explain(url),
            "model_version": self.version,
        }

    def info(self) -> dict:
        return {
            "version": self.version,
            "trained_at": self.trained_at,
            "algorithm": self.algorithm,
            "dataset": self.dataset,
            "threshold": self.threshold,
            "n_features": len(self.feature_names),
            "metrics": self.metrics,
        }
