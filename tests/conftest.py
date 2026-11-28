"""Shared fixtures: a model artifact trained once per test session."""

from __future__ import annotations

from pathlib import Path

import pytest

from urlrisk.train import train

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DATA = REPO_ROOT / "data" / "sample_urls.csv"


@pytest.fixture(scope="session")
def model_path(tmp_path_factory) -> Path:
    """Train on the committed sample once, into a temp dir."""
    out = tmp_path_factory.mktemp("model") / "model.joblib"
    train(data_path=SAMPLE_DATA, out_path=out)
    return out


@pytest.fixture(scope="session")
def client(model_path):
    from fastapi.testclient import TestClient

    from urlrisk.service import create_app

    with TestClient(create_app(model_path=model_path)) as test_client:
        yield test_client
