"""Training must produce a loadable artifact and repeatable numbers."""

from __future__ import annotations

import json

from urlrisk.model import RiskModel
from urlrisk.train import MODEL_CARD, train


def test_train_writes_artifact_and_model_card(tmp_path, model_path):
    card = json.loads(MODEL_CARD.read_text())
    assert len(card["feature_names"]) == 25
    assert card["metrics"]["accuracy"] > 0.85
    assert card["metrics"]["test_rows"] > 500

    model = RiskModel.load(model_path)
    assert len(model.feature_names) == 25
    assert 0.0 <= model.score("http://192.168.4.1/paypal-login")["score"] <= 1.0


def test_metrics_are_reproducible(tmp_path):
    first = train(out_path=tmp_path / "a.joblib")
    second = train(out_path=tmp_path / "b.joblib")
    for key in ("accuracy", "precision", "recall", "f1", "roc_auc"):
        assert first["metrics"][key] == second["metrics"][key]
