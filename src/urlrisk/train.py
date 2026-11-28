"""Train the URL risk model and write the servable artifact.

    python -m urlrisk.train                      # data/sample_urls.csv -> models/model.joblib
    python -m urlrisk.train --data data/full_urls.csv --out models/model.joblib

The artifact is a single joblib bundle holding the fitted estimator, the feature
order it expects, the decision threshold and the evaluation metrics. The API
loads exactly that file, so training and serving cannot drift apart.

``models/model_card.json`` is written next to it: the same metadata without the
binary, so it can be committed, diffed and read by anything that cannot unpickle.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from urlrisk import __version__
from urlrisk.features import FEATURE_NAMES, extract_features

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / "data" / "sample_urls.csv"
DEFAULT_OUT = ROOT / "models" / "model.joblib"
MODEL_CARD = ROOT / "models" / "model_card.json"
THRESHOLD = 0.5
RANDOM_STATE = 42


def load_rows(path: Path) -> tuple[list[str], np.ndarray]:
    """Read ``url,label`` rows. Label 1 = phishing, 0 = legitimate."""
    urls: list[str] = []
    labels: list[int] = []
    with open(path, newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            url = (row.get("url") or "").strip()
            label = (row.get("label") or "").strip()
            if not url or label not in {"0", "1"}:
                continue
            urls.append(url)
            labels.append(int(label))
    if not urls:
        raise SystemExit(f"no usable rows in {path}")
    return urls, np.asarray(labels, dtype=np.int8)


def vectorize(urls: list[str]) -> np.ndarray:
    """Extract the lexical features for every URL, in FEATURE_NAMES order."""
    return np.asarray(
        [[feat[name] for name in FEATURE_NAMES] for feat in map(extract_features, urls)],
        dtype=np.float64,
    )


def evaluate(model, X_test: np.ndarray, y_test: np.ndarray) -> dict:
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
    return {
        "test_rows": int(len(y_test)),
        "accuracy": round(float(accuracy_score(y_test, pred)), 4),
        "precision": round(float(precision_score(y_test, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, proba)), 4),
        "threshold": THRESHOLD,
        "confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        },
    }


def train(data_path: Path = DEFAULT_DATA, out_path: Path = DEFAULT_OUT) -> dict:
    started = time.time()
    urls, y = load_rows(data_path)
    X = vectorize(urls)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    model = HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.06,
        max_leaf_nodes=31,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=RANDOM_STATE,
    )
    model.fit(X_train, y_train)
    metrics = evaluate(model, X_test, y_test)
    metrics["train_seconds"] = round(time.time() - started, 1)
    metrics["training_rows"] = int(len(X_train))

    trained_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    digest = hashlib.sha256(data_path.read_bytes()).hexdigest()[:8]
    bundle = {
        "model": model,
        "feature_names": list(FEATURE_NAMES),
        "version": f"{__version__}+{digest}",
        "trained_at": trained_at,
        "threshold": THRESHOLD,
        "metrics": metrics,
        "dataset": str(data_path.name),
        "algorithm": "HistGradientBoostingClassifier",
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out_path, compress=3)

    card = {k: v for k, v in bundle.items() if k != "model"}
    card["model_file"] = out_path.name
    card["model_bytes"] = out_path.stat().st_size
    MODEL_CARD.parent.mkdir(parents=True, exist_ok=True)
    MODEL_CARD.write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")

    print(f"trained on {len(X_train)} rows, tested on {len(X_test)}")
    print(
        "accuracy {accuracy}  precision {precision}  recall {recall}  "
        "f1 {f1}  roc_auc {roc_auc}".format(**metrics)
    )
    print(f"wrote {out_path} ({out_path.stat().st_size / 1024:.0f} KB) and {MODEL_CARD}")
    return card


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="train the URL risk model")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    train(args.data, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
