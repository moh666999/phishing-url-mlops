## Disclaimer

Disclaimer: This project is provided for educational purposes only. Use it only on systems you own or have explicit written authorization to test. The author assumes no liability for any misuse or damage arising from the use of this software.

# URL Risk API

A phishing URL classifier served as a real HTTP service: trained model, FastAPI endpoints, a Docker image that trains its own artifact at build time, a test suite, and a GitHub Actions pipeline that lints, tests, trains, builds, smoke-tests the running container, and publishes the image to GHCR on every merge to `main`.

Scores a URL in about a millisecond from the URL string alone: no page fetch, no DNS, no WHOIS. That means a link can be judged the moment it arrives in an email, a chat message, or a log line, before anyone clicks it.

[![ci](https://github.com/moh666999/phishing-url-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/moh666999/phishing-url-mlops/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)
![image](https://img.shields.io/badge/image-ghcr.io%2Fmoh666999%2Fphishing--url--mlops-blue)

## Architecture

```
data/sample_urls.csv  (url,label)
        |
        v
urlrisk.train         25 lexical features, HistGradientBoosting, 80/20 split
        |             writes estimator + feature order + threshold + metrics
        v
models/model.joblib
        |
        v
urlrisk.service       FastAPI: /health, /model, /predict, /predict/batch
        |
        v
Docker image          build stage trains, runtime stage serves as non-root
        |
        v
GitHub Actions        lint -> test -> train -> build + smoke -> publish
        |
        v
ghcr.io/moh666999/phishing-url-mlops:latest
```

The artifact is the contract between training and serving. It holds the fitted estimator, the exact feature order it was trained on, the decision threshold and the evaluation metrics. The API loads that one file, so a feature added in training cannot silently break scoring: the service reads the feature order from the artifact instead of hard-coding it.

## Quickstart

### Docker

```bash
docker build -t url-risk-api .
docker run --rm -p 8000:8000 url-risk-api
```

The build stage installs the dependencies and trains the model inside the image, so the container is self-contained and the artifact is reproducible from the commit. The runtime stage copies only the virtualenv, the source and the artifact, and runs as a non-root user with a `HEALTHCHECK` on `/health`.

```bash
curl -s localhost:8000/health
# {"status":"ok","model_loaded":true,"model_version":"1.0.0+fbb5ad89"}
```

### Local

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
make train    # writes models/model.joblib and models/model_card.json
make serve    # uvicorn on :8000
make test     # 23 tests
```

`make help` lists the rest (`make data`, `make lint`, `make docker-build`, `make smoke`).

## API

| Method | Path | What it does |
| --- | --- | --- |
| `GET` | `/health` | Liveness plus whether a model is loaded. Returns 200 even when degraded. |
| `GET` | `/model` | Model card: version, training time, algorithm, dataset, threshold, metrics. |
| `POST` | `/predict` | Score one URL. |
| `POST` | `/predict/batch` | Score up to 100 URLs in one request. |
| `GET` | `/docs` | Generated OpenAPI docs (Swagger UI). |

Every response carries `X-Model-Version` and `X-Process-Time-Ms` headers.

```bash
curl -s -X POST localhost:8000/predict \
  -H 'content-type: application/json' \
  -d '{"url":"http://paypal-secure-verify.account-check.example/login"}'
```

```json
{
  "url": "http://paypal-secure-verify.account-check.example/login",
  "score": 0.9968,
  "label": "phishing",
  "reasons": [
    "a known brand name appears in the host but the real domain is something else",
    "4 lure keyword(s) (login, verify, urgent, ...)",
    "no HTTPS",
    "uncommon TLD"
  ],
  "model_version": "1.0.0+fbb5ad89"
}
```

A clean URL comes back the other way:

```bash
curl -s -X POST localhost:8000/predict -H 'content-type: application/json' \
  -d '{"url":"https://github.com/moh666999/phishing-url-detector"}'
# {"url": "...", "score": 0.0109, "label": "legitimate", "reasons": [], ...}
```

Validation is enforced at the edge with Pydantic: empty URL, a URL longer than 2048 characters, or a batch over 100 items returns `422`. If the artifact is missing, `/health` reports `model_loaded: false` and the scoring endpoints return `503` with the command to fix it, instead of the process crash-looping with no explanation.

## Model and data

The model is a `HistGradientBoostingClassifier` over 25 features computed from the URL string: length and digit ratio, subdomain depth, hyphen count, Shannon entropy, raw-IP host, `@` in the URL, punycode, non-standard port, TLD prior, URL shorteners, and whether a well-known brand name appears somewhere other than the real registrable domain (`paypal.com.secure-login.example` is the classic shape).

Every response also returns the lexical red flags that fired, so a score is explainable rather than a bare number.

Metrics on the held-out 20% split of the committed 6,000-URL sample (4,800 train / 1,200 test, seed 42):

| accuracy | precision | recall | F1 | ROC-AUC |
| --- | --- | --- | --- | --- |
| 0.942 | 0.943 | 0.940 | 0.942 | 0.985 |

Confusion matrix: 566 TN, 34 FP, 36 FN, 564 TP.

The committed sample is deliberately small so CI can retrain in under a second and stay deterministic. For the full training set (about 385k URLs) run:

```bash
make data     # downloads PhiUSIIL + faizann24 into data/ and writes data/full_urls.csv
python -m urlrisk.train --data data/full_urls.csv --out models/model.joblib
```

Data provenance:

- **PhiUSIIL Phishing URL Dataset** (UCI ML Repository #967), phishing URLs plus bare-domain legitimate URLs. Prasad & Chandra (2024), *Computers & Security* 136, 103545. CC BY 4.0.
- **faizann24 malicious-URL dataset**, used only for its `good` bucket. Those are mostly deep links, and without them the model learns a shortcut: "has a path therefore phishing", because every legitimate URL in PhiUSIIL is a bare domain. Scheme-less URLs get an explicit scheme for the same reason.

The sibling repo [phishing-url-detector](https://github.com/moh666999/phishing-url-detector) is the training-side version of the same model on the full dataset, with feature-importance and confusion-matrix plots. This repo is the serving-side version: same idea, productionized.

## CI/CD pipeline

`.github/workflows/ci.yml` runs on every push and pull request:

1. **lint**: `ruff check` and `ruff format --check`.
2. **test**: `pytest` on Python 3.10, 3.11 and 3.12.
3. **train**: retrains on the committed sample, prints the model card into the job summary, uploads `model.joblib` and `model_card.json` as build artifacts.
4. **build**: builds the Docker image with a GitHub Actions layer cache, then runs the real container and drives it over HTTP with `scripts/smoke_test.sh`: waits for `/health` to report a loaded model, posts a known phishing URL, and fails the build if the label is not `phishing`.
5. **publish** (only on a push to `main`, after everything above is green): pushes the image to `ghcr.io/moh666999/phishing-url-mlops` tagged `latest` and `sha-<short>`, using the workflow's `GITHUB_TOKEN`.

The smoke test is the part that matters. A green unit test suite proves the model scores correctly in-process; only starting the container proves the image actually serves.

## Project layout

```
src/urlrisk/
  features.py   25 lexical features + the red-flag explainer (no network calls)
  dataset.py    downloads the public datasets and builds the training CSV
  train.py      trains, evaluates, writes model.joblib and model_card.json
  model.py      loads an artifact and scores URLs
  schemas.py    request/response models with validation limits
  service.py    FastAPI app factory, lifespan model loading, ops endpoints
data/
  sample_urls.csv   6,000 labelled URLs committed for reproducible CI training
tests/
  test_features.py  feature extraction edge cases
  test_api.py       HTTP contract, validation, degraded mode
  test_train.py     artifact loads, metrics are reproducible
scripts/smoke_test.sh   build image, run container, assert the served API answers
Dockerfile              two stages: train in build, serve in runtime
.github/workflows/ci.yml
```

## Design decisions

**Train inside the image build.** The alternative is a model registry and a download step. For a single-model service, building the artifact from the commit makes the image self-contained, removes a runtime dependency, and guarantees the code and the model in a container always match.

**A 6k sample in git, the full set behind one command.** CI has to be fast and offline-friendly. Committing a sample keeps the pipeline deterministic and reviewable; the full dataset stays one `make data` away.

**Degrade, do not crash, when the artifact is missing.** A container that exits on a missing file gives an orchestrator nothing to report. `/health` with `model_loaded: false` and `503` on scoring makes the failure legible.

**Threshold at 0.5, published in the artifact.** The threshold is data, not a constant buried in code, so it can move without a redeploy of new logic. For a security filter the recall/precision trade-off is a product decision, and it belongs where it can be changed and audited.

## Limitations and next steps

- Lexical features cannot see a real page, a certificate, or a redirect chain, so a clean-looking URL on a compromised legitimate domain will pass. This is a fast first filter, not a verdict.
- No drift or latency monitoring yet. The next step is Prometheus counters on `/predict` plus a drift check against the training distribution of the feature vector.
- The image is published but not deployed. A small Fly.io or Cloud Run deploy step, gated on the `publish` job, would close the loop from commit to live endpoint.
- Model promotion is manual. A registry with staging and production aliases, and a champion/challenger comparison on a fixed evaluation set, is the natural next stage.
