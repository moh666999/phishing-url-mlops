#!/usr/bin/env bash
# Build the image, run it, and prove the served API answers.
# Used by `make smoke` and by the CI build job.
set -euo pipefail

IMAGE="${1:-url-risk-api:local}"
PORT="${PORT:-8000}"
NAME="url-risk-smoke-$$"

cleanup() {
  docker rm -f "$NAME" >/dev/null 2>&1 || true
}
trap cleanup EXIT

echo "==> building $IMAGE"
docker build -t "$IMAGE" .

echo "==> starting container"
docker run -d --name "$NAME" -p "${PORT}:8000" "$IMAGE" >/dev/null

echo "==> waiting for /health"
for _ in $(seq 1 45); do
  if curl -fsS "http://127.0.0.1:${PORT}/health" -o /tmp/health.json 2>/dev/null; then
    if grep -q '"model_loaded":true' /tmp/health.json; then
      break
    fi
  fi
  sleep 1
done
cat /tmp/health.json; echo
grep -q '"model_loaded":true' /tmp/health.json || { docker logs "$NAME"; exit 1; }

echo "==> scoring a phishing URL"
curl -fsS -X POST "http://127.0.0.1:${PORT}/predict" \
  -H 'content-type: application/json' \
  -d '{"url":"http://paypal-secure-verify.account-check.example/login"}' \
  -o /tmp/pred.json
cat /tmp/pred.json; echo
python3 - <<'PY'
import json
pred = json.load(open("/tmp/pred.json"))
assert pred["label"] == "phishing", pred
assert 0.5 <= pred["score"] <= 1.0, pred
print("smoke test passed: score", pred["score"])
PY

echo "==> container logs"
docker logs "$NAME" | tail -5
