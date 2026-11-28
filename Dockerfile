# syntax=docker/dockerfile:1
# Two stages: the build stage installs the dependencies and trains the model,
# the runtime stage ships only the interpreter, the code and the artifact.
# Training inside the build means the image is self-contained and the artifact
# is reproducible from the commit - no external model store to fall out of sync.

FROM python:3.11-slim AS build

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /build

COPY requirements.txt ./
RUN python -m venv /opt/venv \
 && /opt/venv/bin/pip install --upgrade pip \
 && /opt/venv/bin/pip install -r requirements.txt

COPY src ./src
COPY data ./data
COPY pyproject.toml ./

ENV PYTHONPATH=/build/src
RUN /opt/venv/bin/python -m urlrisk.train --data data/sample_urls.csv --out models/model.joblib


FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    MODEL_PATH=/app/models/model.joblib \
    PATH="/opt/venv/bin:$PATH"

WORKDIR /app

RUN groupadd --system app \
 && useradd --system --gid app --create-home app

COPY --from=build /opt/venv /opt/venv
COPY --from=build /build/src ./src
COPY --from=build /build/models ./models

USER app
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
  CMD python -c "import sys,urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2).status == 200 else 1)"

CMD ["uvicorn", "urlrisk.service:app", "--host", "0.0.0.0", "--port", "8000"]
