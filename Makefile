IMAGE ?= url-risk-api:local
PORT ?= 8000
PYTHON ?= python

.PHONY: help install data train serve test lint fmt docker-build docker-run smoke clean

help:
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

install: ## install runtime + dev dependencies into the current environment
	$(PYTHON) -m pip install -r requirements-dev.txt

data: ## download the public datasets and build the full ~385k training CSV
	PYTHONPATH=src $(PYTHON) -m urlrisk.dataset --full

train: ## train on data/sample_urls.csv and write models/model.joblib
	PYTHONPATH=src $(PYTHON) -m urlrisk.train --data data/sample_urls.csv --out models/model.joblib

serve: train ## run the API locally on $(PORT)
	PYTHONPATH=src MODEL_PATH=models/model.joblib $(PYTHON) -m uvicorn urlrisk.service:app --host 0.0.0.0 --port $(PORT) --reload

test: ## run the test suite
	PYTHONPATH=src $(PYTHON) -m pytest

lint: ## ruff check + format check
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .

fmt: ## apply ruff formatting
	$(PYTHON) -m ruff check --fix .
	$(PYTHON) -m ruff format .

docker-build: ## build the image (trains the model inside the build)
	docker build -t $(IMAGE) .

docker-run: ## run the image
	docker run --rm -p $(PORT):8000 $(IMAGE)

smoke: ## build, run, and check the container end to end
	./scripts/smoke_test.sh $(IMAGE)

clean:
	rm -rf models/*.joblib .pytest_cache .ruff_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
