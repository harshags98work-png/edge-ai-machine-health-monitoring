.PHONY: install install-training test lint train demo down logs

install:
	python -m pip install -e '.[dev,edge]'

install-training:
	python -m pip install -e '.[dev,training]'

test:
	pytest --cov=edge_health --cov-report=term-missing

lint:
	ruff check .

train:
	python training/train_model.py

demo:
	docker compose up --build

down:
	docker compose down

logs:
	docker compose logs -f edge-agent cloud-ingestor api
