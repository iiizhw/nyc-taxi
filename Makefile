PYTHON := .venv/bin/python
DBT := ../.venv/bin/dbt
YEAR := 2024
MONTHS := 1 2 3

.PHONY: ingest dbt dbt-docs train-dev train all

ingest:
	$(PYTHON) src/ingest.py --year $(YEAR) --months $(MONTHS)

dbt:
	cd dbt_project && $(DBT) build --profiles-dir .

dbt-docs:
	cd dbt_project && $(DBT) docs generate --profiles-dir . && $(DBT) docs serve --profiles-dir .

train-dev:
	$(PYTHON) src/train_eta.py --sample-frac 0.2

train:
	$(PYTHON) src/train_eta.py --sample-frac 1.0

all: ingest dbt train