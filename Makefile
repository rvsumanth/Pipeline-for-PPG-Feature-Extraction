# Makefile for PPG Feature Extraction Pipeline

.PHONY: help install test clean run analyze prepare format lint pipeline

help:
	@echo "PPG Feature Extraction Pipeline - Available Commands:"
	@echo "  make install    - Install dependencies"
	@echo "  make test       - Run test suite"
	@echo "  make run        - Run feature extraction pipeline"
	@echo "  make prepare    - Prepare dataset for ML"
	@echo "  make analyze    - Analyze extracted features"
	@echo "  make clean      - Clean temporary files"
	@echo "  make format     - Format code with black"
	@echo "  make lint       - Run code quality checks"
	@echo "  make pipeline   - Run extraction + preparation"

install:
	pip install -r requirements.txt

install-dev:
	pip install -r requirements.txt
	pip install pytest pytest-cov black flake8 mypy

test:
	python test_pipeline.py

test-prepare:
	python test_dataset_preparation.py

test-all: test test-prepare

test-verbose:
	python -m pytest test_pipeline.py -v

test-coverage:
	python -m pytest test_pipeline.py --cov=. --cov-report=html

run:
	python pipeline.py

prepare:
	python dataset_preparation.py

pipeline: run prepare

analyze:
	python demo.py

clean:
	rm -rf __pycache__
	rm -rf .pytest_cache
	rm -rf .mypy_cache
	rm -rf checkpoints/*.pkl
	rm -rf logs/*.log
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -delete

format:
	black *.py

lint:
	flake8 *.py --max-line-length=100 --ignore=E501,W503
	mypy *.py --ignore-missing-imports

validate-config:
	python config.py

setup-dirs:
	mkdir -p data output logs checkpoints

all: install setup-dirs test run
