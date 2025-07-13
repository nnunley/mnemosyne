.PHONY: help install format lint test clean train generate

# Default target
help:
	@echo "MNEMOSYNE Development Commands"
	@echo "=============================="
	@echo "Setup:"
	@echo "  make install          Install all dependencies"
	@echo "  make install-dev      Install with dev dependencies"
	@echo ""
	@echo "Testing:"
	@echo "  make test            Run all tests"
	@echo "  make test-unit       Run unit tests only"
	@echo "  make test-integration Run integration tests only"
	@echo "  make test-fast       Run tests excluding slow ones"
	@echo ""
	@echo "Code Quality:"
	@echo "  make format          Format code with black and isort"
	@echo "  make lint            Run linting checks"
	@echo "  make dev-check       Run all checks (format, lint, test)"
	@echo ""
	@echo "Training:"
	@echo "  make train-dummy     Train on dummy data for testing"
	@echo ""
	@echo "Utilities:"
	@echo "  make clean           Clean up generated files"

install:
	pip install -r requirements.txt
	pre-commit install

install-dev: install
	pip install pytest pytest-cov

format:
	black src/ tests/ scripts/
	isort src/ tests/ scripts/

lint:
	flake8 src/ tests/ scripts/ --max-line-length=100 --extend-ignore=E203,W503
	black --check src/ tests/ scripts/
	isort --check-only src/ tests/ scripts/

test:
	python -m pytest tests/ -v

test-unit:
	python -m pytest tests/unit/ -v

test-integration:
	python -m pytest tests/integration/ -v

test-fast:
	python -m pytest tests/ -v -m "not slow"

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	find . -type d -name ".pytest_cache" -exec rm -rf {} +
	rm -rf htmlcov/ .coverage

# Development workflow
dev-check: format lint test
	@echo "✅ All checks passed!"

pre-commit-run:
	pre-commit run --all-files

pre-commit-check: format lint test
	@echo "✅ Ready to commit!"

# Training shortcuts
train-dummy:
	python scripts/train_mnemosyne.py \
		--model-size small \
		--epochs 2 \
		--batch-size 4 \
		--max-length 128

# Generation shortcuts
generate:
	@if [ -f "checkpoints/mnemosyne/mnemosyne_best.pt" ]; then \
		python scripts/generate.py \
			--checkpoint checkpoints/mnemosyne/mnemosyne_best.pt \
			--prompt "Once upon a time" \
			--max-length 100; \
	else \
		echo "No checkpoint found. Train a model first with 'make train-dummy'"; \
	fi
