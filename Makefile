.PHONY: lint format test clean install

install:
	pip install -r requirements.txt
	pre-commit install

format:
	black src/ tests/
	isort src/ tests/

lint:
	flake8 src/ tests/
	black --check src/ tests/
	isort --check-only src/ tests/

test:
	python -m pytest tests/ -v

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete

# Development workflow
dev-check: format lint test
	@echo "✅ All checks passed!"

pre-commit-run:
	pre-commit run --all-files

pre-commit-check: format lint test
	@echo "✅ Ready to commit!"
