.PHONY: install run test lint frontend docker clean

# Install dependencies
install:
	pip install -r requirements.txt

# Run FastAPI server
run:
	uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

# Run Streamlit frontend
frontend:
	streamlit run frontend/streamlit_app.py --server.port 8501

# Run tests
test:
	pytest tests/ -v

# Run tests with coverage
test-cov:
	pytest tests/ -v --cov=app --cov-report=html

# Lint code
lint:
	ruff check app/ tests/
	ruff format --check app/ tests/

# Format code
format:
	ruff check --fix app/ tests/
	ruff format app/ tests/

# Build and run with Docker
docker:
	docker-compose -f docker/docker-compose.yml up --build

# Stop Docker containers
docker-down:
	docker-compose -f docker/docker-compose.yml down

# Clean generated files
clean:
	rm -rf __pycache__ .pytest_cache htmlcov .coverage
	rm -rf chroma_data/ uploads/ *.db
	find . -type d -name __pycache__ -exec rm -rf {} +
