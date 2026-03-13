"""
Pytest configuration and shared fixtures.

Fixtures are like Spring Boot's @TestConfiguration - they provide
test instances of services, databases, etc.

Key fixtures:
- test_db: In-memory SQLite database (fresh for each test)
- test_client: FastAPI TestClient for API testing
- sample_text: Example text for testing chunking/embedding
"""

import os
import tempfile

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

# Set test environment variables BEFORE importing app modules
os.environ["DATABASE_URL"] = "sqlite:///./test_data.db"
os.environ["CHROMA_PERSIST_DIR"] = "./test_chroma_data"
os.environ["UPLOAD_DIR"] = "./test_uploads"
os.environ["DEBUG"] = "false"


from app.main import app  # noqa: E402
from app.models.database import Base, get_db  # noqa: E402


# Test database setup
TEST_DATABASE_URL = "sqlite:///./test_data.db"
test_engine = create_engine(TEST_DATABASE_URL, connect_args={"check_same_thread": False})
TestSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)


def override_get_db():
    """Provide test database session."""
    db = TestSessionLocal()
    try:
        yield db
    finally:
        db.close()


# Override the database dependency
app.dependency_overrides[get_db] = override_get_db


@pytest.fixture(autouse=True)
def setup_test_db():
    """Create tables before each test, drop after."""
    Base.metadata.create_all(bind=test_engine)
    yield
    Base.metadata.drop_all(bind=test_engine)


@pytest.fixture
def db_session():
    """Provide a database session for direct DB operations in tests."""
    session = TestSessionLocal()
    try:
        yield session
    finally:
        session.close()


@pytest.fixture
def client():
    """Provide a FastAPI test client."""
    return TestClient(app)


@pytest.fixture
def sample_text() -> str:
    """Sample text for testing document processing and chunking."""
    return """
    Machine Learning Fundamentals

    Machine learning is a subset of artificial intelligence that focuses on
    building systems that learn from data. Instead of being explicitly programmed,
    these systems identify patterns in data and make decisions with minimal
    human intervention.

    Types of Machine Learning

    There are three main types of machine learning: supervised learning,
    unsupervised learning, and reinforcement learning.

    Supervised Learning

    In supervised learning, the algorithm learns from labeled training data.
    The model is trained on input-output pairs, where the desired output is known.
    Common algorithms include linear regression, decision trees, and neural networks.

    Unsupervised Learning

    Unsupervised learning deals with unlabeled data. The algorithm tries to
    find hidden patterns or structures in the data without any predefined labels.
    Clustering and dimensionality reduction are common unsupervised techniques.

    Reinforcement Learning

    In reinforcement learning, an agent learns to make decisions by interacting
    with an environment. The agent receives rewards or penalties based on its
    actions and learns to maximize cumulative reward over time.

    Deep Learning

    Deep learning is a subset of machine learning that uses neural networks
    with multiple layers. These deep neural networks can learn complex patterns
    in large amounts of data. Key architectures include CNNs for images,
    RNNs for sequences, and Transformers for language tasks.
    """


@pytest.fixture
def sample_pdf_path() -> str:
    """Create a temporary PDF file for testing."""
    from PyPDF2 import PdfWriter

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
        writer = PdfWriter()
        # Create a simple PDF with text
        from PyPDF2.generic import ArrayObject

        writer.add_blank_page(width=612, height=792)
        f_path = f.name
        writer.write(f)

    return f_path


@pytest.fixture
def sample_txt_path(sample_text) -> str:
    """Create a temporary text file for testing."""
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".txt", delete=False, encoding="utf-8"
    ) as f:
        f.write(sample_text)
        return f.name
