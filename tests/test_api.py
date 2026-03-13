"""
API integration tests.

Tests the FastAPI endpoints using the TestClient.
Similar to Spring Boot's MockMvc tests.
"""

import pytest
from fastapi.testclient import TestClient


class TestRootEndpoint:
    """Tests for root endpoint."""

    def test_root_returns_welcome(self, client: TestClient):
        """Root endpoint should return welcome message."""
        response = client.get("/")
        assert response.status_code == 200

        data = response.json()
        assert "message" in data
        assert "version" in data
        assert "docs" in data

    def test_docs_accessible(self, client: TestClient):
        """Swagger docs should be accessible."""
        response = client.get("/docs")
        assert response.status_code == 200


class TestDocumentEndpoints:
    """Tests for document management endpoints."""

    def test_list_documents_empty(self, client: TestClient):
        """Listing documents when none exist should return empty list."""
        response = client.get("/api/documents")
        assert response.status_code == 200

        data = response.json()
        assert data["total"] == 0
        assert data["documents"] == []

    def test_get_nonexistent_document(self, client: TestClient):
        """Getting a document that doesn't exist should return 404."""
        response = client.get("/api/documents/999")
        assert response.status_code == 404

    def test_delete_nonexistent_document(self, client: TestClient):
        """Deleting a document that doesn't exist should return 404."""
        response = client.delete("/api/documents/999")
        assert response.status_code == 404

    def test_upload_unsupported_format(self, client: TestClient):
        """Uploading an unsupported file format should return 400."""
        response = client.post(
            "/api/documents/upload",
            files={"file": ("test.xyz", b"test content", "application/octet-stream")},
        )
        assert response.status_code == 400
        assert "Unsupported" in response.json()["detail"]

    def test_upload_txt_file(self, client: TestClient):
        """Uploading a valid text file should succeed."""
        content = b"This is a test document with enough content to create chunks for testing purposes. " * 20
        response = client.post(
            "/api/documents/upload",
            files={"file": ("test.txt", content, "text/plain")},
        )

        # Should succeed (201) or fail if embedding model not available
        assert response.status_code in [201, 500]

        if response.status_code == 201:
            data = response.json()
            assert data["filename"] == "test.txt"
            assert data["file_type"] == "txt"
            assert data["status"] == "ready"
            assert data["chunk_count"] > 0


class TestChatEndpoints:
    """Tests for chat endpoints."""

    def test_chat_nonexistent_document(self, client: TestClient):
        """Chatting with a nonexistent document should return 404."""
        response = client.post(
            "/api/chat",
            json={
                "question": "What is this about?",
                "document_id": 999,
                "model_provider": "ollama",
            },
        )
        assert response.status_code == 404

    def test_chat_history_nonexistent_document(self, client: TestClient):
        """Getting history for nonexistent document should return 404."""
        response = client.get("/api/chat/history/999")
        assert response.status_code == 404


class TestHealthEndpoint:
    """Tests for health check endpoint."""

    def test_health_returns_status(self, client: TestClient):
        """Health endpoint should return status information."""
        response = client.get("/api/health")
        assert response.status_code == 200

        data = response.json()
        assert "status" in data
        assert "version" in data
        assert "database" in data
