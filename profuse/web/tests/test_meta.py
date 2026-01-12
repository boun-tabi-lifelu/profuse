"""Tests for meta endpoints."""

import pytest
from fastapi.testclient import TestClient


def test_root_endpoint(client):
    """Test root endpoint returns API info."""
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert "message" in data
    assert "version" in data
    assert data["version"] == "0.1.0"


def test_health_check(client):
    """Test health check endpoint."""
    response = client.get("/api/healthz")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert "database" in data
    assert "redis" in data


def test_get_ontologies(client):
    """Test ontologies endpoint."""
    response = client.get("/api/meta/ontologies")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)
    assert set(data) == {"MF", "BP", "CC"}


def test_get_top_n_options(client):
    """Test top-N options endpoint."""
    response = client.get("/api/meta/top-n-options")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)
    assert all(isinstance(n, int) for n in data)
    assert 10 in data
    assert 20 in data


def test_get_version(client):
    """Test version endpoint."""
    response = client.get("/api/meta/version")
    assert response.status_code == 200
    data = response.json()
    assert "api_version" in data
    assert "backend_version" in data
    assert "profuse_version" in data
    assert "build_date" in data
    assert data["api_version"] == "0.1.0"


def test_openapi_docs_available(client):
    """Test OpenAPI documentation is available."""
    # Swagger UI
    response = client.get("/docs")
    assert response.status_code == 200
    
    # ReDoc
    response = client.get("/redoc")
    assert response.status_code == 200
    
    # OpenAPI JSON
    response = client.get("/openapi.json")
    assert response.status_code == 200
    data = response.json()
    assert "openapi" in data
    assert data["info"]["title"] == "ProFuSE Web Server API"
