"""Test configuration and fixtures."""

import pytest
from fastapi.testclient import TestClient

from profuse.web.api.main import app


@pytest.fixture
def client():
    """FastAPI test client."""
    return TestClient(app)


@pytest.fixture
def mock_db():
    """Mock database session."""
    # Will be implemented when we add database models
    pass


@pytest.fixture
def mock_redis():
    """Mock Redis connection."""
    # Will be implemented when we add Redis functionality
    pass
