"""Meta schemas for health checks and version info."""

from datetime import datetime

from pydantic import BaseModel


class HealthResponse(BaseModel):
    """Health check response."""
    
    status: str
    database: str
    redis: str


class VersionInfo(BaseModel):
    """Version information."""
    
    api_version: str
    backend_version: str
    profuse_version: str
    build_date: datetime


class Error(BaseModel):
    """Error response schema."""
    
    detail: str
    code: str | None = None
