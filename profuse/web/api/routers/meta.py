"""Meta endpoints for health checks and configuration."""

import importlib.metadata
from datetime import datetime

from fastapi import APIRouter, Depends
from redis.asyncio import Redis
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from ..config import get_settings
from ..dependencies import get_db, get_redis
from ..schemas.meta import HealthResponse, VersionInfo

router = APIRouter()
settings = get_settings()


@router.get("/healthz", response_model=HealthResponse)
async def health_check(
    db: AsyncSession = Depends(get_db),
    redis: Redis = Depends(get_redis),
):
    """
    Health check endpoint.
    
    Verifies database and Redis connectivity.
    """
    # Check database
    db_status = "disconnected"
    try:
        await db.execute(text("SELECT 1"))
        db_status = "connected"
    except Exception as e:
        db_status = f"error: {str(e)}"
    
    # Check Redis
    redis_status = "disconnected"
    try:
        await redis.ping()
        redis_status = "connected"
    except Exception as e:
        redis_status = f"error: {str(e)}"
    
    # Overall status
    status = "ok" if db_status == "connected" and redis_status == "connected" else "degraded"
    
    return {
        "status": status,
        "database": db_status,
        "redis": redis_status
    }


@router.get("/meta/ontologies", response_model=list[str])
async def get_ontologies():
    """
    Get list of supported GO ontologies.
    
    Returns:
        List of ontology codes: ["MF", "BP", "CC"]
    """
    return ["MF", "BP", "CC"]


@router.get("/meta/top-n-options", response_model=list[int])
async def get_top_n_options():
    """
    Get list of allowed top-N values for GO term ranking.
    
    Returns:
        List of allowed N values
    """
    return [10, 20, 50, 100, 200]


@router.get("/meta/version", response_model=VersionInfo)
async def get_version():
    """
    Get API and ProFuSE version information.
    
    Returns:
        Version information including API, backend, and ProFuSE versions
    """
    try:
        profuse_version = importlib.metadata.version("profuse")
    except importlib.metadata.PackageNotFoundError:
        profuse_version = "unknown"
    
    return VersionInfo(
        api_version=settings.api_version,
        backend_version=settings.backend_version,
        profuse_version=profuse_version,
        build_date=datetime.now()
    )
