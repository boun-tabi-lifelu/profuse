"""Configuration settings for ProFuSE Web Server API."""

from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # API Configuration
    api_version: str = "0.1.0"
    backend_version: str = "1.0.0"
    debug: bool = False
    
    # Database Configuration
    database_url: str = "postgresql://profuse:profuse@localhost:5433/profuse"
    database_pool_size: int = 20
    database_max_overflow: int = 10
    
    # Redis Configuration
    redis_url: str = "redis://localhost:6379/0"
    redis_max_connections: int = 50
    
    # CORS Configuration
    cors_origins: list[str] = ["http://localhost:3000", "http://localhost:8000"]
    cors_allow_credentials: bool = True
    cors_allow_methods: list[str] = ["*"]
    cors_allow_headers: list[str] = ["*"]
    
    # Rate Limiting
    rate_limit_enabled: bool = True
    max_predictions_per_hour: int = 10
    max_requests_per_minute: int = 100
    
    # Prediction Settings
    max_sequence_length: int = 10000
    max_proteins_per_request: int = 100
    default_top_n: int = 20
    max_top_n: int = 200
    prediction_timeout_seconds: int = 300  # 5 minutes
    
    # Model Storage
    model_checkpoint_dir: str = "/data/models"
    
    # Data Retention
    prediction_retention_days: int = 7
    
    # Security
    secret_key: Optional[str] = None  # For future auth features
    
    model_config = SettingsConfigDict(
        env_file=Path(__file__).parent.parent / ".env",  # profuse/web/.env
        env_prefix="PROFUSE_",
        case_sensitive=False,
    )


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()
