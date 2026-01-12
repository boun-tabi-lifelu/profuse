"""FastAPI application entry point."""

import importlib.metadata
from contextlib import asynccontextmanager
from datetime import datetime

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .config import get_settings
from .routers import meta

settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    # Startup
    print("ProFuSE Web Server starting...")
    print(f"   API Version: {settings.api_version}")
    print(f"   Debug Mode: {settings.debug}")
    
    yield
    
    # Shutdown
    print("ProFuSE Web Server shutting down...")


# Create FastAPI app
app = FastAPI(
    title="ProFuSE Web Server API",
    description="REST API for protein function prediction and model comparison",
    version=settings.api_version,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=settings.cors_allow_credentials,
    allow_methods=settings.cors_allow_methods,
    allow_headers=settings.cors_allow_headers,
)

# Include routers
app.include_router(meta.router, prefix="/api", tags=["Meta"])

# Root endpoint
@app.get("/")
async def root():
    """Root endpoint - redirect to docs."""
    return JSONResponse({
        "message": "ProFuSE Web Server API",
        "version": settings.api_version,
        "docs": "/docs",
        "health": "/api/healthz"
    })


# Global exception handler
@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Handle unexpected exceptions."""
    return JSONResponse(
        status_code=500,
        content={
            "detail": "Internal server error",
            "code": "INTERNAL_ERROR"
        }
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "profuse.web.api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=settings.debug,
    )
