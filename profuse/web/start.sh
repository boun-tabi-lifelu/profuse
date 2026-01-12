#!/bin/bash
# Quick start script for ProFuSE Web Server development

set -e

echo "ProFuSE Web Server - Quick Start"
echo "===================================="
echo ""

# Check if we're in the right directory
if [ ! -f "profuse/web/docker-compose.yml" ]; then
    echo "Error: Please run this script from the repository root"
    exit 1
fi

# Install Python dependencies
echo "Installing Python dependencies..."
pip install -e ".[web]"

# Navigate to web directory
cd profuse/web

# Start Docker services
echo "🐳 Starting Docker services (PostgreSQL + Redis)..."
docker-compose up -d postgres redis

# Wait for services to be ready
echo "⏳ Waiting for services to be ready..."
sleep 5

# Run database migrations
echo "Running database migrations..."
alembic upgrade head

# Start the API server
echo "Starting FastAPI server..."
echo ""
echo "Setup complete!"
echo ""
echo "Access the API at:"
echo "  - Swagger UI: http://localhost:8000/docs"
echo "  - ReDoc:      http://localhost:8000/redoc"
echo "  - Health:     http://localhost:8000/api/healthz"
echo ""
echo "Starting server..."
uvicorn api.main:app --reload
