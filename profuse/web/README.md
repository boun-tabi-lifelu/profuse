# ProFuSE Web Server

NAR-compliant web server for interactive protein function prediction and model comparison.

## Quick Start

### Prerequisites

- Docker and Docker Compose
- Python 3.10+
- Node.js 18+ (for frontend)

### Development Setup

1. **Start backend services:**

```bash
cd profuse/web
docker-compose up -d postgres redis
```

2. **Install Python dependencies:**

```bash
pip install -e ".[web]"
```

3. **Run database migrations:**

```bash
cd profuse/web
alembic upgrade head
```

4. **Start the API server:**

```bash
cd profuse/web
uvicorn api.main:app --reload
```

5. **Access the API:**

- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc
- Health check: http://localhost:8000/api/healthz

### Using Docker Compose

Start all services (database, Redis, API):

```bash
cd profuse/web
docker-compose up
```

## API Endpoints

See the complete OpenAPI specification in `openapi.yaml` or visit `/docs` when running.

### Meta Endpoints (Phase 0 - ✅ Implemented)

- `GET /api/healthz` - Health check
- `GET /api/meta/ontologies` - List supported ontologies
- `GET /api/meta/top-n-options` - Allowed top-N values
- `GET /api/meta/version` - Version information

### Coming Soon

- `GET /api/models` - List available models (Phase 1)
- `POST /api/predict` - Submit prediction jobs (Phase 3)
- `GET /api/benchmarks` - Browse benchmark results (Phase 4)
- `GET /api/benchmarks/{id}/go-terms` - GO term analysis (Phase 4.5)

## Project Structure

```
profuse/web/
├── openapi.yaml              # OpenAPI 3.0.3 specification
├── docker-compose.yml        # Docker services configuration
├── alembic.ini              # Database migration configuration
├── api/                     # FastAPI backend
│   ├── main.py             # Application entry point
│   ├── config.py           # Settings and configuration
│   ├── dependencies.py     # Dependency injection
│   ├── models/             # SQLAlchemy ORM models
│   ├── schemas/            # Pydantic schemas
│   ├── routers/            # API route handlers
│   ├── services/           # Business logic
│   ├── workers/            # Background jobs
│   └── utils/              # Utilities and validators
├── migrations/             # Alembic database migrations
└── docker/                 # Dockerfiles
```

## Configuration

Configuration is managed via environment variables with the `PROFUSE_` prefix:

```bash
# Database
PROFUSE_DATABASE_URL=postgresql://profuse:profuse@localhost:5432/profuse

# Redis
PROFUSE_REDIS_URL=redis://localhost:6379/0

# API Settings
PROFUSE_DEBUG=true
PROFUSE_CORS_ORIGINS='["http://localhost:3000"]'

# Rate Limiting
PROFUSE_MAX_PREDICTIONS_PER_HOUR=10
PROFUSE_MAX_REQUESTS_PER_MINUTE=100
```

Or use a `.env` file in the `profuse/web` directory.

## Development

### Running Tests

```bash
pytest profuse/web/tests/
```

### Creating a Migration

```bash
cd profuse/web
alembic revision --autogenerate -m "Description of changes"
```

### Applying Migrations

```bash
cd profuse/web
alembic upgrade head
```

### Code Formatting

```bash
black profuse/web/
isort profuse/web/
```

## Implementation Status

- ✅ **Phase 0**: Project setup, OpenAPI spec, health checks
- ⏳ **Phase 1**: Model registry (next)
- ⏳ **Phase 2**: Database schema
- ⏳ **Phase 3**: Prediction API
- ⏳ **Phase 4**: Benchmark integration
- ⏳ **Phase 4.5**: GO term analysis
- ⏳ **Phase 5**: Meta endpoints (partially complete)
- ⏳ **Phase 6**: Polish & NAR compliance
- ⏳ **Phase 7**: Production deployment

## Contributing

See the main ProFuSE repository for contribution guidelines.

## License

Same as ProFuSE main project (see root LICENSE file).
