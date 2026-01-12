# ProFuSE Web Server Implementation Plan

## Overview
Build a NAR-compliant web server for ProFuSE that enables interactive protein function prediction and model comparison. The system will support both sequence-based and structure-based predictions using pre-trained models from the ProFuSE ecosystem.

**API Version**: 0.1.0 (OpenAPI 3.0.3)  
**Target URL**: https://profuse.example.org/api  
**OpenAPI Specification**: Complete contract in `profuse/web/openapi.yaml`

## Technology Stack

### Backend
- **Framework**: FastAPI (Python 3.10+)
- **Database**: PostgreSQL 14+ with SQLAlchemy ORM
- **Migrations**: Alembic
- **Job Queue**: Redis + RQ (for async prediction tasks)
- **Validation**: Pydantic v2 (matching OpenAPI schemas)
- **Testing**: pytest + httpx
- **API Documentation**: FastAPI auto-docs (Swagger UI + ReDoc)

### Frontend
- **Framework**: React 18 + TypeScript
- **Meta-framework**: Next.js 14 (App Router)
- **Styling**: Tailwind CSS + shadcn/ui components
- **State Management**: React Query (TanStack Query)
- **Charts**: Recharts or D3.js
- **Forms**: React Hook Form + Zod

### Deployment
- **Web Server**: Nginx (reverse proxy)
- **ASGI Server**: Uvicorn/Gunicorn
- **SSL**: Let's Encrypt (Certbot)
- **Containerization**: Docker + Docker Compose
- **CI/CD**: GitHub Actions

## API Endpoints (from OpenAPI Spec)

### Prediction
- `POST /api/predict` - Submit proteins for prediction (202 Accepted)
- `GET /api/predictions/{run_id}` - Get prediction status and results

### Models
- `GET /api/models` - List available models
- `GET /api/models/{model_id}` - Get model details

### Benchmarks
- `GET /api/benchmarks` - List benchmarks (CAFA3, CAFA5, etc.)
- `GET /api/benchmarks/{benchmark_id}/models` - Get metrics for all models
- `GET /api/benchmarks/{benchmark_id}/models/{model_id}` - Get detailed model metrics

### GO Terms
- `GET /api/benchmarks/{benchmark_id}/go-terms` - List GO terms with stats (paginated)
- `GET /api/benchmarks/{benchmark_id}/go-terms/{go_id}` - Per-model metrics for GO term

### Meta
- `GET /api/healthz` - Health check
- `GET /api/meta/ontologies` - List supported ontologies ([MF, BP, CC])
- `GET /api/meta/top-n-options` - Allowed top-N values
- `GET /api/meta/version` - API and ProFuSE version info

## Architecture

```
profuse/
├── web/
│   ├── __init__.py
│   ├── openapi.yaml           # OpenAPI 3.0.3 specification
│   ├── api/                    # FastAPI backend
│   │   ├── __init__.py
│   │   ├── main.py            # FastAPI app entry
│   │   ├── config.py          # Settings (Pydantic BaseSettings)
│   │   ├── dependencies.py    # Dependency injection
│   │   ├── models/            # SQLAlchemy models
│   │   │   ├── __init__.py
│   │   │   ├── model.py       # Registered models
│   │   │   ├── benchmark.py   # Benchmark datasets
│   │   │   ├── prediction.py  # Prediction runs
│   │   │   ├── metrics.py     # BenchmarkMetrics
│   │   │   └── go_term.py     # GO terms and per-term metrics
│   │   ├── schemas/           # Pydantic schemas (match OpenAPI)
│   │   │   ├── __init__.py
│   │   │   ├── model.py       # ModelInfo
│   │   │   ├── prediction.py  # PredictionRequest, PredictionRunDetail
│   │   │   ├── benchmark.py   # BenchmarkInfo, BenchmarkMetrics
│   │   │   ├── go_term.py     # GoTermSummary, GoTermMetrics
│   │   │   └── meta.py        # VersionInfo, Error
│   │   ├── routers/           # API endpoints
│   │   │   ├── __init__.py
│   │   │   ├── models.py      # /api/models
│   │   │   ├── predict.py     # /api/predict, /api/predictions/{run_id}
│   │   │   ├── benchmarks.py  # /api/benchmarks/*
│   │   │   ├── go_terms.py    # /api/benchmarks/{id}/go-terms
│   │   │   └── meta.py        # /api/healthz, /api/meta/*
│   │   ├── services/          # Business logic
│   │   │   ├── __init__.py
│   │   │   ├── model_registry.py
│   │   │   ├── prediction_service.py
│   │   │   ├── benchmark_service.py
│   │   │   └── go_term_service.py
│   │   ├── workers/           # Background jobs
│   │   │   ├── __init__.py
│   │   │   └── prediction_worker.py
│   │   └── utils/
│   │       ├── __init__.py
│   │       └── validators.py
│   ├── frontend/              # Next.js app
│   │   ├── package.json
│   │   ├── tsconfig.json
│   │   ├── next.config.js
│   │   ├── tailwind.config.js
│   │   ├── app/
│   │   │   ├── layout.tsx
│   │   │   ├── page.tsx       # Home page
│   │   │   ├── models/
│   │   │   │   └── page.tsx   # Model browser
│   │   │   ├── predict/
│   │   │   │   └── page.tsx   # Prediction interface
│   │   │   ├── benchmarks/
│   │   │   │   ├── page.tsx   # Benchmark list
│   │   │   │   └── [id]/
│   │   │   │       ├── page.tsx      # Benchmark detail
│   │   │   │       └── go-terms/
│   │   │   │           ├── page.tsx           # GO term browser
│   │   │   │           └── [go_id]/page.tsx   # GO term detail
│   │   │   └── help/
│   │   │       └── page.tsx   # Documentation
│   │   ├── components/
│   │   │   ├── ui/            # shadcn components
│   │   │   ├── PredictionForm.tsx
│   │   │   ├── ModelCard.tsx
│   │   │   ├── MetricsTable.tsx
│   │   │   ├── GoTermBrowser.tsx
│   │   │   └── ProteinViewer.tsx (future)
│   │   └── lib/
│   │       ├── api.ts         # API client (generated from OpenAPI)
│   │       └── utils.ts
│   ├── migrations/            # Alembic migrations
│   │   └── versions/
│   ├── docker/
│   │   ├── Dockerfile.api
│   │   ├── Dockerfile.frontend
│   │   └── nginx.conf
│   ├── docker-compose.yml
│   ├── alembic.ini
│   └── README.md
```

## Database Schema (Aligned with OpenAPI)

### Model
Matches `ModelInfo` schema from OpenAPI
```python
class Model(Base):
    id: str (primary key)          # e.g., "deepfri_mf", "esm2_bp"
    name: str                       # Display name
    description: str
    ontologies: List[str]           # ["MF", "BP", "CC"]
    input_type: Enum["sequence", "structure", "hybrid"]
    reference: str                  # Citation or DOI
    url: str (nullable)             # External link
    is_active: bool
    checkpoint_path: str            # Internal: path to model weights
    config: JSON                    # Internal: model config
    created_at: datetime
    updated_at: datetime
```

### Benchmark
Matches `BenchmarkInfo` schema
```python
class Benchmark(Base):
    id: str (primary key)           # "cafa3", "cafa5", "pdbch"
    name: str                       # "CAFA3", "CAFA5"
    description: str
    type: Enum["CAFA", "custom"]
    year: int (nullable)
    dataset_path: str               # Internal: path to dataset
    num_proteins: int
    ontologies: List[str]           # ["MF", "BP", "CC"]
    created_at: datetime
```

### PredictionRun
Matches `PredictionRunDetail` schema
```python
class PredictionRun(Base):
    run_id: str (primary key, UUID)
    status: Enum["queued", "running", "finished", "failed"]
    submitted_at: datetime
    finished_at: datetime (nullable)
    inputs: JSON                    # Array<ProteinInput>: [{uniprot_id?, sequence?, structure_id?}, ...]
    models: List[str]               # Model IDs to run
    ontologies: List[str]           # ["MF", "BP", "CC"]
    top_n: int                      # Number of top GO terms (default 20)
    predictions: JSON (nullable)    # Array<PredictionPerModel> when finished
    error_message: str (nullable)
```

### BenchmarkMetrics
Matches `BenchmarkMetrics` and `BenchmarkMetricsDetail` schemas
```python
class BenchmarkMetrics(Base):
    id: UUID (primary key)
    benchmark_id: ForeignKey(Benchmark)
    model_id: ForeignKey(Model)
    ontology: Enum["MF", "BP", "CC"]
    fmax: float
    wfmax: float                    # Weighted Fmax
    wsmin: float                    # Weighted Smin
    rare_term_fmax: float (nullable)
    coherence_score: float (nullable)
    consistency_score: float (nullable)
    calibration_brier: float (nullable)
    calibration_curve: JSON (nullable)     # [{prob_bin_center, mean_confidence, empirical_frequency}, ...]
    threshold_details: JSON (nullable)     # [{threshold, precision, recall}, ...]
    created_at: datetime
```

### GoTerm
Matches `GoTermSummary` schema
```python
class GoTerm(Base):
    go_id: str (primary key)        # "GO:0000166"
    name: str                       # "nucleotide binding"
    ontology: Enum["MF", "BP", "CC"]
    information_content: float (nullable)
    definition: str (nullable)
```

### GoTermBenchmarkStats
Aggregated statistics per GO term per benchmark
```python
class GoTermBenchmarkStats(Base):
    id: UUID (primary key)
    benchmark_id: ForeignKey(Benchmark)
    go_id: ForeignKey(GoTerm)
    n_proteins: int                 # Number of proteins annotated with this term
    average_topn_hit_rate: float    # Average hit rate across models (at default N)
```

### GoTermModelMetrics
Matches `GoTermMetrics.per_model` array items
```python
class GoTermModelMetrics(Base):
    id: UUID (primary key)
    benchmark_id: ForeignKey(Benchmark)
    model_id: ForeignKey(Model)
    go_id: ForeignKey(GoTerm)
    topn_hit_rates: JSON            # [{n: 10, hit_rate: 0.75}, {n: 20, hit_rate: 0.82}, ...]
    fmax: float (nullable)
```

## Implementation Phases

### Phase 0: Project Setup (Week 1)
**Goal**: Set up development environment and OpenAPI-driven project structure

**Tasks**:
1. Create `profuse/web/` directory structure
2. **Create OpenAPI specification** (`openapi.yaml`)
   - Copy provided OpenAPI 3.0.3 spec
   - Validate with OpenAPI linter
3. Set up FastAPI backend
   - Initialize FastAPI app with CORS middleware
   - Link OpenAPI spec: `app = FastAPI(openapi_url="/openapi.json")`
   - Configure Pydantic settings (DATABASE_URL, REDIS_URL, etc.)
   - Set up SQLAlchemy engine and session management
4. Initialize Next.js frontend
   - `npx create-next-app@latest profuse/web/frontend --typescript --tailwind --app`
   - Install: `@tanstack/react-query`, `axios`, `zod`, `react-hook-form`
   - Set up shadcn/ui: `npx shadcn-ui@latest init`
   - Generate TypeScript API client from OpenAPI spec (use `openapi-typescript` or similar)
5. Configure Docker Compose
   - Services: postgres, redis, api, frontend, nginx
   - Volume mounts for development
6. Set up Alembic for database migrations
7. Create initial empty database models

**Deliverables**:
- Working Docker Compose setup
- FastAPI serving at `http://localhost:8000`
- Next.js serving at `http://localhost:3000`
- PostgreSQL + Redis running
- OpenAPI spec at `/openapi.json`
- Auto-generated docs at `/docs` (Swagger UI) and `/redoc`
- Health check endpoint: `GET /api/healthz` returns 200

---

### Phase 1: Model Registry (Week 1-2)
**Goal**: Create a registry system for ProFuSE models (matches `/api/models` endpoints)

**Backend Tasks**:
1. Define `Model` SQLAlchemy model (see schema above)
2. Create Pydantic schemas matching OpenAPI:
   - `ModelInfo` (response schema)
   - `ModelCreate` (internal, for registration)
3. Implement `ModelRegistry` service
   - Register models from checkpoint paths
   - Load models lazily (cached in memory)
   - Validate model compatibility with ontologies
4. Create API endpoints (`routers/models.py`):
   - `GET /api/models`
     - Returns: `Array<ModelInfo>`
     - All active models
   - `GET /api/models/{model_id}`
     - Returns: `ModelInfo` or 404 `Error`
     - Single model details
   - `POST /api/models/register` (admin, optional for v1)
5. Write unit tests for model registry
6. Validate responses against OpenAPI schema

**Frontend Tasks**:
1. Generate TypeScript types from OpenAPI spec
2. Create `ModelCard` component
3. Build model browser page (`app/models/page.tsx`)
   - Grid/list view of available models
   - Filter by ontology (MF/BP/CC), input_type
   - Search by name
4. Set up React Query for data fetching

**Integration**:
- Wire up existing ProFuSE models (ESM2, ProtBERT, fused models)
- Register CAFA3/CAFA5 trained checkpoints

**Deliverables**:
- Model registry API working
- Responses match OpenAPI `ModelInfo` schema
- Frontend displays registered models
- At least 3 models registered and browsable

---

### Phase 2: Database Schema (Week 2)
**Goal**: Implement complete database schema matching OpenAPI contracts

**Tasks**:
1. Create all SQLAlchemy models (see Database Schema section above)
   - Model, Benchmark, PredictionRun
   - BenchmarkMetrics, GoTerm, GoTermBenchmarkStats, GoTermModelMetrics
2. Create Alembic migration for all tables
3. Add indexes on frequently queried fields:
   - `Model.id`, `Benchmark.id`, `PredictionRun.run_id`
   - `BenchmarkMetrics(benchmark_id, model_id, ontology)`
   - `GoTermModelMetrics(benchmark_id, go_id, model_id)`
4. Set up cascading deletes where appropriate
5. Write database utility functions (get_db session, connection pooling)
6. Create seed script for sample data

**Deliverables**:
- Complete database schema
- Migrations tested locally
- Database seed script with sample benchmarks and models
- All foreign key relationships working

---

### Phase 3: Prediction API (Week 3-4)
**Goal**: Enable protein function prediction via API (matches `/api/predict` endpoints)

**Backend Tasks**:
1. Implement `PredictionService`
   - Validate input: `PredictionRequest` schema
     - `inputs: Array<ProteinInput>` (each has uniprot_id OR sequence, optional structure_id)
     - `models: Array<string>` (model IDs)
     - `ontologies: Array<"MF"|"BP"|"CC">` (default all)
     - `top_n: int` (default 20, max 200)
   - Create `PredictionRun` in database with `status="queued"`
   - Enqueue job to Redis/RQ
   - Return `PredictionRunCreated` (202 Accepted)
2. Create `PredictionWorker` (background job)
   - Load models from registry (by model_id)
   - For each protein input:
     - Fetch sequence (from UniProt if uniprot_id provided)
     - Run inference using `profuse.inference.run_inference()`
     - Handle sequence preprocessing (ESM2 tokenization)
     - Handle structure_id references (PDB/AFDB lookups)
   - For each model × protein × ontology:
     - Generate predictions: `Array<PredictedTerm>`
       - `go_id`, `name`, `score`, `rank`, `is_rare`, `in_benchmark`
   - Store results in `predictions` JSON field
   - Update `status="finished"` and `finished_at`
3. API endpoints (`routers/predict.py`):
   - `POST /api/predict`
     - Body: `PredictionRequest`
     - Returns: `PredictionRunCreated` (202)
   - `GET /api/predictions/{run_id}`
     - Returns: `PredictionRunDetail`
     - Includes `predictions: Array<PredictionPerModel>` when status=finished
4. Add rate limiting (max 10 concurrent jobs per IP)
5. Handle errors gracefully (set `status="failed"`, populate `error_message`)

**Frontend Tasks**:
1. Create `PredictionForm` component
   - Multiple protein inputs (uniprot_id OR sequence text)
   - Model multi-select (from `/api/models`)
   - Ontology checkboxes (MF/BP/CC)
   - Top-N slider (use `/api/meta/top-n-options`)
   - Submit button
2. Build prediction page (`app/predict/page.tsx`)
   - Form for new predictions
   - Display prediction status (polling `/api/predictions/{run_id}` every 2s)
   - Show GO term results in expandable table
     - Columns: GO ID, Name, Score, Rank, Rare?, In Benchmark?
   - Export results as CSV/JSON
3. Add loading spinner and error handling
4. Implement polling with React Query (`refetchInterval`)

**Integration**:
- Use `profuse.inference.run_inference()` in worker
- Reuse existing model loading logic
- Apply GO propagation to predictions

**Deliverables**:
- Working prediction API matching OpenAPI spec
- Frontend form submits predictions
- Results displayed with GO terms and confidence scores
- Batch prediction working (multiple proteins per run)
- Polling and status updates working

---

### Phase 4: Benchmark Integration (Week 4-5)
**Goal**: Display pre-computed benchmark results (matches `/api/benchmarks` endpoints)

**Backend Tasks**:
1. Create seed script for benchmarks
   - Register CAFA3, CAFA5, PDBch in `Benchmark` table
   - Store metadata: `type="CAFA"`, `year`, `num_proteins`, `ontologies`
2. Pre-compute evaluation metrics
   - Run `profuse.evaluation.evaluation.evaluate()` offline for each model × benchmark × ontology
   - Store in `BenchmarkMetrics` table:
     - `fmax`, `wfmax`, `wsmin`, `rare_term_fmax`
     - `coherence_score`, `consistency_score`, `calibration_brier`
     - `calibration_curve`, `threshold_details` (for detailed view)
3. Implement `BenchmarkService`
   - Query metrics with filters (ontology, model_ids)
4. API endpoints (`routers/benchmarks.py`):
   - `GET /api/benchmarks`
     - Returns: `Array<BenchmarkInfo>`
   - `GET /api/benchmarks/{benchmark_id}/models?ontology=MF`
     - Query param: `ontology` (optional filter)
     - Returns: `Array<BenchmarkMetrics>` (all models for this benchmark)
   - `GET /api/benchmarks/{benchmark_id}/models/{model_id}`
     - Returns: `BenchmarkMetricsDetail` (includes calibration_curve, threshold_details)
5. Validate responses against OpenAPI schemas

**Frontend Tasks**:
1. Create benchmark list page (`app/benchmarks/page.tsx`)
   - Display CAFA3, CAFA5, PDBch with descriptions
2. Create benchmark detail page (`app/benchmarks/[id]/page.tsx`)
   - Ontology selector tabs (MF/BP/CC)
   - Metrics table:
     - Columns: Model, Fmax, wFmax, wSmin, Rare Fmax, ...
     - Sortable columns
     - Highlight best scores
   - Click model row to see detailed metrics
3. Create model detail modal/page
   - Calibration curve chart
   - Precision-Recall curves (from threshold_details)
4. Add charts for visual comparison
   - Bar charts for Fmax comparison
   - Overlaid PR curves

**Deliverables**:
- Benchmark data accessible via API
- Frontend displays CAFA3/CAFA5/PDBch results
- Metrics tables sortable and filterable
- Charts rendering correctly
- All responses match OpenAPI schemas

---

### Phase 4.5: GO Term Analysis (Week 5)
**Goal**: Implement GO-term–specific performance analysis (matches `/api/benchmarks/{id}/go-terms` endpoints)

**Backend Tasks**:
1. Load GO ontology
   - Use `profuse.evaluation.go_propagation` for ontology handling
   - Parse OBO file, build term hierarchy
2. Compute information content
   - Calculate from benchmark annotation frequencies
   - Store in `GoTerm.information_content`
3. Populate `GoTerm` table
   - All GO terms from benchmarks
   - Store `go_id`, `name`, `ontology`, `information_content`, `definition`
4. Pre-compute per-term metrics
   - For each benchmark × GO term:
     - Count proteins annotated with term → `GoTermBenchmarkStats.n_proteins`
     - For each model:
       - Compute top-N hit rates for N ∈ [10, 20, 50, 100, 200]
       - Compute per-term Fmax
       - Store in `GoTermModelMetrics`
     - Compute average hit rate across models → `GoTermBenchmarkStats.average_topn_hit_rate`
5. Implement `GoTermService`
   - Pagination support
   - Search by GO ID or name substring (case-insensitive)
   - Filter by ontology
6. API endpoints (`routers/go_terms.py`):
   - `GET /api/benchmarks/{benchmark_id}/go-terms`
     - Query params:
       - `ontology` (optional): Filter by MF/BP/CC
       - `q` (optional): Search GO ID or name
       - `page` (default 1), `page_size` (default 50, max 200)
     - Returns: `GoTermListResponse`
       - `items: Array<GoTermSummary>`
       - `page`, `page_size`, `total_items`
   - `GET /api/benchmarks/{benchmark_id}/go-terms/{go_id}`
     - Returns: `GoTermMetrics`
       - `benchmark_id`, `go_id`, `name`, `ontology`, `n_proteins`
       - `per_model: Array<{model_id, topn_hit_rates: Array<{n, hit_rate}>, fmax}>`
7. Validate responses against OpenAPI schemas

**Frontend Tasks**:
1. Create GO term browser page (`app/benchmarks/[id]/go-terms/page.tsx`)
   - Searchable/filterable table
   - Columns: GO ID, Name, Ontology, IC, # Proteins, Avg Hit Rate
   - Pagination controls
   - Click row to navigate to term detail page
2. Create GO term detail page (`app/benchmarks/[id]/go-terms/[go_id]/page.tsx`)
   - Term definition and ontology
   - Table: Model comparison for this term
     - Columns: Model, Top-10, Top-20, Top-50, Top-100, Fmax
   - Chart: Top-N hit rates across models
     - X-axis: N values (10, 20, 50, 100)
     - Y-axis: Hit rate
     - Multiple lines (one per model)
3. Add GO term search to benchmark detail page

**Deliverables**:
- GO term API endpoints working
- Frontend displays searchable/paginated GO term list
- Per-term model comparison visualizations
- Information content and rarity metrics visible
- All responses match OpenAPI schemas

---

### Phase 5: Meta Endpoints (Week 5-6)
**Goal**: Implement utility/metadata endpoints (matches `/api/meta/*` and `/api/healthz`)

**Backend Tasks**:
1. Create meta router (`routers/meta.py`)
2. Implement endpoints:
   - `GET /api/healthz`
     - Check database connection
     - Check Redis connection
     - Return 200 OK or 503 Service Unavailable
   - `GET /api/meta/ontologies`
     - Return `["MF", "BP", "CC"]`
   - `GET /api/meta/top-n-options`
     - Return `[10, 20, 50, 100, 200]` (allowed N values)
   - `GET /api/meta/version`
     - Return `VersionInfo`:
       - `api_version: "0.1.0"`
       - `backend_version: "1.0.0"`
       - `profuse_version: <from importlib.metadata>`
       - `build_date: <ISO 8601 timestamp>`
3. Validate responses against OpenAPI schemas

**Frontend Tasks**:
1. Use `/api/meta/ontologies` to populate ontology selectors dynamically
2. Use `/api/meta/top-n-options` to:
   - Populate top-N slider/dropdown in prediction form
   - Validate user input
3. Display version info in footer
4. Implement health check monitoring (optional, for admin dashboard)

**Deliverables**:
- All meta endpoints working
- Frontend dynamically uses meta endpoint data
- Version info visible in UI footer
- Health check reliable

---

### Phase 6: Polish & NAR Compliance (Week 6-7)
**Goal**: Ensure NAR requirements are met and UI is production-ready

**NAR Requirements Checklist**:
- [ ] HTTPS enabled with valid certificate
- [ ] Free and open access (no login required)
- [ ] Sample data provided for testing
- [ ] Help/documentation pages
- [ ] API documentation (OpenAPI/Swagger)
- [ ] Stable URLs (proper routing)
- [ ] Privacy policy (if collecting data)
- [ ] Contact information
- [ ] Citation information
- [ ] Source code link (GitHub)

**Tasks**:
1. Create help pages (`app/help/page.tsx`)
   - Tutorial: "How to predict protein function"
   - API documentation (link to Swagger UI)
   - Model descriptions and references
   - Citation/attribution (ProFuSE paper)
   - Contact information
2. Add sample data
   - Pre-loaded example sequences (e.g., P53_HUMAN, INSULIN_HUMAN)
   - "Try Example" buttons in prediction form
   - Example results pre-computed and cached
3. Enhance FastAPI auto-docs
   - Ensure OpenAPI spec is complete with descriptions
   - Add example requests/responses to `openapi.yaml`
   - Test Swagger UI at `/docs` and ReDoc at `/redoc`
   - Validate all endpoints match spec
4. Implement comprehensive error handling
   - User-friendly error messages
   - Graceful degradation
   - 400 Bad Request for invalid input
   - 404 Not Found for missing resources
   - 500 Internal Server Error with logging
5. Add footer with:
   - Links to paper, GitHub, contact
   - License information (MIT/Apache)
   - Version info (from `/api/meta/version`)
6. Improve UX:
   - Loading states for all async operations
   - Empty states (e.g., "No predictions yet")
   - Toast notifications for success/error
   - Responsive design (mobile-friendly)
7. Write comprehensive README for `profuse/web/`
   - Setup instructions
   - API documentation link
   - Deployment guide

**Deliverables**:
- All NAR requirements met
- Help pages complete with tutorials
- Sample data working
- Professional UI/UX
- OpenAPI spec complete and validated
- README documentation

---

### Phase 7: Deployment (Week 7-8)
**Goal**: Deploy to production server with HTTPS

**Infrastructure Tasks**:
1. Set up production server (Ubuntu 22.04 recommended)
2. Install Docker + Docker Compose
3. Configure Nginx reverse proxy
   - Route `/` to Next.js frontend
   - Route `/api` to FastAPI backend
   - Serve static files efficiently
   - Enable gzip compression
4. Set up SSL with Let's Encrypt
   - Automated renewal with Certbot
   - Force HTTPS redirects
5. Configure environment variables
   - Use `.env.production`
   - Secure database credentials (use secrets management)
6. Set up PostgreSQL backup strategy
   - Daily automated backups
   - Offsite storage (S3 or similar)
7. Configure Redis persistence (RDB + AOF)
8. Set up logging and monitoring
   - Application logs → /var/log/ or centralized logging
   - Error tracking (Sentry optional)
   - Uptime monitoring
9. Configure firewall (UFW)
   - Allow 80 (HTTP, for redirect)
   - Allow 443 (HTTPS)
   - Block direct access to postgres/redis ports

**CI/CD Tasks**:
1. Create GitHub Actions workflow
   - Run tests on PR
   - Lint code (black, flake8, eslint)
   - Build Docker images
   - Push to Docker registry
   - Deploy to production on merge to main
2. Set up health checks
   - Monitor `/api/healthz` endpoint
   - Restart services on failure
   - Email/Slack alerts

**Performance Tasks**:
1. Enable frontend caching
   - Static assets with long cache headers
   - API response caching with Redis (for benchmarks, models)
2. Optimize Docker images
   - Multi-stage builds
   - Minimize layer sizes
   - Use Alpine-based images where appropriate
3. Database query optimization
   - Add indexes where needed (already done in Phase 2)
   - Use connection pooling (pgbouncer optional)
   - Optimize complex queries (EXPLAIN ANALYZE)
4. Load testing
   - Test with 50+ concurrent users
   - Identify bottlenecks
   - Tune worker pool sizes

**Security Tasks**:
1. Input validation (already done with Pydantic)
2. Rate limiting (already done in Phase 3)
3. CORS configuration (restrict origins in production)
4. SQL injection protection (SQLAlchemy ORM handles this)
5. Secrets management (never commit credentials)

**Deliverables**:
- Production deployment at `https://profuse.example.org`
- SSL certificate valid and auto-renewing
- All services running smoothly
- CI/CD pipeline operational
- Monitoring and logging in place
- Backups configured
- Load tested and optimized

---

## Testing Strategy

### Backend Tests
- **Unit tests**: Test services in isolation with mocked dependencies
  - Test model registry, prediction service, GO term service
- **Integration tests**: Test API endpoints with test database
  - Use pytest fixtures for database setup/teardown
  - Test all OpenAPI endpoints
  - Validate response schemas against OpenAPI spec
- **Worker tests**: Test background jobs with mock models
  - Test prediction worker with sample data

### Frontend Tests
- **Component tests**: React Testing Library
  - Test form validation, button interactions
- **E2E tests**: Playwright (optional)
  - Test full prediction workflow
  - Test benchmark browsing

### Test Coverage Goals
- Backend: >80%
- Critical paths: 100% (prediction, benchmark metrics)

### Schema Validation
- Use `openapi-spec-validator` to validate `openapi.yaml`
- Use `pytest-openapi` to validate API responses against spec

---

## Security Considerations

1. **Input Validation**
   - Validate protein sequences (only standard amino acids + X)
   - Limit sequence length (max 10,000 residues)
   - Sanitize user inputs (no SQL injection via ORM)
   - Validate GO IDs (GO:\d{7} format)

2. **Rate Limiting**
   - Max 10 prediction runs per IP per hour
   - Max 100 API requests per IP per minute
   - Use Redis for distributed rate limiting

3. **Authentication** (optional for v1)
   - Can add OAuth2 later if needed
   - For now, track by IP address

4. **CORS**
   - Allow all origins in development
   - Restrict origins in production (e.g., only `profuse.example.org`)

5. **SQL Injection**
   - Use SQLAlchemy ORM (parameterized queries)
   - Never use raw SQL with user input

6. **Data Privacy**
   - No PII collection
   - IP addresses for rate limiting only (not stored long-term)
   - Optional: Add privacy policy page

---

## Performance Targets

- **Prediction Latency**: <30s for sequence-only, <60s with structure
- **API Response Time**: <200ms for GET endpoints (excluding predictions)
- **Frontend Load Time**: <2s (FCP), <4s (LCP)
- **Concurrent Users**: Support 50+ simultaneous predictions
- **Database Queries**: <100ms for 95th percentile
- **GO Term Search**: <500ms for paginated results with search

---

## Future Enhancements (Post-Launch)

1. **User Accounts**
   - Save prediction history
   - Private models
   - API keys for programmatic access

2. **Batch Predictions**
   - Upload FASTA file with multiple sequences
   - Download results as ZIP

3. **Protein Structure Visualization**
   - Integrate Mol* viewer
   - Highlight predicted functional residues
   - Map GO terms to structure

4. **Custom Model Training**
   - Upload your own dataset
   - Fine-tune ProFuSE models
   - Benchmark your model

5. **Real-time Collaboration**
   - Share comparison results
   - Collaborative annotation

6. **Advanced Filtering**
   - Filter GO terms by evidence code
   - Filter by confidence threshold
   - Filter by rare vs. common terms

7. **Notification System**
   - Email when long jobs complete
   - WebSocket updates for real-time status

8. **Model Comparison (Phase 5 from original plan)**
   - Side-by-side comparison interface
   - Statistical significance tests
   - Export comparison reports

9. **AlphaFold Integration**
   - Fetch structures from AFDB
   - Run structure-based predictions automatically

10. **GO Term Enrichment Analysis**
    - Upload list of proteins
    - Find enriched GO terms
    - Visualize with network graphs

---

## Timeline Summary

| Phase | Duration | Cumulative | Key Deliverables |
|-------|----------|------------|------------------|
| Phase 0: Setup | 1 week | Week 1 | OpenAPI spec, Docker setup, health check |
| Phase 1: Model Registry | 1 week | Week 2 | `/api/models` endpoints, model browser |
| Phase 2: Database Schema | 1 week | Week 2 | Complete DB schema, migrations |
| Phase 3: Prediction API | 2 weeks | Week 4 | `/api/predict` working, batch predictions |
| Phase 4: Benchmarks | 1 week | Week 5 | `/api/benchmarks` with metrics tables |
| Phase 4.5: GO Terms | 1 week | Week 5 | `/api/benchmarks/{id}/go-terms` with search |
| Phase 5: Meta Endpoints | 0.5 week | Week 6 | `/api/meta/*` and `/api/healthz` |
| Phase 6: Polish | 1 week | Week 7 | NAR compliance, help pages, UX polish |
| Phase 7: Deployment | 1 week | Week 8 | Production deployment, CI/CD, monitoring |

**Total Estimated Time**: 8 weeks (2 months)

---

## Success Metrics

1. **Functionality**
   - All OpenAPI endpoints implemented and tested
   - <1% error rate on valid inputs
   - All response schemas match OpenAPI spec

2. **Performance**
   - 95% of predictions complete within 60s
   - 99.9% API uptime
   - <200ms response time for GET endpoints

3. **User Experience**
   - <5% bounce rate on landing page
   - Positive feedback from beta testers
   - Sample predictions work 100% of the time

4. **NAR Compliance**
   - All checklist items complete
   - Passes NAR database review

5. **Code Quality**
   - >80% test coverage
   - All tests passing
   - No critical security vulnerabilities

---

## Key Dependencies on Existing ProFuSE Code

1. **Model Loading**: `profuse.models.lightning_module.LightningProteinModel`
2. **Inference**: `profuse.inference.run_inference()`
3. **Evaluation**: `profuse.evaluation.evaluation.evaluate()`
4. **Data Loading**: `profuse.io.cafa5.CAFA5Loader`, `profuse.io.pdbch.PDBchLoader`
5. **Comparison Utils**: `profuse.data.comparison_utils.compare_datasets()`
6. **GO Propagation**: `profuse.evaluation.go_propagation.propagate_annotations()`
7. **GO Ontology**: `profuse.data.downloaders` (for OBO file)

---

## Open Questions / Decisions Needed

1. **Model Storage**: Where to host pre-trained model checkpoints?
   - Recommendation: HuggingFace Hub or S3
2. **Compute Resources**: Does the server have GPU access?
   - If CPU-only, need to optimize inference speed
3. **Domain Name**: What domain will be used?
   - Example: `https://profuse.example.org`
   - Affects SSL setup and CORS configuration
4. **User Limits**: How many concurrent jobs should be allowed?
   - Recommendation: 10 per IP per hour
5. **Data Retention**: How long to keep prediction results?
   - Recommendation: 7 days, then auto-delete
6. **Backup Strategy**: Daily automated backups? Where to store?
   - Recommendation: S3 or similar object storage
7. **Monitoring**: Use Sentry for error tracking?
   - Optional but recommended
8. **GO Ontology Version**: Which version to use?
   - Recommendation: Use same version as benchmarks (e.g., GO 2023-01-01)
9. **Structure Input**: Support PDB file uploads or just IDs?
   - Phase 1: IDs only (PDB/AFDB), Phase 2: file uploads

---

## Getting Started

To begin implementation, start with **Phase 0**:

```bash
cd /Users/omerozanmart/Desktop/profuse
mkdir -p profuse/web/api profuse/web/frontend
cd profuse/web

# Create OpenAPI specification
touch openapi.yaml
# Copy the provided OpenAPI 3.0.3 spec into this file

# Initialize backend
mkdir -p api/models api/schemas api/routers api/services api/workers api/utils
touch api/__init__.py api/main.py api/config.py api/dependencies.py

# Initialize frontend
npx create-next-app@latest frontend --typescript --tailwind --app

# Create docker-compose.yml
touch docker-compose.yml

# Create alembic.ini
touch alembic.ini
mkdir -p migrations/versions
```

**Next Steps**:
1. Populate `openapi.yaml` with the provided OpenAPI 3.0.3 specification
2. Set up FastAPI app to serve OpenAPI spec at `/openapi.json`
3. Configure PostgreSQL and Redis in `docker-compose.yml`
4. Create initial Alembic migration (empty database)
5. Confirm health check endpoint works: `curl http://localhost:8000/api/healthz`
6. Generate TypeScript API client from OpenAPI spec for frontend
7. Proceed to **Phase 1** (Model Registry)

---

## OpenAPI Spec Integration Checklist

- [ ] `openapi.yaml` created and validated with `openapi-spec-validator`
- [ ] FastAPI app serves OpenAPI spec at `/openapi.json`
- [ ] Swagger UI available at `/docs`
- [ ] ReDoc available at `/redoc`
- [ ] All Pydantic schemas match OpenAPI component schemas
- [ ] All SQLAlchemy models align with OpenAPI schemas
- [ ] All API endpoints implemented per OpenAPI spec
- [ ] Response validation enabled (pytest with `pytest-openapi`)
- [ ] TypeScript types generated from OpenAPI for frontend
- [ ] Frontend API client uses generated types
- [ ] All required fields in OpenAPI are non-nullable in code
- [ ] All optional fields in OpenAPI are nullable in code
- [ ] Enums match exactly between OpenAPI and code
- [ ] Error responses match OpenAPI `Error` schema

---

## Notes

- **OpenAPI-First Development**: The OpenAPI spec (`openapi.yaml`) is the single source of truth for API contracts. All backend and frontend code should be generated from or validated against this spec.
- **Schema Validation**: Use tools like `openapi-spec-validator`, `pytest-openapi`, and `openapi-typescript` to ensure consistency.
- **Pydantic Schemas**: Create Pydantic models that exactly match OpenAPI component schemas. Consider using `pydantic-openapi` or similar tools for generation.
- **TypeScript Generation**: Use `openapi-typescript` or `openapi-generator` to auto-generate TypeScript types and API client for the frontend.
- **Testing**: Always test API responses against the OpenAPI spec to catch schema drift early.
- **Documentation**: The OpenAPI spec serves as both contract and documentation—keep it updated with every API change.
