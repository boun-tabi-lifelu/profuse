# ProFuSE Web Server - Installation & Verification Checklist

## Prerequisites Verification

### 1. System Requirements
- [ ] Python 3.10 or higher installed
  ```bash
  python --version  # Should show 3.10+
  ```
- [ ] Docker and Docker Compose installed
  ```bash
  docker --version
  docker-compose --version
  ```
- [ ] Git repository cloned
  ```bash
  cd /path/to/profuse
  git branch  # Should show 'web-server' branch
  ```

## Installation Steps

### 2. Install Python Dependencies
```bash
# From repository root
pip install -e ".[web]"
```

**Verify:**
- [ ] FastAPI installed: `python -c "import fastapi; print(fastapi.__version__)"`
- [ ] SQLAlchemy installed: `python -c "import sqlalchemy; print(sqlalchemy.__version__)"`
- [ ] Redis installed: `python -c "import redis; print(redis.__version__)"`

### 3. Configure Environment
```bash
cd profuse/web
cp .env.example .env
# Edit .env if needed (defaults should work for local dev)
```

**Verify:**
- [ ] `.env` file exists
- [ ] Database URL configured
- [ ] Redis URL configured

### 4. Start Docker Services
```bash
cd profuse/web
docker-compose up -d postgres redis
```

**Verify:**
- [ ] PostgreSQL container running: `docker-compose ps postgres`
- [ ] Redis container running: `docker-compose ps redis`
- [ ] PostgreSQL accessible: `docker-compose exec postgres psql -U profuse -c "SELECT 1"`
- [ ] Redis accessible: `docker-compose exec redis redis-cli ping`

### 5. Initialize Database
```bash
cd profuse/web
alembic upgrade head
```

**Verify:**
- [ ] No errors during migration
- [ ] Database tables created (if any models exist)

### 6. Start API Server
```bash
cd profuse/web
uvicorn api.main:app --reload
```

**Or use the quick start script:**
```bash
cd profuse/web
./start.sh
```

**Verify:**
- [ ] Server starts without errors
- [ ] Logs show "🚀 ProFuSE Web Server starting..."
- [ ] Server running on http://localhost:8000

## API Verification

### 7. Test Root Endpoint
```bash
curl http://localhost:8000/
```

**Expected Response:**
```json
{
  "message": "ProFuSE Web Server API",
  "version": "0.1.0",
  "docs": "/docs",
  "health": "/api/healthz"
}
```

- [ ] Response received
- [ ] Status code 200
- [ ] Version is "0.1.0"

### 8. Test Health Check
```bash
curl http://localhost:8000/api/healthz
```

**Expected Response:**
```json
{
  "status": "ok",
  "database": "connected",
  "redis": "connected"
}
```

- [ ] Response received
- [ ] Status code 200
- [ ] Database connected
- [ ] Redis connected

### 9. Test Meta Endpoints

**Ontologies:**
```bash
curl http://localhost:8000/api/meta/ontologies
```
- [ ] Returns `["MF", "BP", "CC"]`

**Top-N Options:**
```bash
curl http://localhost:8000/api/meta/top-n-options
```
- [ ] Returns `[10, 20, 50, 100, 200]`

**Version:**
```bash
curl http://localhost:8000/api/meta/version
```
- [ ] Returns version information
- [ ] Contains `api_version`, `backend_version`, `profuse_version`, `build_date`

### 10. Test Documentation
Open in browser:
- [ ] Swagger UI: http://localhost:8000/docs
- [ ] ReDoc: http://localhost:8000/redoc
- [ ] OpenAPI JSON: http://localhost:8000/openapi.json

**Verify:**
- [ ] All pages load successfully
- [ ] Swagger UI shows all endpoints
- [ ] Interactive "Try it out" works
- [ ] OpenAPI spec is valid JSON

## Test Suite Verification

### 11. Run Unit Tests
```bash
cd profuse/web
pytest tests/ -v
```

**Expected:**
- [ ] All tests pass
- [ ] No failures or errors
- [ ] Test coverage report generated

**Run specific test suites:**
```bash
# Meta endpoint tests
pytest tests/test_meta.py -v

# Validator tests
pytest tests/test_validators.py -v
```

### 12. Run Tests with Coverage
```bash
cd profuse/web
pytest tests/ -v --cov=api --cov-report=html
```

**Verify:**
- [ ] Coverage report generated in `htmlcov/`
- [ ] Coverage > 80% for implemented modules
- [ ] Open `htmlcov/index.html` to view detailed report

## Docker Compose Verification

### 13. Full Stack with Docker
```bash
cd profuse/web
docker-compose up --build
```

**Verify:**
- [ ] All services start (postgres, redis, api)
- [ ] No error messages in logs
- [ ] API accessible at http://localhost:8000
- [ ] Health check passes

### 14. Container Health
```bash
docker-compose ps
```

**Expected output shows:**
- [ ] `profuse-postgres` - Up (healthy)
- [ ] `profuse-redis` - Up (healthy)
- [ ] `profuse-api` - Up

## Troubleshooting

### Common Issues

**Issue: Port 8000 already in use**
```bash
# Find and kill the process
lsof -ti:8000 | xargs kill -9
```

**Issue: Port 5432 already in use**
```bash
# Stop local PostgreSQL or change port in docker-compose.yml
docker-compose down
# Edit docker-compose.yml to use different port
```

**Issue: Database connection error**
```bash
# Check PostgreSQL is running
docker-compose ps postgres

# Check logs
docker-compose logs postgres

# Restart PostgreSQL
docker-compose restart postgres
```

**Issue: Redis connection error**
```bash
# Check Redis is running
docker-compose ps redis

# Check logs
docker-compose logs redis

# Restart Redis
docker-compose restart redis
```

**Issue: Import errors**
```bash
# Reinstall dependencies
pip install -e ".[web]" --force-reinstall
```

**Issue: Alembic migration errors**
```bash
# Reset migrations (development only!)
docker-compose down -v  # This deletes all data!
docker-compose up -d postgres
alembic upgrade head
```

## Validation Checklist Summary

### ✅ Installation Complete When:
- [x] All dependencies installed
- [x] Docker services running
- [x] Database accessible
- [x] Redis accessible
- [x] API server starts without errors
- [x] Health check returns "ok"
- [x] All meta endpoints work
- [x] Swagger UI accessible
- [x] All tests pass

### 📊 Expected Metrics
- **Python Files:** 19
- **Lines of Code:** ~750
- **Test Files:** 3
- **Test Cases:** 15+
- **API Endpoints:** 7 working
- **Docker Services:** 3 (postgres, redis, api)

## Next Steps After Verification

Once all checks pass, you're ready to:

1. **Start Phase 1 Development:**
   - Create Model SQLAlchemy table
   - Implement model registry service
   - Add /api/models endpoints

2. **Explore the API:**
   - Use Swagger UI to test endpoints
   - Review OpenAPI specification
   - Read implementation plan

3. **Customize Configuration:**
   - Edit `.env` for your environment
   - Adjust rate limits
   - Configure CORS origins

## Support

If you encounter issues:
1. Check logs: `docker-compose logs -f`
2. Review STATUS.md for implementation details
3. Consult README.md for usage instructions
4. Check PHASE0_SUMMARY.md for architecture overview

---

**Installation Date:** ___________  
**Verified By:** ___________  
**Status:** ⬜ Not Started | ⬜ In Progress | ⬜ Complete ✅
