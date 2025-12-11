"""SQLAlchemy database models."""

from sqlalchemy.orm import declarative_base

Base = declarative_base()

# Import all models here for Alembic to detect them
# from .model import Model
# from .benchmark import Benchmark
# from .prediction import PredictionRun
# from .metrics import BenchmarkMetrics
# from .go_term import GoTerm, GoTermBenchmarkStats, GoTermModelMetrics
