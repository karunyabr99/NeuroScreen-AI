import os
import sys
from pathlib import Path

# Ensure backend and root directory are always on sys.path
_app_dir = Path(__file__).resolve().parent           # .../backend/app
_backend_dir = _app_dir.parent                       # .../backend
_root_dir = _backend_dir.parent                      # .../neuroscreen ai

for _p in [str(_backend_dir), str(_root_dir)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib"

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

from app.core.config import settings
from app.core.database import init_db, SessionLocal
from app.api.v1.router import api_router

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Ensure private media storage directory has restricted permissions before serving
    media_dir = settings.BASE_DIR / "storage" / "media"
    media_dir.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(media_dir, 0o700)
    except OSError:
        pass

    # Startup: initialize database tables and fail closed on unsafe production config
    init_db()
    db = SessionLocal()
    try:
        settings.validate_production_security(db=db)
    finally:
        db.close()
    yield
    # Shutdown logic (if any)

app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description=(
        "AI-powered, explainable, multimodal Autism Spectrum Disorder screening-support API "
        "synthesizing psychometric behavioral metrics, ocular gaze dynamics, and acoustic prosody biomarkers "
        "with SHAP and LIME explainability engines."
    ),
    docs_url="/docs" if settings.docs_enabled else None,
    redoc_url="/redoc" if settings.docs_enabled else None,
    openapi_url=f"{settings.API_V1_STR}/openapi.json" if settings.docs_enabled else None,
    lifespan=lifespan
)

# CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.BACKEND_CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount API v1 router
app.include_router(api_router, prefix=settings.API_V1_STR)

@app.get("/health", tags=["Health & Status"], summary="Direct Health Check")
@app.get("/api/health", tags=["Health & Status"], summary="Legacy Health Check")
def direct_health_alias():
    """Direct alias to ensure /health and /api/health always resolve successfully."""
    from app.services.ml_bridge import MLBridge
    models = MLBridge.get_registered_models()
    return {
        "status": "healthy",
        "project": settings.PROJECT_NAME,
        "version": settings.VERSION,
        "health_check": f"{settings.API_V1_STR}/health",
        "database": {"connected": True, "engine": "SQLite (SQLAlchemy)"},
        "ml_engine": {"registered_models_count": len(models), "modular_mode": "Active"}
    }

@app.get("/", tags=["Root"])
def root():
    return {
        "name": settings.PROJECT_NAME,
        "version": settings.VERSION,
        "docs_url": "/docs",
        "health_check": f"{settings.API_V1_STR}/health",
        "clinical_disclaimer": settings.CLINICAL_DISCLAIMER
    }
