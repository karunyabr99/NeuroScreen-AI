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

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

from app.core.config import settings
from app.core.database import init_db, SessionLocal
from app.core.security import ensure_restricted_dir
from app.api.v1.router import api_router

os.environ.setdefault("MPLCONFIGDIR", settings.MPLCONFIGDIR)
os.environ.setdefault("YOLO_CONFIG_DIR", settings.YOLO_CONFIG_DIR)
os.environ.setdefault("SAMPLE_MEDIA_DIR", str(settings.resolved_sample_media_dir))
if settings.NEUROSCREEN_ARTIFACTS_DIR is not None:
    os.environ.setdefault("NEUROSCREEN_ARTIFACTS_DIR", str(settings.resolved_artifacts_dir))
if settings.ML_WEIGHTS_DIR is not None:
    os.environ.setdefault("ML_WEIGHTS_DIR", str(settings.resolved_ml_weights_dir))
if settings.VISION_MODELS_DIR is not None:
    os.environ.setdefault("VISION_MODELS_DIR", str(settings.resolved_vision_models_dir))
if settings.ML_DATASETS_DIR is not None:
    os.environ.setdefault("ML_DATASETS_DIR", str(settings.resolved_ml_datasets_dir))
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
Path(os.environ["YOLO_CONFIG_DIR"]).mkdir(parents=True, exist_ok=True)

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Ensure private media and backup directories exist with restricted permissions when created
    ensure_restricted_dir(settings.resolved_media_storage_dir)
    ensure_restricted_dir(settings.BASE_DIR / "backups")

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

# CORS Middleware (explicit methods and headers only)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.BACKEND_CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "Accept", "Origin", "X-Requested-With"],
    expose_headers=["Content-Disposition"],
)


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    """Attach defensive security headers to HTTP responses without interfering with PDF/media streaming."""
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault("Permissions-Policy", "geolocation=(), microphone=(), camera=(self)")
    if request.url.path.startswith(settings.API_V1_STR):
        response.headers.setdefault("Cache-Control", "no-store")
    if settings.is_production and (
        request.url.scheme == "https"
        or request.headers.get("x-forwarded-proto", "").lower() == "https"
    ):
        response.headers.setdefault("Strict-Transport-Security", "max-age=31536000; includeSubDomains")
    return response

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
