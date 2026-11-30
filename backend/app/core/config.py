import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional
from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def _default_app_env() -> str:
    """
    Fail-closed environment default:
    - Never silently defaults to 'development' in production.
    - Uses 'test' only when pytest is actively executing; otherwise defaults to 'production'.
    """
    if "pytest" in sys.modules or os.environ.get("PYTEST_CURRENT_TEST"):
        return "test"
    return "production"


class Settings(BaseSettings):
    PROJECT_NAME: str = "NeuroScreen AI"
    VERSION: str = "1.0.0"
    APP_ENV: str = _default_app_env()
    API_V1_STR: str = "/api/v1"
    
    # CORS Origins - Explicit frontend origins; wildcard origins are strictly prohibited with credentials
    BACKEND_CORS_ORIGINS: List[str] = [
        "http://" + "localhost:5173",
        "http://" + "127.0.0.1:5173",
        "http://" + "localhost:5174",
        "http://" + "127.0.0.1:5174",
        "http://" + "localhost:3000",
        "http://" + "127.0.0.1:3000",
        "https://" + "neuro-screen-ai-chi.vercel.app"
    ]
    
    # Security & JWT Configuration
    JWT_SECRET_KEY: str
    JWT_ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 1440 # 24 hours
    ENABLE_API_DOCS: Optional[bool] = None
    ALLOW_INSECURE_HTTP_CORS_IN_PRODUCTION: bool = False
    PRODUCTION_ENCRYPTED_STORAGE_VERIFIED: bool = False
    DEFAULT_PROTOCOL_VERSION: str = "NS-DATA-COLL-v1.0"
    DEFAULT_CONSENT_VERSION: str = "NS-ICF-v1.0"

    # Paths & Persistent Disk / Private Artifact Storage
    BASE_DIR: Path = Path(__file__).resolve().parent.parent.parent
    ROOT_DIR: Path = BASE_DIR.parent
    NEUROSCREEN_ARTIFACTS_DIR: Optional[Path] = None
    ML_WEIGHTS_DIR: Optional[Path] = None
    VISION_MODELS_DIR: Optional[Path] = None
    ML_DATASETS_DIR: Optional[Path] = None
    REQUIRE_MODEL_ARTIFACTS: bool = False
    PERSISTENT_DISK_DIR: Optional[Path] = None
    SQLITE_DB_PATH: Optional[Path] = None
    MEDIA_STORAGE_DIR: Optional[Path] = None
    SAMPLE_MEDIA_DIR: Optional[Path] = None
    MPLCONFIGDIR: str = "/tmp/matplotlib"
    YOLO_CONFIG_DIR: str = "/tmp/ultralytics"

    # Database (uses explicit DATABASE_URL when provided; otherwise SQLITE_DB_PATH or PERSISTENT_DISK_DIR/neuroscreen.db or BASE_DIR/neuroscreen.db)
    DATABASE_URL: Optional[str] = None
    
    # Clinical Governance & Privacy
    ALLOW_UNCALIBRATED_FALLBACK: bool = True
    PRIVACY_FRAMEWORK_NAME: str = "De-identified Research Identifier Scheme"
    CLINICAL_DISCLAIMER: str = (
        "NeuroScreen AI is an experimental decision-support research aid. "
        "It is NOT an authorized diagnostic instrument. Clinical evaluations "
        "must be conducted by licensed psychologists or medical specialists. "
        "Institutional review board (IRB/Ethics Committee) approval, participant informed consent, "
        "and applicable privacy impact assessments are mandatory prior to clinical participant data collection."
    )

    model_config = SettingsConfigDict(case_sensitive=True, env_file=Path(__file__).resolve().parents[2] / ".env")

    @model_validator(mode="after")
    def _normalize_app_env_and_paths(self) -> "Settings":
        allowed = {"development", "test", "staging", "production"}
        normalized = (self.APP_ENV or "").strip().lower()
        if normalized not in allowed:
            raise ValueError(f"Unsupported APP_ENV '{self.APP_ENV}'. Expected one of: {sorted(allowed)}.")
        self.APP_ENV = normalized
        if not (self.DATABASE_URL or "").strip():
            self.DATABASE_URL = f"sqlite:///{self.resolved_db_path}"
        return self

    @property
    def resolved_db_path(self) -> Path:
        if self.SQLITE_DB_PATH is not None:
            return Path(self.SQLITE_DB_PATH).expanduser().resolve()
        if self.PERSISTENT_DISK_DIR is not None:
            return (Path(self.PERSISTENT_DISK_DIR).expanduser() / "neuroscreen.db").resolve()
        return (self.BASE_DIR / "neuroscreen.db").resolve()

    @property
    def resolved_media_storage_dir(self) -> Path:
        if self.MEDIA_STORAGE_DIR is not None:
            return Path(self.MEDIA_STORAGE_DIR).expanduser().resolve()
        if self.PERSISTENT_DISK_DIR is not None:
            return (Path(self.PERSISTENT_DISK_DIR).expanduser() / "media").resolve()
        return (self.BASE_DIR / "storage" / "media").resolve()

    @property
    def resolved_artifacts_dir(self) -> Path:
        if self.NEUROSCREEN_ARTIFACTS_DIR is not None:
            return Path(self.NEUROSCREEN_ARTIFACTS_DIR).expanduser().resolve()
        return (self.ROOT_DIR / "ml_engine").resolve()

    @property
    def resolved_ml_weights_dir(self) -> Path:
        if self.ML_WEIGHTS_DIR is not None:
            return Path(self.ML_WEIGHTS_DIR).expanduser().resolve()
        if self.NEUROSCREEN_ARTIFACTS_DIR is not None:
            return (Path(self.NEUROSCREEN_ARTIFACTS_DIR).expanduser() / "weights").resolve()
        return (self.ROOT_DIR / "ml_engine" / "weights").resolve()

    @property
    def resolved_vision_models_dir(self) -> Path:
        if self.VISION_MODELS_DIR is not None:
            return Path(self.VISION_MODELS_DIR).expanduser().resolve()
        if self.NEUROSCREEN_ARTIFACTS_DIR is not None:
            root = Path(self.NEUROSCREEN_ARTIFACTS_DIR).expanduser()
            nested = (root / "vision" / "models").resolve()
            flat = (root / "vision_models").resolve()
            if flat.exists() and not nested.exists():
                return flat
            return nested
        return (self.ROOT_DIR / "ml_engine" / "vision" / "models").resolve()

    @property
    def resolved_ml_datasets_dir(self) -> Path:
        if self.ML_DATASETS_DIR is not None:
            return Path(self.ML_DATASETS_DIR).expanduser().resolve()
        if self.NEUROSCREEN_ARTIFACTS_DIR is not None:
            return (Path(self.NEUROSCREEN_ARTIFACTS_DIR).expanduser() / "datasets").resolve()
        return (self.ROOT_DIR / "ml_engine" / "datasets").resolve()

    @property
    def resolved_sample_media_dir(self) -> Path:
        if self.SAMPLE_MEDIA_DIR is not None:
            return Path(self.SAMPLE_MEDIA_DIR).expanduser().resolve()
        if self.PERSISTENT_DISK_DIR is not None:
            return (Path(self.PERSISTENT_DISK_DIR).expanduser() / "sample_test_media").resolve()
        return (self.ROOT_DIR / "storage" / "sample_test_media").resolve()

    @property
    def is_production(self) -> bool:
        return self.APP_ENV == "production"

    @property
    def docs_enabled(self) -> bool:
        if self.ENABLE_API_DOCS is not None:
            return bool(self.ENABLE_API_DOCS)
        return not self.is_production

    def validate_production_security(self, db: Optional[Any] = None) -> Dict[str, Any]:
        """
        Validates explicit security prerequisites when APP_ENV == 'production'.
        Fails closed cleanly so production deployments cannot start with weak secrets,
        default seeded passwords, unattested storage encryption, or wildcard/insecure CORS.
        """
        if not self.is_production:
            return {"app_env": self.APP_ENV, "production_enforced": False, "status": "non_production"}

        errors: List[str] = []
        secret = (self.JWT_SECRET_KEY or "").strip()
        weak_markers = ("changeme", "secret", "default", "example", "test-jwt", "dev-secret", "password")
        if len(secret) < 32 or any(marker in secret.lower() for marker in weak_markers):
            errors.append("JWT_SECRET_KEY must be a high-entropy secret (>= 32 chars) without placeholder values in production.")

        if any(origin.strip() == "*" for origin in self.BACKEND_CORS_ORIGINS):
            errors.append("Wildcard '*' in BACKEND_CORS_ORIGINS is forbidden in production.")

        if not self.ALLOW_INSECURE_HTTP_CORS_IN_PRODUCTION:
            insecure_origins = [o for o in self.BACKEND_CORS_ORIGINS if o.strip().lower().startswith("http://")]
            if insecure_origins:
                errors.append(
                    f"HTTP origins {insecure_origins} require TLS/HTTPS in production (set HTTPS BACKEND_CORS_ORIGINS or explicit override)."
                )

        if not self.PRODUCTION_ENCRYPTED_STORAGE_VERIFIED:
            errors.append(
                "PRODUCTION_ENCRYPTED_STORAGE_VERIFIED=true is required in production because SQLite/local media storage "
                "rely on infrastructure-level full-disk/volume encryption and encrypted backups (no app-level SQLCipher/Fernet installed)."
            )

        if db is not None:
            from app.models.user import User
            from app.core.security import verify_password
            seeded_checks = [
                ("admin@neuroscreen.ai", "Admin@12345"),
                ("assessor@neuroscreen.ai", "Assessor@12345"),
                ("researcher@neuroscreen.ai", "Researcher@12345"),
            ]
            for email, default_pwd in seeded_checks:
                user = db.query(User).filter(User.email == email).first()
                if user and user.is_active and verify_password(default_pwd, user.hashed_password):
                    errors.append(
                        f"Default development credential for '{email}' is still active in production; rotate or deactivate before startup."
                    )

        if self.REQUIRE_MODEL_ARTIFACTS:
            from ml_engine.config import validate_required_artifacts

            artifact_report = validate_required_artifacts(
                weights_dir=self.resolved_ml_weights_dir,
                vision_models_dir=self.resolved_vision_models_dir,
            )
            if not artifact_report["valid"]:
                problems = artifact_report["missing"] + artifact_report["invalid"]
                errors.append(
                    "REQUIRE_MODEL_ARTIFACTS=true failed: missing or invalid required artifacts: "
                    + "; ".join(problems)
                )

        if errors:
            raise RuntimeError("Production security validation failed: " + " | ".join(errors))

        return {"app_env": self.APP_ENV, "production_enforced": True, "status": "verified"}


settings = Settings()
