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

    # Paths
    BASE_DIR: Path = Path(__file__).resolve().parent.parent.parent
    ROOT_DIR: Path = BASE_DIR.parent
    ML_WEIGHTS_DIR: Path = ROOT_DIR / "ml_engine" / "weights"

    # Database
    DATABASE_URL: str = f"sqlite:///{Path(__file__).resolve().parent.parent.parent / 'neuroscreen.db'}"
    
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
    def _normalize_app_env(self) -> "Settings":
        allowed = {"development", "test", "staging", "production"}
        normalized = (self.APP_ENV or "").strip().lower()
        if normalized not in allowed:
            raise ValueError(f"Unsupported APP_ENV '{self.APP_ENV}'. Expected one of: {sorted(allowed)}.")
        self.APP_ENV = normalized
        return self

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

        if errors:
            raise RuntimeError("Production security validation failed: " + " | ".join(errors))

        return {"app_env": self.APP_ENV, "production_enforced": True, "status": "verified"}


settings = Settings()
