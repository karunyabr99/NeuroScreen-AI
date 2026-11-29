from types import SimpleNamespace
from typing import Any, List, Optional
from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.core.security import decode_access_token
from app.models.user import User
from app.services.auth_service import AuthService
from app.core.config import settings

oauth2_scheme = OAuth2PasswordBearer(
    tokenUrl=f"{settings.API_V1_STR}/auth/token",
    auto_error=False
)

PUBLIC_SESSION_ROLE = "PublicParticipantSession"


def get_current_user(
    token: Optional[str] = Depends(oauth2_scheme),
    db: Session = Depends(get_db)
) -> Any:
    """
    Validates JWT Bearer token and returns the authenticated User or an isolated
    browser-scoped PublicParticipantSession principal.
    Raises HTTP 401 when missing/invalid/expired.
    """
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required. Please provide a valid Bearer token.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    payload = decode_access_token(token)
    if not payload or "sub" not in payload:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired authentication credentials.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if payload.get("role") == PUBLIC_SESSION_ROLE and payload.get("session_namespace"):
        ns = str(payload["session_namespace"])
        return SimpleNamespace(
            id=payload["sub"],
            email=payload["sub"],
            full_name="Screening Intake Session",
            role=PUBLIC_SESSION_ROLE,
            is_active=True,
            session_namespace=ns,
            clinic_id=f"SESSION:{ns}",
        )

    email = payload["sub"]
    user = AuthService.get_by_email(db, email)
    if not user or not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authenticated user account is inactive or not found.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return user


def get_current_user_optional(
    token: Optional[str] = Depends(oauth2_scheme),
    db: Session = Depends(get_db)
) -> Optional[Any]:
    """
    Returns authenticated principal if a valid token is provided, otherwise None.
    Does not raise 401 when unauthenticated.
    """
    if not token:
        return None
    try:
        return get_current_user(token=token, db=db)
    except HTTPException:
        return None
    except Exception:
        return None


def require_roles(allowed_roles: List[str]):
    """
    Role-Based Access Control (RBAC) dependency factory.
    Enforces minimum necessary access for Administrator, Researcher, Assessor,
    and explicitly allowed endpoints for PublicParticipantSession.
    """
    def role_checker(current_user: Any = Depends(get_current_user)) -> Any:
        if current_user.role not in allowed_roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Access forbidden: Insufficient privileges. Required role in {allowed_roles}."
            )
        return current_user

    return role_checker


def enforce_patient_access(current_user: Any, patient: Any) -> None:
    """
    Enforces strict participant ownership, session isolation, and clinic/site scoping:
    - Administrator: explicit full administrative access (all clinics).
    - PublicParticipantSession: ONLY participants created inside its own session_namespace.
    - Assessor / Researcher: ONLY participants belonging to the caller's clinic_id
      (never other clinics' participants or isolated public browser sessions).
    """
    role = getattr(current_user, "role", None)
    if role == "Administrator":
        return

    if role == PUBLIC_SESSION_ROLE:
        ns = getattr(current_user, "session_namespace", None)
        if not ns or getattr(patient, "assessor_id", None) != ns:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Access denied: Participant record belongs to a different private session.",
            )
        return

    if role in ("Assessor", "Researcher"):
        user_clinic = getattr(current_user, "clinic_id", None)
        patient_clinic = getattr(patient, "clinic_id", None)
        if not user_clinic or not patient_clinic or str(patient_clinic).startswith("SESSION:") or user_clinic != patient_clinic:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Access denied: Participant record belongs to a different clinic or private session.",
            )
        return

    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail="Access denied: Caller role is not authorized for participant access.",
    )


def enforce_patient_not_withdrawn(patient: Any) -> None:
    """
    Blocks access to protected participant media and metadata once consent is withdrawn.
    """
    if getattr(patient, "consent_status", None) == "withdrawn":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access blocked: Participant guardian consent has been withdrawn; protected media and metadata are quarantined.",
        )


def resolve_clinic_scope(current_user: Any, requested_clinic_id: Optional[str] = None) -> Optional[str]:
    """
    Returns effective clinic_id scope for list/dataset queries and rejects cross-clinic filter attempts.
    """
    role = getattr(current_user, "role", None)
    if role == "Administrator":
        return requested_clinic_id
    if role == PUBLIC_SESSION_ROLE:
        return f"SESSION:{getattr(current_user, 'session_namespace', '')}"
    user_clinic = getattr(current_user, "clinic_id", None)
    if requested_clinic_id and requested_clinic_id != user_clinic:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied: Cannot query participant records from another clinic.",
        )
    return user_clinic
