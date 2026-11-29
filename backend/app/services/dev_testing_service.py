import uuid
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import HTTPException, status
from sqlalchemy.orm import Session

from app.api.deps import PUBLIC_SESSION_ROLE
from app.models.audit import AuditLog
from app.models.patient import Patient
from ml_engine.vision.sample_test_media import ensure_sample_test_media, get_sample_media_catalog


class DevTestingService:
    """
    Safe DEVELOPMENT-ONLY synthetic testing helper.
    Every participant created here is permanently marked is_synthetic=True, prefixed SYN-TEST-,
    and strictly segregated from real research datasets and clinical validation metrics.
    """

    @staticmethod
    def get_assets_and_cases() -> Dict[str, Any]:
        return get_sample_media_catalog()

    @staticmethod
    def resolve_sample_media(asset_key: str) -> Dict[str, Any]:
        paths = ensure_sample_test_media()
        if asset_key not in paths:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Unknown sample dev asset '{asset_key}'. Choose from: {', '.join(paths.keys())}.",
            )
        p: Path = paths[asset_key]
        mime = "video/mp4" if p.suffix.lower() == ".mp4" else "image/png"
        return {"path": p, "filename": p.name, "mime_type": mime}

    @staticmethod
    def create_synthetic_test_participant(
        db: Session,
        current_user: Any,
        age_months: int = 24,
        biological_sex: str = "male",
        label: Optional[str] = None,
    ) -> Patient:
        if age_months < 0 or age_months > 120:
            raise HTTPException(status_code=400, detail="age_months must be between 0 and 120.")

        is_session_user = getattr(current_user, "role", None) == PUBLIC_SESSION_ROLE
        owner_id = (
            getattr(current_user, "session_namespace", None)
            if is_session_user
            else str(getattr(current_user, "id", "dev-tester"))
        )
        actor_label = (
            f"session:{owner_id[:8]}"
            if is_session_user
            else f"{getattr(current_user, 'email', 'dev')} ({getattr(current_user, 'role', 'Assessor')})"
        )

        anon_id = f"SYN-TEST-{uuid.uuid4().hex[:6].upper()}"
        note_tag = label or "Synthetic developer test profile (NOT a real clinical participant)"

        patient = Patient(
            anonymized_id=anon_id,
            age_months=int(age_months),
            biological_sex=biological_sex,
            referral_source="Developer Synthetic Testing Mode (Non-Clinical)",
            clinical_notes=f"SYNTHETIC TEST DATA — {note_tag}. Strictly isolated from real research cohorts.",
            is_synthetic=True,
            consent_status="granted",
            assent_status="not_applicable",
            guardian_relationship="Developer Self-Test / Synthetic Profile",
            ethics_approval_ref="DEV-SYNTHETIC-TEST-MODE",
            protocol_version="NS-DEV-SYNTH-TEST-v1.0",
            assessor_id=owner_id,
        )
        db.add(patient)
        db.flush()

        db.add(
            AuditLog(
                action="SYNTHETIC_DEV_PARTICIPANT_CREATED",
                actor=actor_label,
                details={
                    "patient_id": patient.id,
                    "anonymized_id": anon_id,
                    "age_months": age_months,
                    "is_synthetic": True,
                },
            )
        )
        db.commit()
        db.refresh(patient)
        return patient
