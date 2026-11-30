from typing import List, Optional
from fastapi import APIRouter, Depends, Query
from fastapi.responses import Response
from sqlalchemy.orm import Session

from app.api.deps import get_db, require_roles, PUBLIC_SESSION_ROLE
from app.models.user import User
from app.schemas.combined_screening import (
    CombinedQuestionnaireResponse,
    CombinedQuestionnaireSubmission,
    CombinedScreeningReportResponse,
    ModelAuditItem,
)
from app.services.combined_screening_service import CombinedScreeningService

router = APIRouter()


@router.get(
    "/model-audit",
    response_model=List[ModelAuditItem],
    summary="Audit Existing ML Models & Screening Eligibility",
)
def get_ml_model_audit(
    current_user: User = Depends(require_roles(["Administrator", "Assessor", "Researcher", PUBLIC_SESSION_ROLE])),
):
    """
    Inspects all existing ML checkpoints and reports genuine training status, dataset provenance,
    and Phase 5 eligibility without fabricating accuracy or combining visual and questionnaire inputs.
    """
    return CombinedScreeningService.get_ml_model_audit()


@router.post(
    "/questionnaire",
    response_model=CombinedQuestionnaireResponse,
    summary="Submit Validated Developmental Questionnaire (Q-CHAT-10)",
)
def submit_combined_questionnaire(
    payload: CombinedQuestionnaireSubmission,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_roles(["Administrator", "Assessor", "Researcher", PUBLIC_SESSION_ROLE])),
):
    """
    Validates Q-CHAT-10 answers, enforces age eligibility (<12m observation-only, 12-36m eligible,
    >36m outside toddler model window), runs only audited eligible questionnaire ML models,
    and persists the non-diagnostic screening record.
    """
    return CombinedScreeningService.submit_questionnaire(
        db=db,
        payload=payload,
        current_user=current_user,
    )


@router.get(
    "/patient/{patient_id}",
    response_model=CombinedScreeningReportResponse,
    summary="Generate 11-Section Combined Screening-Support Report",
)
def get_combined_screening_report(
    patient_id: str,
    session_id: Optional[str] = Query(default=None, description="Optional questionnaire session ID"),
    db: Session = Depends(get_db),
    current_user: User = Depends(require_roles(["Administrator", "Assessor", "Researcher", PUBLIC_SESSION_ROLE])),
):
    """
    Assembles separate sections for photo, video, live-camera, pose/hand, eye-gaze/head-motion,
    temporal features, Q-CHAT-10 questionnaire, eligible ML output, missing data, and follow-up.
    Never merges CV observations and questionnaire scores into an autism probability.
    """
    return CombinedScreeningService.build_combined_report(
        db=db,
        patient_id=patient_id,
        current_user=current_user,
        session_id=session_id,
    )


@router.get(
    "/patient/{patient_id}/pdf",
    summary="Download 11-Section Combined Screening-Support PDF",
)
def download_combined_screening_pdf(
    patient_id: str,
    session_id: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
    current_user: User = Depends(require_roles(["Administrator", "Assessor", "Researcher", PUBLIC_SESSION_ROLE])),
):
    """
    Streams the de-identified 11-section Combined Screening-Support Report PDF compiled from
    real stored OpenCV observations, Q-CHAT-10 results, eligible ML explanation, and disclaimers.
    """
    pdf_bytes, filename = CombinedScreeningService.export_combined_pdf(
        db=db,
        patient_id=patient_id,
        current_user=current_user,
        session_id=session_id,
    )
    from app.core.security import build_content_disposition
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": build_content_disposition("attachment", filename, fallback="combined_screening.pdf"),
            "X-Content-Type-Options": "nosniff",
        },
    )
