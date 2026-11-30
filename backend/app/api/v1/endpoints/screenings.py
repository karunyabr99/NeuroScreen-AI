from typing import List, Dict, Any, Optional
from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy.orm import Session

from app.api.deps import (
    get_db,
    require_roles,
    get_current_user_optional,
    enforce_patient_access,
    enforce_patient_not_withdrawn,
    resolve_clinic_scope,
    PUBLIC_SESSION_ROLE,
)
from app.schemas.screening import ScreeningCreate, ScreeningResponse
from app.services.screening_service import ScreeningService
from app.services.pdf_report_service import PdfReportService
from app.models.patient import Patient
from app.models.screening import ScreeningSession
from app.models.user import User

router = APIRouter()

@router.post(
    "/",
    status_code=status.HTTP_201_CREATED,
    summary="Execute Multimodal Screening & Explainability Assessment (Staff or Session Owner)"
)
@router.post(
    "",
    status_code=status.HTTP_201_CREATED,
    include_in_schema=False
)
def create_screening(
    payload: ScreeningCreate,
    db: Session = Depends(get_db),
    current_user: Any = Depends(require_roles(["Administrator", "Assessor", PUBLIC_SESSION_ROLE]))
):
    """
    Submits multimodal behavioral, visual ocular, and acoustic prosody data.
    Runs feature extraction, model inference (via chosen architecture),
    and SHAP / LIME explainability analysis.
    """
    pat = db.query(Patient).filter(Patient.id == payload.patient_id).first()
    if not pat:
        raise HTTPException(status_code=404, detail="Patient reference not found.")
    enforce_patient_access(current_user, pat)
    return ScreeningService.create_screening_session(db, payload)

@router.get(
    "/",
    response_model=List[ScreeningResponse],
    summary="List Screening Sessions (Scoped by Role / Clinic / Private Session)"
)
@router.get(
    "",
    response_model=List[ScreeningResponse],
    include_in_schema=False
)
def list_screenings(
    skip: int = 0,
    limit: int = 100,
    db: Session = Depends(get_db),
    current_user: Any = Depends(require_roles(["Administrator", "Assessor", "Researcher", PUBLIC_SESSION_ROLE]))
):
    role = getattr(current_user, "role", None)
    if role == PUBLIC_SESSION_ROLE:
        return (
            db.query(ScreeningSession)
            .join(Patient, ScreeningSession.patient_id == Patient.id)
            .filter(
                Patient.assessor_id == current_user.session_namespace,
                Patient.consent_status != "withdrawn",
            )
            .order_by(ScreeningSession.created_at.desc())
            .offset(skip)
            .limit(limit)
            .all()
        )
    effective_clinic = resolve_clinic_scope(current_user)
    q = (
        db.query(ScreeningSession)
        .join(Patient, ScreeningSession.patient_id == Patient.id)
        .filter(Patient.consent_status != "withdrawn")
    )
    if effective_clinic is not None:
        q = q.filter(Patient.clinic_id == effective_clinic)
    return q.order_by(ScreeningSession.created_at.desc()).offset(skip).limit(limit).all()

@router.get(
    "/{session_id}",
    summary="Get Full Screening Session with SHAP & LIME Visualizations"
)
def get_screening_detail(
    session_id: str,
    db: Session = Depends(get_db),
    current_user: Any = Depends(require_roles(["Administrator", "Assessor", "Researcher", PUBLIC_SESSION_ROLE]))
):
    result = ScreeningService.get_screening_detail(db, session_id)
    if not result:
        raise HTTPException(status_code=404, detail="Screening session record not found.")
    enforce_patient_access(current_user, result["session"].patient)
    enforce_patient_not_withdrawn(result["session"].patient)
    return result


@router.get(
    "/{session_id}/pdf",
    summary="Download De-identified Screening Summary Report PDF"
)
def download_screening_pdf(
    session_id: str,
    db: Session = Depends(get_db),
    current_user: Any = Depends(require_roles(["Administrator", "Assessor", "Researcher", PUBLIC_SESSION_ROLE]))
):
    """
    Direct endpoint for downloading publication-grade screening summary report PDF.
    """
    session = db.query(ScreeningSession).filter(ScreeningSession.id == session_id).first()
    if not session:
        raise HTTPException(status_code=404, detail="Screening session record not found.")

    patient = session.patient
    if not patient:
        raise HTTPException(status_code=404, detail="Participant record not found.")
    enforce_patient_access(current_user, patient)
    enforce_patient_not_withdrawn(patient)
    if not patient.is_synthetic and patient.consent_status != "granted":
        raise HTTPException(
            status_code=403,
            detail="PDF reports for real participant records require documented guardian consent."
        )
    session_dict = {
        "id": session.id,
        "created_at": session.created_at,
        "protocol_version": session.protocol_version,
        "composite_risk_score": session.composite_risk_score,
        "risk_tier": session.risk_tier,
        "is_calibrated": session.is_calibrated,
        "model_version": session.model_version,
        "modalities_included": session.modalities_included
    }
    patient_dict = {
        "anonymized_id": patient.anonymized_id,
        "age_months": patient.age_months,
        "biological_sex": patient.biological_sex,
        "referral_source": patient.referral_source,
        "consent_status": patient.consent_status,
        "consent_date": patient.consent_date.isoformat() if patient.consent_date else None,
        "consent_version": patient.consent_version,
        "consent_granted_by": patient.consent_granted_by,
        "ethics_approval_ref": patient.ethics_approval_ref,
        "protocol_version": patient.protocol_version,
        "data_collection_site": patient.clinic_id,
        "is_synthetic": patient.is_synthetic
    }

    pdf_bytes = PdfReportService.generate_research_summary_pdf(session_dict, patient_dict)
    anon_tag = patient.anonymized_id
    filename = f"screening_summary_{anon_tag}_{session.id[:8]}.pdf"
    from app.core.security import build_content_disposition
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": build_content_disposition("attachment", filename, fallback="screening_summary.pdf"),
            "Access-Control-Expose-Headers": "Content-Disposition"
        }
    )
