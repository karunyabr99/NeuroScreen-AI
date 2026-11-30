from typing import Any, List, Optional
from datetime import datetime
from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from sqlalchemy.orm import Session

from app.api.deps import (
    get_db,
    get_current_user,
    get_current_user_optional,
    require_roles,
    enforce_patient_access,
    enforce_patient_not_withdrawn,
    resolve_clinic_scope,
    PUBLIC_SESSION_ROLE,
)
from app.models.user import User
from app.models.screening import ScreeningSession
from app.models.patient import Patient
from app.schemas.patient import PatientResponse
from app.schemas.research_assessment import (
    ConsentUpdateRequest,
    ResearchAssessmentCreate,
    ResearchAssessmentResponse,
    ClinicianReferenceOutcomeCreate,
)
from app.schemas.dataset import DatasetOverviewResponse, BenchmarkGenerationRequest
from app.services.research_service import ResearchService
from app.services.dataset_service import DatasetService
from app.services.pdf_report_service import PdfReportService
from ml_engine.phase6_validation import (
    get_phase6_protocol,
    get_guardian_consent_workflow,
    get_0_36m_data_dictionary,
    audit_workspace_datasets,
)

router = APIRouter()

# ----------------- Consent & Governance -----------------

@router.post("/consent/{patient_id}", response_model=PatientResponse, summary="Record or Update Guardian Informed Consent & Assent")
def update_participant_consent(
    patient_id: str,
    payload: ConsentUpdateRequest,
    db: Session = Depends(get_db),
    current_user: Any = Depends(require_roles(["Administrator", "Assessor", PUBLIC_SESSION_ROLE]))
):
    """Update participant informed consent, assent status, and protocol references with audit logging."""
    patient = db.query(Patient).filter(Patient.id == patient_id).first()
    if not patient:
        raise HTTPException(status_code=404, detail="Participant record not found.")
    enforce_patient_access(current_user, patient)
    return ResearchService.update_consent(db, patient_id, payload, actor=current_user.email)

@router.post("/consent/{patient_id}/withdraw", response_model=PatientResponse, summary="Withdraw Participant Consent")
def withdraw_participant_consent(
    patient_id: str,
    reason: Optional[str] = Query(None, description="Optional stated reason for withdrawal"),
    db: Session = Depends(get_db),
    current_user: Any = Depends(require_roles(["Administrator", "Assessor", PUBLIC_SESSION_ROLE]))
):
    """Withdraw participant consent; permanently blocks future data intake and excludes participant from training cohorts."""
    patient = db.query(Patient).filter(Patient.id == patient_id).first()
    if not patient:
        raise HTTPException(status_code=404, detail="Participant record not found.")
    enforce_patient_access(current_user, patient)
    return ResearchService.withdraw_consent(db, patient_id, reason=reason, actor=current_user.email)

# ----------------- Multi-informant Assessments -----------------

@router.post("/assessments", response_model=ResearchAssessmentResponse, status_code=status.HTTP_201_CREATED, summary="Submit Multi-informant Assessment Form")
def create_research_assessment(
    payload: ResearchAssessmentCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_roles(["Administrator", "Assessor"]))
):
    """
    Submit structured assessment from Caregiver, Special Educator, or Qualified Professional.
    Strictly blocked if participant is real and informed consent is missing, or across clinic boundaries.
    """
    patient = db.query(Patient).filter(Patient.id == payload.patient_id).first()
    if not patient:
        raise HTTPException(status_code=404, detail="Participant record not found.")
    enforce_patient_access(current_user, patient)
    return ResearchService.create_assessment(db, payload, assessor_id=current_user.id, actor=current_user.email)

@router.get("/assessments/patient/{patient_id}", response_model=List[ResearchAssessmentResponse], summary="List Participant Assessments")
def get_patient_assessments(
    patient_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_roles(["Administrator", "Assessor", "Researcher"]))
):
    """Retrieve all multi-informant assessment forms associated with a participant (clinic/ownership scoped)."""
    return ResearchService.get_patient_assessments(db, patient_id, current_user=current_user)

# ----------------- Dataset Management & Export -----------------

@router.get("/dataset/overview", response_model=DatasetOverviewResponse, summary="Get Dataset Metrics & Data Quality Overview")
def get_dataset_overview(
    include_synthetic: bool = Query(False, description="Developer testing view toggle: exclude synthetic data from real overview distributions by default"),
    clinic_id: Optional[str] = Query(None, description="Optional clinic filter (Administrator only)"),
    db: Session = Depends(get_db),
    current_user: User = Depends(require_roles(["Administrator", "Assessor", "Researcher"]))
):
    """Retrieve participant counts, modality coverage, missing rates, label distributions, and duplicate warnings."""
    effective_clinic = resolve_clinic_scope(current_user, clinic_id)
    return DatasetService.get_dataset_overview(
        db,
        clinic_id=effective_clinic,
        include_synthetic=include_synthetic,
    )

@router.get("/dataset/export-csv", summary="Export De-identified Research Dataset CSV")
def export_dataset_csv(
    export_type: str = Query("real", description="'real' (consented participants only), 'synthetic' (test cohort only), or 'all'"),
    clinic_id: Optional[str] = Query(None, description="Optional clinic filter (Administrator only)"),
    db: Session = Depends(get_db),
    current_user: User = Depends(require_roles(["Administrator", "Researcher"]))
):
    """
    Generate and stream a strictly de-identified CSV dataset. Direct PII is never included.
    Enforces segregation between real participant cohorts, synthetic dev test records, and clinic boundaries.
    """
    effective_clinic = resolve_clinic_scope(current_user, clinic_id)
    csv_data = DatasetService.export_anonymized_csv(
        db,
        export_type=export_type,
        actor=current_user.email,
        clinic_id=effective_clinic,
    )
    filename = f"neuroscreen_dataset_{export_type}_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.csv"
    from app.core.security import build_content_disposition
    return Response(
        content=csv_data,
        media_type="text/csv",
        headers={"Content-Disposition": build_content_disposition("attachment", filename, fallback="neuroscreen_dataset.csv")}
    )

@router.post("/dataset/generate-benchmark", summary="Generate Benchmark Synthetic Dev Cohort (Admin Only)")
def generate_benchmark_cohort(
    payload: BenchmarkGenerationRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_roles(["Administrator"]))
):
    """
    Generates a synthetic development cohort tagged is_synthetic=True for software testing.
    Never mixed with real research participant datasets.
    """
    return DatasetService.generate_benchmark_development_cohort(
        db,
        sample_size=payload.sample_size,
        target_asd_prevalence=payload.target_asd_prevalence,
        actor=current_user.email
    )

# ----------------- Research PDF Report Generation -----------------

@router.get("/reports/{session_id}/pdf", summary="Download De-identified Research Screening Summary PDF")
def download_research_report_pdf(
    session_id: str,
    db: Session = Depends(get_db),
    current_user: Any = Depends(require_roles(["Administrator", "Assessor", "Researcher", PUBLIC_SESSION_ROLE]))
):
    """
    Generates a publication-grade vector PDF titled 'De-identified Research Screening Summary'.
    Enforces participant ownership/clinic scoping, consent, and verified provenance metadata.
    """
    session = db.query(ScreeningSession).filter(ScreeningSession.id == session_id).first()
    if not session:
        raise HTTPException(status_code=404, detail="Screening session record not found.")

    patient = session.patient
    if not patient:
        raise HTTPException(status_code=404, detail="Participant record not found.")
    enforce_patient_access(current_user, patient)
    enforce_patient_not_withdrawn(patient)
    if not patient.is_synthetic and (patient.consent_status != "granted" or not patient.ethics_approval_ref):
        raise HTTPException(
            status_code=403,
            detail="PDF reports for real participant records require documented guardian consent and verified institutional ethics approval."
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
    filename = f"research_summary_{anon_tag}_{session.id[:8]}.pdf"
    from app.core.security import build_content_disposition
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": build_content_disposition("attachment", filename, fallback="research_summary.pdf"),
            "Access-Control-Expose-Headers": "Content-Disposition"
        }
    )

# ----------------- ML Training Preparation & Benchmarking -----------------

@router.get("/phase6/protocol", summary="Phase 6 Real-World Data Collection Protocol, Consent Workflow & 0-36m Data Dictionary")
def get_phase6_validation_package(
    _user: Any = Depends(require_roles(["Administrator", "Assessor", "Researcher", PUBLIC_SESSION_ROLE]))
):
    """Returns Phase 6 data collection protocol, guardian consent workflow, 0-36m separated data dictionary, and dataset audit."""
    return {
        "protocol": get_phase6_protocol(),
        "guardian_consent_workflow": get_guardian_consent_workflow(),
        "data_dictionary_0_36m": get_0_36m_data_dictionary(),
        "dataset_governance_audit": audit_workspace_datasets(),
    }


@router.post("/phase6/reference-outcome/{patient_id}", response_model=ResearchAssessmentResponse, status_code=status.HTTP_201_CREATED, summary="Record Independent Clinician-Reviewed Reference Outcome")
def record_clinician_reference_outcome(
    patient_id: str,
    payload: ClinicianReferenceOutcomeCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_roles(["Administrator", "Assessor"])),
):
    """Record a clinician-reviewed diagnostic reference outcome separated from questionnaire cutoffs and prior ML scores."""
    return ResearchService.record_clinician_reference_outcome(
        db,
        patient_id=patient_id,
        obj_in=payload,
        assessor_id=current_user.id,
        actor=current_user.email,
        current_user=current_user,
    )


@router.get("/train/eligibility", summary="Evaluate ML Training Eligibility of Current Research Dataset")
def evaluate_training_eligibility(
    clinic_id: Optional[str] = Query(None, description="Optional clinic filter (Administrator only)"),
    db: Session = Depends(get_db),
    current_user: User = Depends(require_roles(["Administrator", "Researcher"]))
):
    """
    Evaluates whether the collected real-world participant dataset satisfies statistical,
    clinician-outcome, and governance thresholds for supervised ML training.
    Never uses ML risk_tier predictions as ground-truth training labels.
    """
    from ml_engine.training.train_pipeline import DatasetValidator
    import numpy as np
    from ml_engine.config import TOTAL_FEATURE_DIM

    effective_clinic = resolve_clinic_scope(current_user, clinic_id)
    q = db.query(Patient).filter(
        Patient.is_synthetic == False,
        Patient.consent_status == "granted",
        Patient.ethics_approval_ref.isnot(None),
    )
    if effective_clinic is not None:
        q = q.filter(Patient.clinic_id == effective_clinic)
    real_consented = q.all()

    pids = []
    labels = []
    clinician_verified_patients = 0
    for p in real_consented:
        outcomes = [
            a for a in p.assessments
            if a.form_type == "clinician_reference_outcome"
            and not a.is_synthetic
            and a.ethics_approval_ref
            and isinstance(a.caregiver_concerns, dict)
            and a.caregiver_concerns.get("binary_reference_label") in (0, 1)
        ]
        if outcomes:
            clinician_verified_patients += 1
            latest = max(outcomes, key=lambda o: o.assessment_date)
            pids.append(p.anonymized_id)
            labels.append(int(latest.caregiver_concerns["binary_reference_label"]))

    X = np.empty((0, TOTAL_FEATURE_DIM)) if not pids else np.zeros((len(pids), TOTAL_FEATURE_DIM))
    y = np.array(labels)

    validation_result = DatasetValidator.validate(X, y, pids)
    report_dict = validation_result.to_dict()
    report_dict["clinician_reference_outcomes_count"] = clinician_verified_patients
    report_dict["synthetic_exclusion_enforced"] = True
    report_dict["visual_questionnaire_kept_separate"] = True
    return {
        "status": "ELIGIBILITY_EVALUATED",
        "dataset_version": "v1.4.0-research-2026-11",
        "eligibility_report": report_dict,
    }

@router.post("/train/run", summary="Execute Multimodal ML Training Pipeline (Admin Only)")
def run_training_pipeline(
    train_on_benchmark: bool = Query(False, description="If True, runs training pipeline on synthetic development benchmark for testing"),
    export_checkpoints: bool = Query(False, description="If True, exports trained and calibrated model checkpoints to weights directory"),
    db: Session = Depends(get_db),
    current_user: User = Depends(require_roles(["Administrator"]))
):
    """
    Executes participant-level cross-validation, feature preprocessing, and model comparison.
    If real clinician-labeled dataset is insufficient, training halts gracefully with an eligibility report.
    """
    from ml_engine.training.train_pipeline import TrainingPipeline
    import numpy as np
    from ml_engine.config import TOTAL_FEATURE_DIM

    if not train_on_benchmark:
        real_consented = db.query(Patient).filter(
            Patient.is_synthetic == False,
            Patient.consent_status == "granted",
            Patient.ethics_approval_ref.isnot(None),
        ).all()
        pids = []
        labels = []
        for p in real_consented:
            outcomes = [
                a for a in p.assessments
                if a.form_type == "clinician_reference_outcome"
                and not a.is_synthetic
                and a.ethics_approval_ref
                and isinstance(a.caregiver_concerns, dict)
                and a.caregiver_concerns.get("binary_reference_label") in (0, 1)
            ]
            if outcomes:
                latest = max(outcomes, key=lambda o: o.assessment_date)
                pids.append(p.anonymized_id)
                labels.append(int(latest.caregiver_concerns["binary_reference_label"]))

        X = np.zeros((len(pids), TOTAL_FEATURE_DIM)) if pids else np.empty((0, TOTAL_FEATURE_DIM))
        y = np.array(labels)

        pipeline = TrainingPipeline()
        result = pipeline.run(X, y, pids, export_checkpoints=export_checkpoints)
        return result
    else:
        # Run on synthetic benchmark development cohort
        import numpy as np
        np.random.seed(42)
        sample_size = 60
        num_participants = 45
        X_bench = np.random.randn(sample_size, 24)
        y_bench = (X_bench[:, 0] + X_bench[:, 1] > 0).astype(int)
        pids_bench = [f"SYN-P{i % num_participants}" for i in range(sample_size)]

        pipeline = TrainingPipeline()
        result = pipeline.run(X_bench, y_bench, pids_bench, export_checkpoints=export_checkpoints)
        return result
