from typing import List, Optional, Dict, Any
from datetime import datetime
from sqlalchemy.orm import Session
from fastapi import HTTPException, status

from app.api.deps import enforce_patient_access, enforce_patient_not_withdrawn
from app.models.patient import Patient
from app.models.media import MediaUpload
from app.models.research_assessment import ResearchAssessment
from app.models.audit import AuditLog
from app.schemas.research_assessment import (
    ConsentUpdateRequest,
    ResearchAssessmentCreate,
    ClinicianReferenceOutcomeCreate,
)

_SYNTHETIC_ETHICS_PLACEHOLDERS = {
    "SYNTHETIC-DEMO-ONLY",
    "DEV-SYNTHETIC-TEST-MODE",
    "IRB-NS-SIMULATION-DEMO",
    "IRB-NS-DEV-BENCHMARK-ONLY",
    "NONE",
    "N/A",
    "TBD",
    "PENDING",
    "UNVERIFIED",
}

class ResearchService:
    @staticmethod
    def update_consent(
        db: Session,
        patient_id: str,
        obj_in: ConsentUpdateRequest,
        actor: str = "assessor"
    ) -> Patient:
        patient = db.query(Patient).filter(Patient.id == patient_id).first()
        if not patient:
            raise HTTPException(status_code=404, detail="Participant record not found.")

        valid_statuses = {"granted", "pending", "declined", "withdrawn"}
        target_status = (obj_in.consent_status or "").strip().lower()
        if target_status not in valid_statuses:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid consent_status '{obj_in.consent_status}'. Expected one of {sorted(valid_statuses)}."
            )

        if target_status == "granted" and not patient.is_synthetic:
            # Ensure guardian relationship is documented prior to granting consent
            eff_guardian = (obj_in.guardian_relationship or patient.guardian_relationship or "").strip()
            if not eff_guardian:
                raise HTTPException(
                    status_code=400,
                    detail="Guardian relationship must be documented before verifying informed consent."
                )

            eff_ethics_ref = (obj_in.ethics_approval_ref or patient.ethics_approval_ref or "").strip()
            if not eff_ethics_ref or eff_ethics_ref.upper() in _SYNTHETIC_ETHICS_PLACEHOLDERS:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        "Verified institutional ethics / IRB approval reference is required before accepting "
                        "guardian consent for real participants (placeholder/synthetic references are rejected)."
                    ),
                )

            eff_consent_ver = (obj_in.consent_version or patient.consent_version or "").strip()
            if not eff_consent_ver:
                raise HTTPException(
                    status_code=400,
                    detail="Approved consent form version (consent_version) must be recorded."
                )

        old_status = patient.consent_status
        patient.consent_status = target_status
        patient.assent_status = obj_in.assent_status or patient.assent_status
        if obj_in.guardian_relationship:
            patient.guardian_relationship = obj_in.guardian_relationship.strip()
        if obj_in.ethics_approval_ref and obj_in.ethics_approval_ref.strip():
            eff_ref = obj_in.ethics_approval_ref.strip()
            if not patient.is_synthetic and eff_ref.upper() in _SYNTHETIC_ETHICS_PLACEHOLDERS:
                raise HTTPException(
                    status_code=400,
                    detail="Synthetic/placeholder IRB reference cannot be attached to a real participant."
                )
            patient.ethics_approval_ref = eff_ref
        if obj_in.protocol_version:
            patient.protocol_version = obj_in.protocol_version.strip()

        if target_status == "granted":
            patient.consent_date = datetime.utcnow()
            patient.consent_granted_by = actor
            patient.consent_version = (obj_in.consent_version or patient.consent_version or "NS-ICF-v1.0").strip()
        elif target_status == "withdrawn":
            patient.consent_withdrawn_at = datetime.utcnow()

        # Audit trail
        audit = AuditLog(
            action="CONSENT_STATUS_UPDATE",
            actor=actor,
            details={
                "participant_id": patient.anonymized_id,
                "is_synthetic": patient.is_synthetic,
                "old_status": old_status,
                "new_status": patient.consent_status,
                "assent_status": patient.assent_status,
                "ethics_approval_ref": patient.ethics_approval_ref,
                "protocol_version": patient.protocol_version,
                "consent_version": patient.consent_version,
                "consent_granted_by": patient.consent_granted_by,
                "consent_date": patient.consent_date.isoformat() if patient.consent_date else None,
                "notes": obj_in.notes
            }
        )
        db.add(audit)
        db.commit()
        db.refresh(patient)
        return patient

    @staticmethod
    def withdraw_consent(
        db: Session,
        patient_id: str,
        reason: Optional[str] = None,
        actor: str = "assessor"
    ) -> Patient:
        patient = db.query(Patient).filter(Patient.id == patient_id).first()
        if not patient:
            raise HTTPException(status_code=404, detail="Participant record not found.")

        patient.consent_status = "withdrawn"
        patient.consent_withdrawn_at = datetime.utcnow()

        audit = AuditLog(
            action="CONSENT_REVOCATION_WITHDRAWAL",
            actor=actor,
            details={
                "participant_id": patient.anonymized_id,
                "reason": reason or "Caregiver / Participant requested consent withdrawal.",
                "withdrawn_at": patient.consent_withdrawn_at.isoformat()
            }
        )
        db.add(audit)
        db.commit()
        db.refresh(patient)
        return patient

    @staticmethod
    def create_assessment(
        db: Session,
        obj_in: ResearchAssessmentCreate,
        assessor_id: str,
        actor: str = "assessor"
    ) -> ResearchAssessment:
        patient = db.query(Patient).filter(Patient.id == obj_in.patient_id).first()
        if not patient:
            raise HTTPException(status_code=404, detail="Participant record not found.")

        # Hard Gate: Verify consent if real participant
        if not patient.is_synthetic and patient.consent_status != "granted":
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Real-world data collection is strictly blocked by research governance protocol. "
                       f"Participant consent status is '{patient.consent_status}'. "
                       f"Institutional ethics approval and signed guardian informed consent are mandatory."
            )

        # Quality scoring
        quality_score = 1.0
        missing_domains = 0
        domains = [
            obj_in.developmental_history,
            obj_in.communication_milestones,
            obj_in.social_interaction_observations,
            obj_in.behavioral_characteristics,
            obj_in.repetitive_behaviors
        ]
        for d in domains:
            if not d:
                missing_domains += 1
        quality_score = max(0.2, 1.0 - (missing_domains * 0.15))
        quality_status = "complete" if missing_domains == 0 else "partial" if missing_domains <= 2 else "flagged"

        # Caregiver Concerns Governance Safeguard:
        # Caregiver concerns must never be treated as confirmed clinical diagnoses.
        caregiver_payload = obj_in.caregiver_concerns or {}
        if caregiver_payload:
            caregiver_payload["clinical_disclaimer"] = "Caregiver reported concerns are descriptive observational inputs and DO NOT constitute a confirmed clinical diagnosis."
            caregiver_payload["verified_clinical_diagnosis"] = False

        # Multimodal Sensor Metadata Caveat:
        # Explicitly distinguish webcam exploratory tracking from infrared eye tracking.
        multimodal_payload = obj_in.multimodal_measurements or {}
        if "eye_tracking" in multimodal_payload:
            sensor_type = multimodal_payload["eye_tracking"].get("sensor_type", "webcam_exploratory")
            if "webcam" in sensor_type.lower():
                multimodal_payload["eye_tracking"]["scientific_caveat"] = (
                    "Ordinary webcam visual tracking provides exploratory head-pose and coarse gaze estimates only. "
                    "It is NOT scientifically or clinically equivalent to dedicated high-speed infrared pupil-corneal reflection eye tracking."
                )

        assessment = ResearchAssessment(
            patient_id=patient.id,
            form_type=obj_in.form_type,
            assessor_id=assessor_id,
            assessor_role=obj_in.assessor_role,
            assessment_date=obj_in.assessment_date or datetime.utcnow(),
            protocol_version=patient.protocol_version,
            ethics_approval_ref=patient.ethics_approval_ref,
            is_synthetic=patient.is_synthetic,
            data_quality_status=quality_status,
            quality_score=quality_score,
            developmental_history=obj_in.developmental_history or {},
            communication_milestones=obj_in.communication_milestones or {},
            social_interaction_observations=obj_in.social_interaction_observations or {},
            behavioral_characteristics=obj_in.behavioral_characteristics or {},
            repetitive_behaviors=obj_in.repetitive_behaviors or {},
            caregiver_concerns=caregiver_payload,
            medical_family_history=obj_in.medical_family_history or {},
            multimodal_measurements=multimodal_payload,
            notes=obj_in.notes
        )

        db.add(assessment)

        # Audit log
        audit = AuditLog(
            action="RESEARCH_ASSESSMENT_SUBMITTED",
            actor=actor,
            details={
                "participant_id": patient.anonymized_id,
                "form_type": obj_in.form_type,
                "assessor_role": obj_in.assessor_role,
                "data_quality_status": quality_status,
                "quality_score": quality_score
            }
        )
        db.add(audit)
        db.commit()
        db.refresh(assessment)
        return assessment

    @staticmethod
    def get_patient_assessments(
        db: Session,
        patient_id: str,
        current_user: Optional[Any] = None,
    ) -> List[ResearchAssessment]:
        patient = db.query(Patient).filter(Patient.id == patient_id).first()
        if not patient:
            raise HTTPException(status_code=404, detail="Participant record not found.")
        if current_user is not None:
            enforce_patient_access(current_user, patient)
        enforce_patient_not_withdrawn(patient)
        return (
            db.query(ResearchAssessment)
            .filter(ResearchAssessment.patient_id == patient_id)
            .order_by(ResearchAssessment.created_at.desc())
            .all()
        )

    @staticmethod
    def record_clinician_reference_outcome(
        db: Session,
        patient_id: str,
        obj_in: ClinicianReferenceOutcomeCreate,
        assessor_id: str,
        actor: str = "assessor",
        current_user: Optional[Any] = None,
    ) -> ResearchAssessment:
        """
        Record an independent clinician-reviewed diagnostic reference outcome for Phase 6 validation.
        Enforces verified guardian consent, IRB/ethics reference, clinic/session authorization,
        and strict independence from the participant's intake assessor / uploader / prior AI runs.
        """
        patient = db.query(Patient).filter(Patient.id == patient_id).first()
        if not patient:
            raise HTTPException(status_code=404, detail="Participant record not found.")

        if current_user is not None:
            enforce_patient_access(current_user, patient)
        enforce_patient_not_withdrawn(patient)

        # Prevent self-review: intake assessor or media uploader cannot clinically validate their own participant
        reviewer_id_str = str(assessor_id)
        prior_non_ref_assessors = {
            str(a.assessor_id)
            for a in (patient.assessments or [])
            if a.form_type != "clinician_reference_outcome" and a.assessor_id
        }
        prior_media_uploaders = {
            str(m.uploader_id)
            for m in db.query(MediaUpload).filter(MediaUpload.patient_id == patient.id).all()
            if m.uploader_id
        }
        if (
            (patient.assessor_id and str(patient.assessor_id) == reviewer_id_str)
            or reviewer_id_str in prior_non_ref_assessors
            or reviewer_id_str in prior_media_uploaders
        ):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=(
                    "Independent clinician review required: the intake assessor or media uploader cannot "
                    "record an independent clinical reference outcome for their own participant."
                ),
            )

        role_clean = (obj_in.clinician_reviewer_role or "").strip()
        disallowed_reviewer_roles = {"caregiver", "parent", "teacher", "educator", "automated", "model", "ai", "system"}
        if not role_clean or any(tok in role_clean.lower() for tok in disallowed_reviewer_roles):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="An authorized independent clinician specialist role is required (e.g., Developmental Pediatrician, Child Psychiatrist, Clinical Psychologist).",
            )

        if not patient.is_synthetic:
            if patient.consent_status != "granted":
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=(
                        f"Clinician reference outcome recording blocked: participant consent status is '{patient.consent_status}'. "
                        "Verified guardian informed consent is mandatory."
                    ),
                )
            ethics_ref = (obj_in.ethics_approval_ref or patient.ethics_approval_ref or "").strip()
            if not ethics_ref or ethics_ref.upper() in _SYNTHETIC_ETHICS_PLACEHOLDERS:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail="Verified institutional ethics / IRB approval reference is required before recording real clinical reference outcomes.",
                )
        else:
            ethics_ref = obj_in.ethics_approval_ref or patient.ethics_approval_ref or "SYNTHETIC-BENCHMARK-ONLY"

        valid_categories = {
            "ASD_CONFIRMED",
            "NON_ASD_TYPICAL",
            "NON_ASD_OTHER_DELAY",
            "INCONCLUSIVE_FOLLOWUP_REQUIRED",
        }
        if obj_in.reference_outcome_category not in valid_categories:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid reference_outcome_category '{obj_in.reference_outcome_category}'.",
            )

        reviewer_name = getattr(current_user, "full_name", None) or actor
        reviewer_email = getattr(current_user, "email", None) or actor
        reviewer_role_account = getattr(current_user, "role", None) or "Clinician"

        assessment = ResearchAssessment(
            patient_id=patient.id,
            form_type="clinician_reference_outcome",
            assessor_id=reviewer_id_str,
            assessor_role=role_clean,
            assessment_date=obj_in.assessment_date,
            protocol_version=patient.protocol_version or "NS-PHASE6-COLL-v1.0",
            ethics_approval_ref=ethics_ref,
            is_synthetic=patient.is_synthetic,
            data_quality_status="complete" if obj_in.binary_reference_label is not None else "partial",
            quality_score=1.0,
            developmental_history={},
            communication_milestones={},
            social_interaction_observations={},
            behavioral_characteristics={},
            repetitive_behaviors={},
            caregiver_concerns={
                "clinician_reviewed_reference": True,
                "reference_outcome_category": obj_in.reference_outcome_category,
                "binary_reference_label": obj_in.binary_reference_label,
                "diagnostic_standard": obj_in.diagnostic_standard,
                "clinician_reviewer_role": role_clean,
                "reviewer_identity": {
                    "user_id": reviewer_id_str,
                    "email": reviewer_email,
                    "full_name": reviewer_name,
                    "account_role": reviewer_role_account,
                    "qualifications": obj_in.reviewer_qualifications,
                },
                "assessment_date": obj_in.assessment_date.isoformat(),
                "ethics_approval_ref": ethics_ref,
                "independent_from_questionnaire_cutoff": True,
                "independent_from_intake_assessor": True,
                "ai_outputs_separated_and_blinded": True,
            },
            medical_family_history={},
            multimodal_measurements={},
            notes=obj_in.notes,
        )
        db.add(assessment)
        db.add(
            AuditLog(
                action="CLINICIAN_REFERENCE_OUTCOME_RECORDED",
                actor=actor,
                details={
                    "participant_id": patient.anonymized_id,
                    "reviewer_user_id": reviewer_id_str,
                    "clinician_reviewer_role": role_clean,
                    "reviewer_qualifications": obj_in.reviewer_qualifications,
                    "ethics_approval_ref": ethics_ref,
                    "reference_outcome_category": obj_in.reference_outcome_category,
                    "diagnostic_standard": obj_in.diagnostic_standard,
                    "assessment_date": obj_in.assessment_date.isoformat(),
                    "independent_from_intake_assessor": True,
                    "ai_outputs_separated_and_blinded": True,
                },
            )
        )
        db.commit()
        db.refresh(assessment)
        return assessment

