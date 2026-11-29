from pathlib import Path
from typing import List, Optional
from fastapi import HTTPException, status
from sqlalchemy.orm import Session
from app.models.patient import Patient
from app.models.media import MediaUpload
from app.models.audit import AuditLog
from app.schemas.patient import PatientCreate, PatientUpdate
from app.core.security import generate_anonymized_id

MEDIA_STORAGE_DIR = (Path(__file__).resolve().parent.parent.parent / "storage" / "media").resolve()

class PatientService:
    @staticmethod
    def create_patient(db: Session, obj_in: PatientCreate, actor: str = "clinician") -> Patient:
        if obj_in.anonymized_id:
            existing = db.query(Patient).filter(
                Patient.anonymized_id == obj_in.anonymized_id
            ).first()
            if existing:
                raise HTTPException(
                    status_code=409,
                    detail="This participant ID already exists. Use the existing record workflow."
                )

        anon_id = obj_in.anonymized_id or generate_anonymized_id()
        db_obj = Patient(
            anonymized_id=anon_id,
            age_months=obj_in.age_months,
            biological_sex=obj_in.biological_sex,
            referral_source=obj_in.referral_source,
            clinical_notes=obj_in.clinical_notes,
            is_synthetic=obj_in.is_synthetic,
            consent_status="pending",
            assent_status="not_applicable",
            guardian_relationship=None,
            ethics_approval_ref=None,
            protocol_version="NS-PROTOTYPE-v1.0",
            consent_date=None,
            consent_granted_by=None,
            consent_version=None,
            assessor_id=obj_in.assessor_id,
            clinic_id=(obj_in.clinic_id or "CLINIC-DEFAULT").strip(),
            legal_hold=False,
        )
        db.add(db_obj)

        audit = AuditLog(
            action="PATIENT_REGISTERED",
            actor=actor,
            details={
                "patient_anon_id": anon_id,
                "age_months": obj_in.age_months,
                "clinic_id": db_obj.clinic_id,
                "is_synthetic": obj_in.is_synthetic,
            }
        )
        db.add(audit)
        db.commit()
        db.refresh(db_obj)
        return db_obj

    @staticmethod
    def get_patient(db: Session, patient_id: str) -> Optional[Patient]:
        return db.query(Patient).filter(Patient.id == patient_id).first()

    @staticmethod
    def get_patient_by_anon_id(db: Session, anon_id: str) -> Optional[Patient]:
        return db.query(Patient).filter(Patient.anonymized_id == anon_id).first()

    @staticmethod
    def list_patients(
        db: Session,
        skip: int = 0,
        limit: int = 100,
        clinic_id: Optional[str] = None,
        include_withdrawn: bool = False,
    ) -> List[Patient]:
        q = db.query(Patient)
        if clinic_id is not None:
            q = q.filter(Patient.clinic_id == clinic_id)
        if not include_withdrawn:
            q = q.filter(Patient.consent_status != "withdrawn")
        return q.order_by(Patient.created_at.desc()).offset(skip).limit(limit).all()

    @staticmethod
    def update_patient(db: Session, patient_id: str, obj_in: PatientUpdate) -> Optional[Patient]:
        patient = db.query(Patient).filter(Patient.id == patient_id).first()
        if not patient:
            return None
        
        update_data = obj_in.model_dump(exclude_unset=True)
        for key, value in update_data.items():
            setattr(patient, key, value)
            
        db.commit()
        db.refresh(patient)
        return patient

    @staticmethod
    def delete_patient(db: Session, patient_id: str, actor: str = "administrator") -> bool:
        patient = db.query(Patient).filter(Patient.id == patient_id).first()
        if not patient:
            return False

        if getattr(patient, "legal_hold", False):
            db.add(
                AuditLog(
                    action="PATIENT_DELETION_BLOCKED_LEGAL_HOLD",
                    actor=actor,
                    details={
                        "patient_anon_id": patient.anonymized_id,
                        "reason": "Institutional legal or audit hold active.",
                    },
                )
            )
            db.commit()
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Deletion blocked: participant record is under an institutional legal or audit hold.",
            )

        media_paths = [
            Path(m.file_path)
            for m in db.query(MediaUpload).filter(MediaUpload.patient_id == patient.id).all()
            if m.file_path
        ]
        consent_at_delete = patient.consent_status
        was_synthetic = bool(patient.is_synthetic)
        anon_id = patient.anonymized_id

        removed_files = 0
        unlink_errors = 0
        try:
            db.delete(patient)
            db.flush()

            for p in media_paths:
                try:
                    resolved = p.resolve()
                    # Prevent path traversal outside private media storage directory
                    if resolved == MEDIA_STORAGE_DIR or MEDIA_STORAGE_DIR not in resolved.parents:
                        unlink_errors += 1
                        continue
                    if resolved.exists():
                        resolved.unlink()
                        removed_files += 1
                except OSError:
                    unlink_errors += 1

            # Record deletion outcome without retaining clinical notes, filenames, or personal data
            db.add(
                AuditLog(
                    action="PATIENT_DELETED",
                    actor=actor,
                    details={
                        "participant_anon_id": anon_id,
                        "consent_status_at_deletion": consent_at_delete,
                        "is_synthetic": was_synthetic,
                        "media_files_removed": removed_files,
                        "media_unlink_failures": unlink_errors,
                    },
                )
            )
            db.commit()
        except HTTPException:
            db.rollback()
            raise
        except Exception:
            db.rollback()
            raise
        return True

