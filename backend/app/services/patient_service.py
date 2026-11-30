from pathlib import Path
from typing import List, Optional
from fastapi import HTTPException, status
from sqlalchemy.orm import Session
from app.models.patient import Patient
from app.models.media import MediaUpload
from app.models.audit import AuditLog
from app.schemas.patient import PatientCreate, PatientUpdate
from app.core.config import settings
from app.core.security import generate_anonymized_id, validate_no_crlf
from app.api.deps import PUBLIC_SESSION_ROLE

MEDIA_STORAGE_DIR = settings.resolved_media_storage_dir

class PatientService:
    @staticmethod
    def _allocate_unique_anonymized_id(db: Session, prefix: str = "NS") -> str:
        for _ in range(16):
            candidate = generate_anonymized_id(prefix=prefix)
            if not db.query(Patient).filter(Patient.anonymized_id == candidate).first():
                return candidate
        import uuid as _uuid
        return f"{prefix}-{_uuid.uuid4().hex[:8].upper()}"

    @staticmethod
    def create_patient(
        db: Session,
        obj_in: PatientCreate,
        actor: str = "clinician",
        current_user: Optional[object] = None,
    ) -> Patient:
        role = getattr(current_user, "role", None) if current_user is not None else None
        caller_clinic = getattr(current_user, "clinic_id", None) if current_user is not None else None

        requested_anon_id = None
        if obj_in.anonymized_id:
            requested_anon_id = validate_no_crlf(obj_in.anonymized_id.strip(), field_name="anonymized_id") or None

        if role == PUBLIC_SESSION_ROLE:
            # Never allow public sessions to probe or collide with IDs from clinics or other sessions.
            anon_id = PatientService._allocate_unique_anonymized_id(
                db,
                prefix="SYN" if obj_in.is_synthetic else "NS",
            )
        elif role == "Assessor" and requested_anon_id:
            # Scope Assessor custom IDs deterministically to their clinic so cross-clinic ID existence cannot be probed.
            clinic_tag = "".join(
                ch if (ch.isalnum() or ch in "-_") else "-"
                for ch in (caller_clinic or obj_in.clinic_id or "CLINIC-DEFAULT").strip().upper()
            ).strip("-")[:20] or "CLINIC"
            scoped_id = (
                requested_anon_id
                if requested_anon_id.upper().startswith(f"{clinic_tag}-")
                else f"{clinic_tag}-{requested_anon_id}"[:64]
            )
            existing_same_clinic = db.query(Patient).filter(
                Patient.anonymized_id == scoped_id,
                Patient.clinic_id == (caller_clinic or obj_in.clinic_id or "CLINIC-DEFAULT").strip(),
            ).first()
            if existing_same_clinic:
                raise HTTPException(
                    status_code=409,
                    detail="This participant ID already exists in your clinic. Use the existing record workflow.",
                )
            existing_any = db.query(Patient).filter(Patient.anonymized_id == scoped_id).first()
            anon_id = (
                scoped_id
                if not existing_any
                else PatientService._allocate_unique_anonymized_id(db, prefix=clinic_tag[:12])
            )
        elif requested_anon_id:
            existing = db.query(Patient).filter(
                Patient.anonymized_id == requested_anon_id
            ).first()
            if existing:
                raise HTTPException(
                    status_code=409,
                    detail="This participant ID already exists. Use the existing record workflow."
                )
            anon_id = requested_anon_id
        else:
            anon_id = PatientService._allocate_unique_anonymized_id(
                db,
                prefix="SYN" if obj_in.is_synthetic else "NS",
            )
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

            storage_root = settings.resolved_media_storage_dir
            for p in media_paths:
                try:
                    resolved = p.resolve()
                    # Prevent path traversal outside private media storage directory
                    if resolved == storage_root or storage_root not in resolved.parents:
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

