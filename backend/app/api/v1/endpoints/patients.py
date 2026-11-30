from typing import Any, List, Optional
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.api.deps import (
    get_db,
    require_roles,
    enforce_patient_access,
    enforce_patient_not_withdrawn,
    resolve_clinic_scope,
    PUBLIC_SESSION_ROLE,
)
from app.models.patient import Patient
from app.schemas.patient import PatientCreate, PatientUpdate, PatientResponse
from app.services.patient_service import PatientService
from app.models.user import User

router = APIRouter()

@router.post(
    "/",
    response_model=PatientResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Register New Patient Intake (Authorized Staff or Private Browser Session)"
)
@router.post(
    "",
    response_model=PatientResponse,
    status_code=status.HTTP_201_CREATED,
    include_in_schema=False
)
def create_patient(
    payload: PatientCreate,
    db: Session = Depends(get_db),
    current_user: Any = Depends(require_roles(["Administrator", "Assessor", PUBLIC_SESSION_ROLE]))
):
    role = getattr(current_user, "role", None)
    if role == PUBLIC_SESSION_ROLE:
        payload.assessor_id = current_user.session_namespace
        payload.clinic_id = f"SESSION:{current_user.session_namespace}"
    elif role == "Assessor":
        # Assessors are strictly bound to their assigned clinic/site and own user ID
        payload.clinic_id = getattr(current_user, "clinic_id", "CLINIC-DEFAULT")
        payload.assessor_id = str(getattr(current_user, "id", "assessor"))
    else:
        payload.clinic_id = payload.clinic_id or getattr(current_user, "clinic_id", "CLINIC-DEFAULT")
        payload.assessor_id = payload.assessor_id or str(getattr(current_user, "id", "administrator"))

    actor = f"{getattr(current_user, 'email', 'user')} ({role})"
    return PatientService.create_patient(db, payload, actor=actor, current_user=current_user)

@router.get(
    "/",
    response_model=List[PatientResponse],
    summary="List Registered Patients (Scoped by Role / Clinic / Private Session)"
)
@router.get(
    "",
    response_model=List[PatientResponse],
    include_in_schema=False
)
def list_patients(
    skip: int = 0,
    limit: int = 100,
    clinic_id: Optional[str] = Query(default=None, description="Optional clinic filter (Administrator only)"),
    include_withdrawn: bool = Query(default=False, description="Administrator-only filter to include withdrawn records"),
    db: Session = Depends(get_db),
    current_user: Any = Depends(require_roles(["Administrator", "Assessor", "Researcher", PUBLIC_SESSION_ROLE]))
):
    role = getattr(current_user, "role", None)
    if role == PUBLIC_SESSION_ROLE:
        return (
            db.query(Patient)
            .filter(
                Patient.assessor_id == current_user.session_namespace,
                Patient.consent_status != "withdrawn",
            )
            .order_by(Patient.created_at.desc())
            .offset(skip)
            .limit(limit)
            .all()
        )
    effective_clinic = resolve_clinic_scope(current_user, clinic_id)
    effective_withdrawn = bool(include_withdrawn and role == "Administrator")
    return PatientService.list_patients(
        db,
        skip=skip,
        limit=limit,
        clinic_id=effective_clinic,
        include_withdrawn=effective_withdrawn,
    )

@router.get(
    "/{patient_id}",
    response_model=PatientResponse,
    summary="Get Patient Intake Details (Authorized Staff or Session Owner)"
)
def get_patient(
    patient_id: str,
    db: Session = Depends(get_db),
    current_user: Any = Depends(require_roles(["Administrator", "Assessor", "Researcher", PUBLIC_SESSION_ROLE]))
):
    patient = PatientService.get_patient(db, patient_id)
    if not patient:
        raise HTTPException(status_code=404, detail="Patient record not found.")
    enforce_patient_access(current_user, patient)
    enforce_patient_not_withdrawn(patient)
    return patient

@router.put(
    "/{patient_id}",
    response_model=PatientResponse,
    summary="Update Patient Demographics (Authorized Staff or Session Owner)"
)
def update_patient(
    patient_id: str,
    payload: PatientUpdate,
    db: Session = Depends(get_db),
    current_user: Any = Depends(require_roles(["Administrator", "Assessor", PUBLIC_SESSION_ROLE]))
):
    existing = PatientService.get_patient(db, patient_id)
    if not existing:
        raise HTTPException(status_code=404, detail="Patient record not found.")
    enforce_patient_access(current_user, existing)
    enforce_patient_not_withdrawn(existing)
    patient = PatientService.update_patient(db, patient_id, payload)
    return patient

@router.delete(
    "/{patient_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Archive/Delete Patient Record (Administrator Only)"
)
def delete_patient(
    patient_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_roles(["Administrator"]))
):
    actor = f"{current_user.email} ({current_user.role})"
    success = PatientService.delete_patient(db, patient_id, actor=actor)
    if not success:
        raise HTTPException(status_code=404, detail="Patient record not found.")
    return None
