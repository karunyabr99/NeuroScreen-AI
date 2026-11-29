from pydantic import BaseModel, Field, ConfigDict
from typing import Optional
from datetime import datetime

class PatientBase(BaseModel):
    age_months: int = Field(..., ge=0, le=360, description="Patient age in completed months (0-11m observation mode, 12-36m toddler screening)")
    biological_sex: str = Field(..., description="'male', 'female', 'other', or 'unspecified'")
    referral_source: str = Field(default="Clinic", description="Originating referral clinic, school or specialist")
    clinical_notes: Optional[str] = Field(default=None, description="Optional clinician context")
    
    # Phase 4 Research Governance
    is_synthetic: bool = Field(default=False, description="Explicit tag segregating synthetic dev records from real cohorts")
    consent_status: str = Field(default="pending", description="'granted', 'pending', 'withdrawn', or 'declined'")
    assent_status: str = Field(default="not_applicable", description="'granted', 'declined', or 'not_applicable'")
    guardian_relationship: Optional[str] = Field(default="Parent", description="Relationship of consenting guardian")
    ethics_approval_ref: Optional[str] = Field(default=None, description="Verified institutional ethics protocol reference, if applicable")
    protocol_version: str = Field(default="NS-DATA-COLL-v1.0", description="Data collection research protocol version")

class PatientCreate(BaseModel):
    age_months: int = Field(..., ge=0, le=360)
    biological_sex: str
    referral_source: str = "Clinic"
    clinical_notes: Optional[str] = None
    anonymized_id: Optional[str] = None
    assessor_id: Optional[str] = None
    clinic_id: Optional[str] = None
    is_synthetic: bool = Field(default=False, description="Explicitly identifies synthetic demonstration or test records")


class PatientUpdate(BaseModel):
    age_months: Optional[int] = None
    biological_sex: Optional[str] = None
    referral_source: Optional[str] = None
    clinical_notes: Optional[str] = None
    model_config = ConfigDict(extra="forbid")


class PatientResponse(PatientBase):
    id: str
    anonymized_id: str
    consent_date: Optional[datetime] = None
    consent_granted_by: Optional[str] = None
    consent_version: Optional[str] = None
    consent_withdrawn_at: Optional[datetime] = None
    assessor_id: Optional[str] = None
    clinic_id: Optional[str] = None
    legal_hold: bool = False
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)
