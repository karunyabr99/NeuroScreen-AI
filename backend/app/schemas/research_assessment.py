from pydantic import BaseModel, Field, ConfigDict
from typing import Optional, Dict, Any, List
from datetime import datetime

class ConsentUpdateRequest(BaseModel):
    consent_status: str = Field(..., description="'granted', 'withdrawn', 'pending', or 'declined'")
    assent_status: Optional[str] = Field(default="not_applicable", description="'granted', 'declined', or 'not_applicable'")
    guardian_relationship: Optional[str] = Field(default="Parent", description="Relationship of consenting guardian")
    ethics_approval_ref: Optional[str] = Field(default=None, description="Verified institutional ethics / IRB protocol reference (required for real participant consent)")
    protocol_version: Optional[str] = Field(default="NS-DATA-COLL-v1.0", description="Protocol version")
    consent_version: Optional[str] = Field(default="NS-ICF-v1.0", description="Approved informed consent form version")
    notes: Optional[str] = None

class ResearchAssessmentCreate(BaseModel):
    patient_id: str = Field(..., description="Target participant ID")
    form_type: str = Field(..., description="'caregiver', 'teacher', 'professional', or 'multimodal_comprehensive'")
    assessor_role: str = Field(..., description="Assessor category: Caregiver, Special Educator, or Qualified Professional")
    assessment_date: Optional[datetime] = Field(default_factory=datetime.utcnow)
    
    # Domains
    developmental_history: Optional[Dict[str, Any]] = Field(default_factory=dict)
    communication_milestones: Optional[Dict[str, Any]] = Field(default_factory=dict)
    social_interaction_observations: Optional[Dict[str, Any]] = Field(default_factory=dict)
    behavioral_characteristics: Optional[Dict[str, Any]] = Field(default_factory=dict)
    repetitive_behaviors: Optional[Dict[str, Any]] = Field(default_factory=dict)
    
    # Caregiver concerns - Strictly unconfirmed observations
    caregiver_concerns: Optional[Dict[str, Any]] = Field(default_factory=dict)
    
    # Medical & Family history (Authorized)
    medical_family_history: Optional[Dict[str, Any]] = Field(default_factory=dict)
    
    # Multimodal measurements
    multimodal_measurements: Optional[Dict[str, Any]] = Field(default_factory=dict)
    
    notes: Optional[str] = None


class ResearchAssessmentResponse(BaseModel):
    id: str
    patient_id: str
    form_type: str
    assessor_id: str
    assessor_role: str
    assessment_date: datetime
    protocol_version: str
    ethics_approval_ref: Optional[str] = None
    is_synthetic: bool
    data_quality_status: str
    quality_score: float
    
    developmental_history: Dict[str, Any]
    communication_milestones: Dict[str, Any]
    social_interaction_observations: Dict[str, Any]
    behavioral_characteristics: Dict[str, Any]
    repetitive_behaviors: Dict[str, Any]
    caregiver_concerns: Dict[str, Any]
    medical_family_history: Dict[str, Any]
    multimodal_measurements: Dict[str, Any]
    notes: Optional[str]
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)


class ClinicianReferenceOutcomeCreate(BaseModel):
    assessment_date: datetime = Field(..., description="Date of independent clinician diagnostic evaluation")
    clinician_reviewer_role: str = Field(
        ...,
        description="Qualified specialist role (e.g. 'Developmental Pediatrician', 'Child Psychiatrist', 'Clinical Psychologist', 'Multidisciplinary Diagnostic Team')",
    )
    reviewer_qualifications: Optional[str] = Field(
        None,
        description="Reviewer clinical qualifications, credentials, or institutional registration summary",
    )
    diagnostic_standard: str = Field(
        ...,
        description="Reference standard used (e.g. 'ADOS-2 + ADI-R + DSM-5', 'Community Clinical Diagnosis', 'DSM-5 Multidisciplinary Assessment')",
    )
    reference_outcome_category: str = Field(
        ...,
        description="'ASD_CONFIRMED', 'NON_ASD_TYPICAL', 'NON_ASD_OTHER_DELAY', or 'INCONCLUSIVE_FOLLOWUP_REQUIRED'",
    )
    binary_reference_label: Optional[int] = Field(
        None,
        ge=0,
        le=1,
        description="1 for ASD_CONFIRMED, 0 for NON_ASD_TYPICAL/NON_ASD_OTHER_DELAY, None when INCONCLUSIVE_FOLLOWUP_REQUIRED",
    )
    ethics_approval_ref: Optional[str] = Field(None, description="Verified institutional ethics / IRB protocol reference")
    notes: Optional[str] = None
