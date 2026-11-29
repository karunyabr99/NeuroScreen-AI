from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class CombinedQuestionnaireSubmission(BaseModel):
    patient_id: str
    a1: int = Field(..., ge=0, le=1, description="Response to name call (0=typical, 1=at-risk indicator)")
    a2: int = Field(..., ge=0, le=1, description="Eye contact ease (0=typical, 1=at-risk indicator)")
    a3: int = Field(..., ge=0, le=1, description="Pointing to request (0=typical, 1=at-risk indicator)")
    a4: int = Field(..., ge=0, le=1, description="Pointing to share interest (0=typical, 1=at-risk indicator)")
    a5: int = Field(..., ge=0, le=1, description="Pretend play (0=typical, 1=at-risk indicator)")
    a6: int = Field(..., ge=0, le=1, description="Gaze following (0=typical, 1=at-risk indicator)")
    a7: int = Field(..., ge=0, le=1, description="Comforting others (0=typical, 1=at-risk indicator)")
    a8: int = Field(..., ge=0, le=1, description="First words / speech (0=typical, 1=at-risk indicator)")
    a9: int = Field(..., ge=0, le=1, description="Simple gestures (0=typical, 1=at-risk indicator)")
    a10: int = Field(..., ge=0, le=1, description="Aimless staring (0=typical, 1=at-risk indicator)")

    ethnicity: str = Field(default="Others")
    jaundice: str = Field(default="no")
    family_mem_with_asd: str = Field(default="no")
    who_completed_test: str = Field(default="family member")
    clinical_notes: Optional[str] = None
    preferred_model: str = Field(
        default="toddler_qchat",
        description="Must be an eligible questionnaire model: 'toddler_qchat', 'catboost', 'random_forest', or 'lasso_logistic'",
    )


class ModelAuditItem(BaseModel):
    model_key: str
    model_name: str
    scope: str
    is_trained: bool
    is_calibrated: bool
    checkpoint_found: bool
    training_dataset: str
    target_definition_warning: str
    external_validation: str
    uses_visual_cv_features: bool
    eligible_for_screening_support: bool
    eligibility_status: str
    age_window_months: Optional[List[int]] = None


class CombinedQuestionnaireResponse(BaseModel):
    session_id: str
    patient_id: str
    age_months: int
    age_eligibility_status: str
    qchat_total_score: int
    qchat_positive_threshold: int
    qchat_threshold_exceeded: Optional[bool]
    scoring_interpretation: str
    model_used: str
    model_eligible_and_run: bool
    predicted_probability: Optional[float]
    is_calibrated: bool
    risk_tier: str
    confidence_interval: Optional[Dict[str, float]] = None
    status_message: str
    explanation: Dict[str, Any]
    mandatory_disclaimer: str


class CombinedScreeningReportResponse(BaseModel):
    report_generated_at: str
    combined_autism_probability_computed: bool = False
    diagnosis_issued: bool = False
    visual_and_questionnaire_kept_separate: bool = True
    mandatory_disclaimer: str

    # 11 Explicitly Separated Report Sections (Phase 5 Requirement E)
    child_profile_and_age_eligibility: Dict[str, Any]
    photo_observations: Dict[str, Any]
    video_observations: Dict[str, Any]
    live_camera_observations: Dict[str, Any]
    pose_and_hand_measurements: Dict[str, Any]
    eye_gaze_and_head_motion_measurements: Dict[str, Any]
    temporal_movement_features: Dict[str, Any]
    developmental_questionnaire_results: Dict[str, Any]
    eligible_ml_model_output_and_explanation: Dict[str, Any]
    missing_data_and_uncertainty: Dict[str, Any]
    professional_follow_up_information: Dict[str, Any]
