import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

backend_dir = Path(__file__).resolve().parent.parent
root_dir = backend_dir.parent
sys.path.insert(0, str(backend_dir))
sys.path.insert(0, str(root_dir))

from app.main import app
from app.core.database import Base, get_db
from app.services.auth_service import AuthService
from ml_engine.phase6_validation import (
    ChildLevelValidationPlanner,
    assert_clinical_dataset_allowed,
    audit_workspace_datasets,
    compute_ece,
)
from ml_engine.registry.model_registry import ModelRegistry

TEST_DATABASE_URL = "sqlite:///:memory:"
engine = create_engine(
    TEST_DATABASE_URL,
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def override_get_db():
    db = TestingSessionLocal()
    try:
        yield db
    finally:
        db.close()


@pytest.fixture(autouse=True)
def setup_db():
    Base.metadata.create_all(bind=engine)
    db = TestingSessionLocal()
    try:
        AuthService.seed_default_users(db)
    finally:
        db.close()
    app.dependency_overrides[get_db] = override_get_db
    yield
    app.dependency_overrides.pop(get_db, None)
    Base.metadata.drop_all(bind=engine)


client = TestClient(app)


def get_auth_headers(role: str = "Assessor"):
    if role.lower() == "administrator":
        email = "admin@neuroscreen.ai"
        pwd = "Admin@12345"
    elif role.lower() == "researcher":
        email = "researcher@neuroscreen.ai"
        pwd = "Researcher@12345"
    else:
        email = "assessor@neuroscreen.ai"
        pwd = "Assessor@12345"
    resp = client.post("/api/v1/auth/login", json={"email": email, "password": pwd})
    assert resp.status_code == 200
    return {"Authorization": f"Bearer {resp.json()['access_token']}"}


def test_dataset_audit_quarantines_corrupted_and_adult_datasets():
    audit = audit_workspace_datasets()
    by_name = {d["filename"]: d for d in audit["dataset_files"]}

    assert by_name["Autism_Screening_Data_Combined.csv"]["quarantined_for_clinical_training"] is True
    assert by_name["Autism-Adult-Data.csv"]["quarantined_for_clinical_training"] is True
    assert by_name["polish_toddler_qchat.sav"]["external_validation_only"] is True
    assert audit["paired_cv_questionnaire_clinical_dataset_available"] is False

    with pytest.raises(ValueError, match="QUARANTINED_CORRUPTED_LABELS"):
        assert_clinical_dataset_allowed("Autism_Screening_Data_Combined.csv", purpose="training")

    with pytest.raises(ValueError, match="EXTERNAL_VALIDATION_ONLY"):
        assert_clinical_dataset_allowed("polish_toddler_qchat.sav", purpose="training")

    with pytest.raises(ValueError, match="SYNTHETIC_DATASET_PROHIBITED"):
        assert_clinical_dataset_allowed("synthetic_cohort.csv", purpose="training")


def test_real_patient_blocked_from_synthetic_stacking_and_rf_multimodal():
    headers = get_auth_headers("Assessor")

    # Register real participant (> 36m so ScreeningService previously routed to stacking_ensemble)
    p_resp = client.post(
        "/api/v1/patients/",
        json={
            "age_months": 42,
            "biological_sex": "male",
            "referral_source": "Developmental Clinic",
            "is_synthetic": False,
            "consent_status": "granted",
            "guardian_relationship": "Parent",
        },
        headers=headers,
    )
    assert p_resp.status_code == 201
    pid = p_resp.json()["id"]

    consent_resp = client.post(
        f"/api/v1/research/consent/{pid}",
        json={
            "consent_status": "granted",
            "guardian_relationship": "Parent",
            "ethics_approval_ref": "IRB-2026-P6-01",
            "protocol_version": "NS-PHASE6-COLL-v1.0",
        },
        headers=headers,
    )
    assert consent_resp.status_code == 200

    # Attempt screening defaulting to older child or explicitly passing synthetic stacking_ensemble
    scr_resp = client.post(
        "/api/v1/screenings/",
        json={
            "patient_id": pid,
            "preferred_model": "stacking_ensemble",
            "behavioral": {
                "social_smile_reciprocity": 1,
                "name_call_orientation": 1,
                "pointing_proto_declarative": 1,
                "pretend_play_engagement": 1,
                "repetitive_motor_mannerisms": 1,
                "monotropic_focus_intensity": 1,
                "gaze_alternation_dyadic": 1,
                "sensory_hypersensitivity": 1,
                "peer_social_interest": 1,
                "gestural_communication": 1,
                "response_latency_mean_sec": 3.5,
            },
        },
        headers=headers,
    )
    assert scr_resp.status_code == 201
    session = scr_resp.json()["session"]
    assert session["is_calibrated"] is False
    assert session["composite_risk_score"] is None
    assert session["risk_tier"] == "INELIGIBLE_SYNTHETIC_MODEL_BLOCKED"
    assert ModelRegistry.is_synthetic_model("stacking_ensemble") is True


def test_quarantined_dataset_rejected_on_research_ml_train_endpoint():
    headers = get_auth_headers("Administrator")
    ds_list = client.get("/api/v1/ml/datasets", headers=headers)
    assert ds_list.status_code == 200
    ds_map = {d["filename"]: d for d in ds_list.json()["datasets"]}
    assert ds_map["Autism_Screening_Data_Combined.csv"]["quarantined_for_clinical_training"] is True
    assert ds_map["polish_toddler_qchat.sav"]["cohort"] == "Toddlers (18–24 months)"

    resp = client.post(
        "/api/v1/ml/train",
        json={"dataset_name": "Autism_Screening_Data_Combined.csv"},
        headers=headers,
    )
    assert resp.status_code == 400
    assert "QUARANTINED_CORRUPTED_LABELS" in resp.json()["detail"]


def test_child_level_validation_planner_and_modality_separation():
    # Repeated sessions per child must never cross train / val / test boundaries
    child_ids = [f"CHILD-{i // 3:02d}" for i in range(60)]
    y_labels = [1 if (i // 3) % 2 == 0 else 0 for i in range(60)]

    plan = ChildLevelValidationPlanner.build_disjoint_child_splits(
        child_ids=child_ids,
        y_labels=y_labels,
        test_fraction=0.20,
        n_inner_cv_folds=4,
        random_state=42,
    )
    assert plan["zero_child_overlap_verified"] is True
    test_children = {child_ids[i] for i in plan["test_indices"]}
    dev_children = {child_ids[i] for i in plan["dev_indices"]}
    assert test_children.isdisjoint(dev_children)
    for tr_idx, val_idx in plan["inner_folds"]:
        assert {child_ids[i] for i in tr_idx}.isdisjoint({child_ids[i] for i in val_idx})

    # Modality isolation between visual CV and questionnaire
    blocked = ChildLevelValidationPlanner.verify_modality_isolation(["questionnaire", "video", "eye_gaze"])
    assert blocked["allowed"] is False
    assert blocked["status"] == "MODALITY_SEPARATION_ENFORCED"

    # Clinical accuracy claim gate blocks synthetic / underpowered cohorts
    gate = ChildLevelValidationPlanner.evaluate_clinical_accuracy_claim_gate(
        unique_children_external=252,
        external_cohort_is_clinical_diagnosis=True,
        external_cohort_is_synthetic=True,
        child_disjointness_verified=True,
        roc_auc=0.93,
        ece=0.05,
    )
    assert gate["clinical_screening_validation_claim_permitted"] is False
    assert compute_ece([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(0.15, abs=1e-4)


def test_phase6_protocol_and_clinician_reference_outcome_workflow():
    headers = get_auth_headers("Assessor")
    researcher_headers = get_auth_headers("Researcher")

    proto = client.get("/api/v1/research/phase6/protocol", headers=researcher_headers)
    assert proto.status_code == 200
    body = proto.json()
    assert body["protocol"]["protocol_version"] == "NS-PHASE6-COLL-v1.0"
    streams = body["data_dictionary_0_36m"]["streams"]
    for stream in ("questionnaire", "photo", "video", "live_camera", "eye_gaze", "clinician_reference_outcome"):
        assert stream in streams

    # Pending consent blocks clinician reference outcome recording
    p_resp = client.post(
        "/api/v1/patients/",
        json={
            "age_months": 24,
            "biological_sex": "female",
            "referral_source": "University Developmental Center",
            "is_synthetic": False,
            "consent_status": "pending",
        },
        headers=headers,
    )
    pid = p_resp.json()["id"]

    # Pending consent blocks clinician reference outcome recording (for independent reviewer -> 422),
    # while intake assessor self-review is blocked (403).
    db = TestingSessionLocal()
    try:
        from app.models.user import User
        from app.core.security import get_password_hash
        reviewer = User(
            email="reviewer_p6@neuroscreen.ai",
            hashed_password=get_password_hash("Reviewer@12345"),
            full_name="Dr. Independent Specialist",
            role="Assessor",
            clinic_id="CLINIC-DEFAULT",
            is_active=True,
        )
        db.add(reviewer)
        db.commit()
    finally:
        db.close()

    rev_login = client.post(
        "/api/v1/auth/login",
        json={"email": "reviewer_p6@neuroscreen.ai", "password": "Reviewer@12345"},
    )
    assert rev_login.status_code == 200
    rev_headers = {"Authorization": f"Bearer {rev_login.json()['access_token']}"}

    blocked_ref = client.post(
        f"/api/v1/research/phase6/reference-outcome/{pid}",
        json={
            "assessment_date": "2026-11-29T10:00:00",
            "clinician_reviewer_role": "Developmental Pediatrician",
            "diagnostic_standard": "ADOS-2 + ADI-R + DSM-5",
            "reference_outcome_category": "ASD_CONFIRMED",
            "binary_reference_label": 1,
            "ethics_approval_ref": "IRB-2026-P6-01",
        },
        headers=rev_headers,
    )
    assert blocked_ref.status_code == 422

    # Grant consent + IRB ref
    client.post(
        f"/api/v1/research/consent/{pid}",
        json={
            "consent_status": "granted",
            "guardian_relationship": "Parent",
            "ethics_approval_ref": "IRB-2026-P6-01",
            "protocol_version": "NS-PHASE6-COLL-v1.0",
            "consent_version": "NS-ICF-v1.0",
        },
        headers=headers,
    )

    # Intake assessor CANNOT independently review their own participant (403)
    self_review = client.post(
        f"/api/v1/research/phase6/reference-outcome/{pid}",
        json={
            "assessment_date": "2026-11-29T10:00:00",
            "clinician_reviewer_role": "Developmental Pediatrician",
            "diagnostic_standard": "ADOS-2 + ADI-R + DSM-5",
            "reference_outcome_category": "ASD_CONFIRMED",
            "binary_reference_label": 1,
        },
        headers=headers,
    )
    assert self_review.status_code == 403

    ok_ref = client.post(
        f"/api/v1/research/phase6/reference-outcome/{pid}",
        json={
            "assessment_date": "2026-11-29T10:00:00",
            "clinician_reviewer_role": "Developmental Pediatrician",
            "reviewer_qualifications": "MD, Developmental-Behavioral Pediatrics",
            "diagnostic_standard": "ADOS-2 + ADI-R + DSM-5",
            "reference_outcome_category": "ASD_CONFIRMED",
            "binary_reference_label": 1,
        },
        headers=rev_headers,
    )
    assert ok_ref.status_code == 201
    assert ok_ref.json()["form_type"] == "clinician_reference_outcome"
    assert ok_ref.json()["caregiver_concerns"]["binary_reference_label"] == 1
    assert ok_ref.json()["caregiver_concerns"]["independent_from_intake_assessor"] is True

    # Eligibility check reports real clinician-verified count and halts under threshold
    elig = client.get("/api/v1/research/train/eligibility", headers=researcher_headers)
    assert elig.status_code == 200
    er = elig.json()["eligibility_report"]
    assert er["is_eligible"] is False
    assert er["clinician_reference_outcomes_count"] == 1
    assert er["synthetic_exclusion_enforced"] is True
    assert er["visual_questionnaire_kept_separate"] is True
