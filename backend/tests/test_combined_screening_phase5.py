import io
import os
import sys
import tempfile
import uuid
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/ultralytics")

import cv2
import numpy as np
from PIL import Image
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
from app.models.patient import Patient
from app.services.auth_service import AuthService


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
    email = f"{role.lower()}@neuroscreen.ai"
    pwd = f"{role.capitalize()}@12345"
    resp = client.post("/api/v1/auth/login", json={"email": email, "password": pwd})
    return {"Authorization": f"Bearer {resp.json()['access_token']}"}


def create_patient(consent_status: str = "granted", age_months: int = 24) -> str:
    db = TestingSessionLocal()
    p = Patient(
        id=str(uuid.uuid4()),
        anonymized_id=f"NS-P5-{uuid.uuid4().hex[:6].upper()}",
        age_months=age_months,
        biological_sex="Male",
        referral_source="Clinic",
        guardian_relationship="Parent",
        consent_status=consent_status,
        protocol_version="NS-DATA-COLL-v1.0",
        assessor_id="ASSESSOR-01",
        is_synthetic=False,
    )
    db.add(p)
    db.commit()
    pid = p.id
    db.close()
    return pid


def make_photo_bytes() -> bytes:
    arr = np.full((240, 320, 3), 130, dtype=np.uint8)
    cv2.rectangle(arr, (40, 40), (260, 200), (220, 220, 220), 3)
    rgb = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return buf.getvalue()


def make_mp4_bytes(frames: int = 35, fps: float = 10.0) -> bytes:
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
        p = Path(f.name)
    try:
        w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), fps, (320, 240))
        assert w.isOpened()
        for i in range(frames):
            fr = np.full((240, 320, 3), 120, dtype=np.uint8)
            cv2.circle(fr, (50 + i * 4, 120), 20, (240, 240, 240), -1)
            w.write(fr)
        w.release()
        return p.read_bytes()
    finally:
        if p.exists():
            p.unlink()


def test_ml_model_audit_and_ineligible_model_rejection():
    headers = get_auth_headers("Assessor")
    audit_resp = client.get("/api/v1/combined-screening/model-audit", headers=headers)
    assert audit_resp.status_code == 200
    items = {m["model_key"]: m for m in audit_resp.json()}

    # Eligible questionnaire models
    assert items["toddler_qchat"]["eligible_for_screening_support"] is True
    assert items["toddler_qchat"]["uses_visual_cv_features"] is False
    assert "sum(A1..A10)" in items["toddler_qchat"]["target_definition_warning"] or "Q-CHAT-10" in items["toddler_qchat"]["target_definition_warning"]

    assert items["catboost"]["eligible_for_screening_support"] is True
    assert items["random_forest"]["eligible_for_screening_support"] is True
    assert items["lasso_logistic"]["eligible_for_screening_support"] is True

    # Synthetic / Untrained / Joint Fusion must be INELIGIBLE
    assert items["stacking_ensemble"]["eligible_for_screening_support"] is False
    assert items["stacking_ensemble"]["eligibility_status"] == "INELIGIBLE_SYNTHETIC_EXPERIMENTAL"
    assert items["random_forest_multimodal"]["eligible_for_screening_support"] is False
    assert items["xgboost"]["eligible_for_screening_support"] is False
    assert items["pytorch_fusion"]["eligible_for_screening_support"] is False
    assert items["joint_cv_questionnaire_fusion"]["eligible_for_screening_support"] is False

    # Attempting to submit synthetic stacking_ensemble must be rejected
    pid = create_patient(consent_status="granted", age_months=24)
    bad = client.post(
        "/api/v1/combined-screening/questionnaire",
        headers=headers,
        json={
            "patient_id": pid,
            "a1": 1, "a2": 1, "a3": 1, "a4": 1, "a5": 1,
            "a6": 0, "a7": 0, "a8": 0, "a9": 0, "a10": 0,
            "preferred_model": "stacking_ensemble",
        },
    )
    assert bad.status_code == 400
    assert "not eligible" in bad.json()["detail"].lower()


def test_questionnaire_scoring_and_age_eligibility_gates():
    headers = get_auth_headers("Assessor")

    # 1. Under 12m -> Observation only, ML score withheld
    pid_infant = create_patient(consent_status="granted", age_months=8)
    r_inf = client.post(
        "/api/v1/combined-screening/questionnaire",
        headers=headers,
        json={
            "patient_id": pid_infant,
            "a1": 1, "a2": 1, "a3": 1, "a4": 1, "a5": 0,
            "a6": 0, "a7": 0, "a8": 0, "a9": 0, "a10": 0,
            "preferred_model": "toddler_qchat",
        },
    )
    assert r_inf.status_code == 200, r_inf.text
    b_inf = r_inf.json()
    assert b_inf["age_eligibility_status"] == "OBSERVATION_ONLY_UNDER_12M"
    assert b_inf["qchat_total_score"] == 4
    assert b_inf["qchat_threshold_exceeded"] is None
    assert b_inf["predicted_probability"] is None
    assert b_inf["model_eligible_and_run"] is False

    # 2. Over 36m -> Outside toddler model age window
    pid_older = create_patient(consent_status="granted", age_months=48)
    r_old = client.post(
        "/api/v1/combined-screening/questionnaire",
        headers=headers,
        json={
            "patient_id": pid_older,
            "a1": 1, "a2": 1, "a3": 1, "a4": 1, "a5": 1,
            "a6": 0, "a7": 0, "a8": 0, "a9": 0, "a10": 0,
            "preferred_model": "toddler_qchat",
        },
    )
    assert r_old.status_code == 200, r_old.text
    b_old = r_old.json()
    assert b_old["age_eligibility_status"] == "OUTSIDE_VALIDATED_AGE_RANGE_OVER_36M"
    assert b_old["predicted_probability"] is None
    assert b_old["model_eligible_and_run"] is False

    # 3. 24m Eligible Toddler -> Q-CHAT score 6/10 >= 4, calibrated output
    pid_toddler = create_patient(consent_status="granted", age_months=24)
    r_tod = client.post(
        "/api/v1/combined-screening/questionnaire",
        headers=headers,
        json={
            "patient_id": pid_toddler,
            "a1": 1, "a2": 1, "a3": 1, "a4": 1, "a5": 1,
            "a6": 1, "a7": 0, "a8": 0, "a9": 0, "a10": 0,
            "preferred_model": "toddler_qchat",
        },
    )
    assert r_tod.status_code == 200, r_tod.text
    b_tod = r_tod.json()
    assert b_tod["age_eligibility_status"] == "ELIGIBLE_TODDLER_SCREENING_12_36M"
    assert b_tod["qchat_total_score"] == 6
    assert b_tod["qchat_threshold_exceeded"] is True
    assert b_tod["model_eligible_and_run"] is True
    assert b_tod["predicted_probability"] is not None


def test_combined_11_section_report_and_pdf_with_all_modalities():
    headers = get_auth_headers("Assessor")
    pid = create_patient(consent_status="granted", age_months=22)

    # 1. Photo upload + analyze
    up_img = client.post(
        "/api/v1/media/upload",
        headers=headers,
        data={"patient_id": pid, "media_type": "image", "task_context": "structured_tabletop_assessment"},
        files={"file": ("play_photo.png", make_photo_bytes(), "image/png")},
    )
    assert up_img.status_code == 201
    assert client.post(
        f"/api/v1/media/{up_img.json()['id']}/analyze",
        headers=headers,
        json={"task_context": "structured_tabletop_assessment"},
    ).status_code == 200

    # 2. Uploaded video + analyze
    mp4 = make_mp4_bytes()
    up_vid = client.post(
        "/api/v1/media/upload",
        headers=headers,
        data={"patient_id": pid, "media_type": "video", "task_context": "structured_joint_attention"},
        files={"file": ("recorded_session.mp4", mp4, "video/mp4")},
    )
    assert up_vid.status_code == 201
    assert client.post(
        f"/api/v1/media/{up_vid.json()['id']}/analyze",
        headers=headers,
        json={"task_context": "structured_joint_attention"},
    ).status_code == 200

    # 3. Live camera recording + analyze
    up_live = client.post(
        "/api/v1/media/upload",
        headers=headers,
        data={"patient_id": pid, "media_type": "video", "task_context": "free_movement"},
        files={"file": ("live_camera_12345.mp4", mp4, "video/mp4")},
    )
    assert up_live.status_code == 201
    assert client.post(
        f"/api/v1/media/{up_live.json()['id']}/analyze",
        headers=headers,
        json={"task_context": "free_movement"},
    ).status_code == 200

    # 4. Questionnaire submission (CatBoost research model)
    q_resp = client.post(
        "/api/v1/combined-screening/questionnaire",
        headers=headers,
        json={
            "patient_id": pid,
            "a1": 0, "a2": 0, "a3": 1, "a4": 0, "a5": 0,
            "a6": 0, "a7": 0, "a8": 0, "a9": 0, "a10": 0,
            "preferred_model": "catboost",
        },
    )
    assert q_resp.status_code == 200, q_resp.text

    # 5. Fetch 11-Section Combined Report
    rep_resp = client.get(f"/api/v1/combined-screening/patient/{pid}", headers=headers)
    assert rep_resp.status_code == 200, rep_resp.text
    rep = rep_resp.json()

    expected_sections = [
        "child_profile_and_age_eligibility",
        "photo_observations",
        "video_observations",
        "live_camera_observations",
        "pose_and_hand_measurements",
        "eye_gaze_and_head_motion_measurements",
        "temporal_movement_features",
        "developmental_questionnaire_results",
        "eligible_ml_model_output_and_explanation",
        "missing_data_and_uncertainty",
        "professional_follow_up_information",
    ]
    for sec in expected_sections:
        assert sec in rep

    assert rep["combined_autism_probability_computed"] is False
    assert rep["diagnosis_issued"] is False
    assert rep["visual_and_questionnaire_kept_separate"] is True
    assert rep["photo_observations"]["available"] is True
    assert rep["video_observations"]["available"] is True
    assert rep["live_camera_observations"]["available"] is True
    assert rep["developmental_questionnaire_results"]["qchat_total_score"] == 1
    assert rep["developmental_questionnaire_results"]["qchat_threshold_exceeded"] is False
    assert rep["eligible_ml_model_output_and_explanation"]["combined_with_visual_cv_features"] is False
    assert "does not diagnose autism" in rep["mandatory_disclaimer"].lower()

    # 6. Export Combined PDF
    pdf_resp = client.get(f"/api/v1/combined-screening/patient/{pid}/pdf", headers=headers)
    assert pdf_resp.status_code == 200
    assert pdf_resp.headers["content-type"] == "application/pdf"
    assert pdf_resp.content.startswith(b"%PDF")


def test_consent_and_auth_enforcement_for_combined_screening():
    headers = get_auth_headers("Assessor")
    pid_pending = create_patient(consent_status="pending", age_months=20)

    # Unauthenticated rejected
    assert client.get(f"/api/v1/combined-screening/patient/{pid_pending}").status_code == 401

    # Pending consent blocks questionnaire
    q_blocked = client.post(
        "/api/v1/combined-screening/questionnaire",
        headers=headers,
        json={
            "patient_id": pid_pending,
            "a1": 0, "a2": 0, "a3": 0, "a4": 0, "a5": 0,
            "a6": 0, "a7": 0, "a8": 0, "a9": 0, "a10": 0,
            "preferred_model": "toddler_qchat",
        },
    )
    assert q_blocked.status_code == 403

    # Withdrawn consent blocks combined report & PDF
    db = TestingSessionLocal()
    pat = db.query(Patient).filter(Patient.id == pid_pending).first()
    pat.consent_status = "withdrawn"
    db.commit()
    db.close()

    assert client.get(f"/api/v1/combined-screening/patient/{pid_pending}", headers=headers).status_code == 403
    assert client.get(f"/api/v1/combined-screening/patient/{pid_pending}/pdf", headers=headers).status_code == 403
