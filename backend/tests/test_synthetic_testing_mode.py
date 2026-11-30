import io
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/ultralytics")

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

backend_dir = Path(__file__).resolve().parent.parent
root_dir = backend_dir.parent
sys.path.insert(0, str(backend_dir))
sys.path.insert(0, str(root_dir))

from app.core.database import Base, get_db
from app.main import app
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


def get_session_headers():
    resp = client.post("/api/v1/auth/session-intake")
    assert resp.status_code == 200
    return {"Authorization": f"Bearer {resp.json()['access_token']}"}


def get_staff_headers(role: str = "Assessor"):
    if role.lower() == "researcher":
        email, pwd = "researcher@neuroscreen.ai", "Researcher@12345"
    elif role.lower() == "administrator":
        email, pwd = "admin@neuroscreen.ai", "Admin@12345"
    else:
        email, pwd = "assessor@neuroscreen.ai", "Assessor@12345"
    resp = client.post("/api/v1/auth/login", json={"email": email, "password": pwd})
    assert resp.status_code == 200
    return {"Authorization": f"Bearer {resp.json()['access_token']}"}


def test_dev_testing_requires_session_or_auth_and_creates_isolated_synthetic_profile():
    assert client.get("/api/v1/dev-testing/assets").status_code == 401

    session_headers = get_session_headers()
    staff_headers = get_staff_headers("Assessor")

    # Public participant sessions MUST be blocked from dev-testing routes and synthetic creation
    assert client.get("/api/v1/dev-testing/assets", headers=session_headers).status_code == 403
    assert client.get("/api/v1/dev-testing/sample-media/photo", headers=session_headers).status_code == 403
    assert (
        client.post(
            "/api/v1/dev-testing/synthetic-participant",
            json={"age_months": 24, "biological_sex": "male", "label": "Unauthorized Session"},
            headers=session_headers,
        ).status_code
        == 403
    )

    assets = client.get("/api/v1/dev-testing/assets", headers=staff_headers)
    assert assets.status_code == 200
    data = assets.json()
    assert data["mode"] == "DEVELOPMENT_SYNTHETIC_TESTING_ONLY"
    assert data["clinical_use_prohibited"] is True
    assert len(data["sample_assets"]) == 3
    assert len(data["questionnaire_test_cases"]) == 4

    syn_resp = client.post(
        "/api/v1/dev-testing/synthetic-participant",
        json={"age_months": 24, "biological_sex": "male", "label": "Module Test"},
        headers=staff_headers,
    )
    assert syn_resp.status_code == 201
    pat = syn_resp.json()
    assert pat["is_synthetic"] is True
    assert pat["anonymized_id"].startswith("SYN-TEST-")
    assert pat["consent_status"] == "granted"

    # Public session isolation remains intact even for staff synthetic test profiles
    assert client.get(f"/api/v1/patients/{pat['id']}", headers=session_headers).status_code == 403


def test_photo_and_no_landmark_sample_testing_with_contrast_brightness_sharpness():
    headers = get_staff_headers("Assessor")
    pid = client.post(
        "/api/v1/dev-testing/synthetic-participant",
        json={"age_months": 24},
        headers=headers,
    ).json()["id"]

    # 1. Portrait sample photo
    img_bytes = client.get("/api/v1/dev-testing/sample-media/photo", headers=headers).content
    assert len(img_bytes) > 2000

    up = client.post(
        "/api/v1/media/upload",
        headers=headers,
        data={"patient_id": pid, "media_type": "image", "task_context": "structured_tabletop_assessment"},
        files={"file": ("dev_sample_portrait.png", img_bytes, "image/png")},
    )
    assert up.status_code == 201
    mid = up.json()["id"]

    an = client.post(f"/api/v1/media/{mid}/analyze", headers=headers, json={"task_context": "structured_tabletop_assessment"})
    assert an.status_code == 200
    body = an.json()
    iq = body["image_quality_and_context"]
    assert up.json()["is_synthetic"] is True
    assert iq["mean_luminance"] is not None
    assert iq["laplacian_variance_sharpness"] is not None
    assert iq["rms_contrast"] is not None

    # 2. No-landmarks calibration card shows explicit missing-observation disclosures
    blank_bytes = client.get("/api/v1/dev-testing/sample-media/photo_no_landmarks", headers=headers).content
    up2 = client.post(
        "/api/v1/media/upload",
        headers=headers,
        data={"patient_id": pid, "media_type": "image", "task_context": "structured_tabletop_assessment"},
        files={"file": ("dev_sample_no_landmarks.png", blank_bytes, "image/png")},
    )
    assert up2.status_code == 201
    mid2 = up2.json()["id"]
    an2 = client.post(f"/api/v1/media/{mid2}/analyze", headers=headers, json={"task_context": "structured_tabletop_assessment"})
    assert an2.status_code == 200
    b2 = an2.json()
    assert b2["movement_and_pose"]["pose_detected"] is False
    assert b2["gesture_and_actions"]["hands_detected"] is False
    assert b2["gaze_measurements"]["iris_detected"] is False
    assert len(b2["image_quality_and_context"]["missing_observations"]) > 0

    pdf_resp = client.get(f"/api/v1/media/{mid}/pdf", headers=headers)
    assert pdf_resp.status_code == 200
    assert pdf_resp.content.startswith(b"%PDF-")


def test_video_and_eye_gaze_and_live_probe_and_combined_report_with_isolation():
    headers = get_staff_headers("Assessor")
    researcher_headers = get_staff_headers("Researcher")

    # Create synthetic toddler participant (30m)
    syn_pat = client.post(
        "/api/v1/dev-testing/synthetic-participant",
        json={"age_months": 30, "biological_sex": "male"},
        headers=headers,
    ).json()
    pid = syn_pat["id"]

    # Module 2 & 4: Upload & analyze sample movement video (checks temporal + eye-gaze safeguards + tracking coverage)
    vid_bytes = client.get("/api/v1/dev-testing/sample-media/video", headers=headers).content
    assert len(vid_bytes) > 5000

    v_up = client.post(
        "/api/v1/media/upload",
        headers=headers,
        data={"patient_id": pid, "media_type": "video", "task_context": "structured_joint_attention"},
        files={"file": ("dev_sample_movement.mp4", vid_bytes, "video/mp4")},
    )
    assert v_up.status_code == 201
    vid_id = v_up.json()["id"]

    v_an = client.post(
        f"/api/v1/media/{vid_id}/analyze",
        headers=headers,
        json={"task_context": "structured_joint_attention", "measure_gaze_orientation": True},
    )
    assert v_an.status_code == 200
    va = v_an.json()
    viq = va["image_quality_and_context"]
    assert viq["readable_frame_count"] >= 45
    assert "temporal_features" in viq
    assert "missing_data_summary" in viq
    assert va["ethical_safeguards"]["facial_autism_inference_attempted"] is False
    assert va["ethical_safeguards"]["webcam_infrared_equivalence_claimed"] is False

    # Module 3: Transient live-camera frame probe (does NOT persist recording on disk)
    img_bytes = client.get("/api/v1/dev-testing/sample-media/photo", headers=headers).content
    before_media_count = len(client.get(f"/api/v1/media/patient/{pid}", headers=headers).json())
    probe = client.post(
        "/api/v1/media/live-probe",
        headers=headers,
        data={"patient_id": pid, "task_context": "live_video_assessment"},
        files={"file": ("live_probe.png", img_bytes, "image/png")},
    )
    assert probe.status_code == 200
    assert "quality_metrics" in probe.json()
    assert probe.json()["quality_metrics"]["mean_luminance"] is not None
    assert probe.json()["quality_metrics"]["laplacian_variance_sharpness"] is not None
    assert "landmark_overlays" in probe.json()
    after_media_count = len(client.get(f"/api/v1/media/patient/{pid}", headers=headers).json())
    assert after_media_count == before_media_count

    # Module 5: Questionnaire artificial test cases across ages (<12m, 24m low, 30m high, >36m)
    infant_id = client.post("/api/v1/dev-testing/synthetic-participant", json={"age_months": 8}, headers=headers).json()["id"]
    q_inf = client.post(
        "/api/v1/combined-screening/questionnaire",
        headers=headers,
        json={"patient_id": infant_id, "a1": 1, "a2": 1, "a3": 1, "a4": 1, "a5": 0, "a6": 0, "a7": 0, "a8": 0, "a9": 0, "a10": 0, "preferred_model": "toddler_qchat"},
    )
    assert q_inf.status_code == 200
    assert q_inf.json()["age_eligibility_status"] == "OBSERVATION_ONLY_UNDER_12M"
    assert q_inf.json()["predicted_probability"] is None

    low_id = client.post("/api/v1/dev-testing/synthetic-participant", json={"age_months": 24}, headers=headers).json()["id"]
    q_low = client.post(
        "/api/v1/combined-screening/questionnaire",
        headers=headers,
        json={"patient_id": low_id, "a1": 0, "a2": 0, "a3": 0, "a4": 0, "a5": 0, "a6": 0, "a7": 0, "a8": 0, "a9": 0, "a10": 1, "preferred_model": "catboost"},
    )
    assert q_low.status_code == 200
    assert q_low.json()["is_calibrated"] is True
    assert q_low.json()["predicted_probability"] < 0.5

    for model_key in ("random_forest", "lasso_logistic"):
        q_alt = client.post(
            "/api/v1/combined-screening/questionnaire",
            headers=headers,
            json={"patient_id": low_id, "a1": 1, "a2": 1, "a3": 1, "a4": 1, "a5": 1, "a6": 0, "a7": 0, "a8": 0, "a9": 0, "a10": 0, "preferred_model": model_key},
        )
        assert q_alt.status_code == 200
        assert q_alt.json()["is_calibrated"] is True
        assert q_alt.json()["predicted_probability"] is not None

    q_high = client.post(
        "/api/v1/combined-screening/questionnaire",
        headers=headers,
        json={"patient_id": pid, "a1": 1, "a2": 1, "a3": 1, "a4": 1, "a5": 1, "a6": 1, "a7": 1, "a8": 1, "a9": 0, "a10": 0, "preferred_model": "toddler_qchat"},
    )
    assert q_high.status_code == 200
    assert q_high.json()["is_calibrated"] is True
    assert q_high.json()["predicted_probability"] >= 0.65

    older_id = client.post("/api/v1/dev-testing/synthetic-participant", json={"age_months": 42}, headers=headers).json()["id"]
    q_old = client.post(
        "/api/v1/combined-screening/questionnaire",
        headers=headers,
        json={"patient_id": older_id, "a1": 1, "a2": 1, "a3": 0, "a4": 1, "a5": 0, "a6": 1, "a7": 0, "a8": 1, "a9": 0, "a10": 0, "preferred_model": "toddler_qchat"},
    )
    assert q_old.status_code == 200
    assert q_old.json()["age_eligibility_status"] == "OUTSIDE_VALIDATED_AGE_RANGE_OVER_36M"
    assert q_old.json()["predicted_probability"] is None

    # Module 6: Combined report + PDF export for synthetic participant
    rep = client.get(f"/api/v1/combined-screening/patient/{pid}", headers=headers)
    assert rep.status_code == 200
    rj = rep.json()
    assert rj["combined_autism_probability_computed"] is False
    assert rj["visual_and_questionnaire_kept_separate"] is True
    assert rj["child_profile_and_age_eligibility"]["is_synthetic"] is True
    assert rj["video_observations"]["available"] is True
    assert rj["developmental_questionnaire_results"]["available"] is True

    cpdf = client.get(f"/api/v1/combined-screening/patient/{pid}/pdf", headers=headers)
    assert cpdf.status_code == 200
    assert cpdf.content.startswith(b"%PDF-")

    # Module 7: Data isolation — synthetic test profiles MUST NOT appear in real CSV exports or real participant counts
    real_csv = client.get("/api/v1/research/dataset/export-csv?export_type=real", headers=researcher_headers)
    assert real_csv.status_code == 200
    assert syn_pat["anonymized_id"] not in real_csv.text

    overview = client.get("/api/v1/research/dataset/overview", headers=researcher_headers).json()
    assert overview["real_participants"] == 0
    assert overview["synthetic_participants"] >= 4
