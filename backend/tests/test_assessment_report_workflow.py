import os
import sys
import uuid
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

from app.main import app
from app.core.database import Base, get_db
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


def _public_session_headers():
    resp = client.post("/api/v1/auth/session-intake")
    assert resp.status_code == 200
    return {"Authorization": f"Bearer {resp.json()['access_token']}"}


def _full_behavioral_payload():
    return {
        "a1": 1,
        "a2": 0,
        "a3": 1,
        "a4": 0,
        "a5": 1,
        "a6": 0,
        "a7": 1,
        "a8": 0,
        "a9": 1,
        "a10": 0,
        "ethnicity": "White European",
        "jaundice": "no",
        "family_mem_with_asd": "no",
        "who_completed_test": "family member",
        "social_smile_reciprocity": 1,
        "name_call_orientation": 0,
        "pointing_proto_declarative": 1,
        "pretend_play_engagement": 0,
        "repetitive_motor_mannerisms": 0,
        "monotropic_focus_intensity": 0,
        "gaze_alternation_dyadic": 1,
        "sensory_hypersensitivity": 0,
        "peer_social_interest": 0,
        "gestural_communication": 1,
        "response_latency_mean_sec": 4.5,
    }


@pytest.mark.parametrize("model_name", ["catboost", "random_forest", "lasso_logistic", "toddler_qchat"])
def test_successful_assessment_report_retrieval_and_pdf_download(model_name):
    headers = _public_session_headers()

    p_resp = client.post(
        "/api/v1/patients/",
        json={
            "anonymized_id": f"NS-RPT-{model_name[:4].upper()}-{uuid.uuid4().hex[:4]}",
            "age_months": 24,
            "biological_sex": "Male",
            "referral_source": "Parent / Caregiver",
            "consent_status": "pending",
            "is_synthetic": False,
        },
        headers=headers,
    )
    assert p_resp.status_code == 201
    patient_id = p_resp.json()["id"]

    c_resp = client.post(
        f"/api/v1/research/consent/{patient_id}",
        json={
            "consent_status": "granted",
            "guardian_relationship": "Parent",
            "ethics_approval_ref": "IRB-2026-RPT-01",
            "consent_version": "NS-ICF-v1.0",
        },
        headers=headers,
    )
    assert c_resp.status_code == 200
    assert c_resp.json()["consent_status"] == "granted"

    s_resp = client.post(
        "/api/v1/screenings/",
        json={
            "patient_id": patient_id,
            "preferred_model": model_name,
            "behavioral": _full_behavioral_payload(),
        },
        headers=headers,
    )
    assert s_resp.status_code == 201, s_resp.text
    created = s_resp.json()
    session_id = created["session"]["id"]
    assert created["session"]["patient_id"] == patient_id
    assert created["session"]["status"] == "completed"
    assert created["session"]["is_calibrated"] is True
    assert created["explanations"][0]["status"] == "EXPLAINABILITY_ACTIVE_CALIBRATED"

    detail_resp = client.get(f"/api/v1/screenings/{session_id}", headers=headers)
    assert detail_resp.status_code == 200, detail_resp.text
    detail = detail_resp.json()
    assert detail["session"]["id"] == session_id
    assert detail["model_status"]["model_name"]
    assert detail["model_status"]["supported_explainers"] == ["SHAP", "LIME"]
    assert detail["model_status"]["is_calibrated"] is True
    assert len(detail["explanations"]) == 2
    assert detail["explanations"][0]["feature_importances"]
    first_feat = detail["explanations"][0]["feature_importances"][0]
    assert "display_name" in first_feat and "importance_value" in first_feat

    pdf_resp = client.get(f"/api/v1/screenings/{session_id}/pdf", headers=headers)
    assert pdf_resp.status_code == 200
    assert pdf_resp.headers.get("content-type", "").startswith("application/pdf")
    assert pdf_resp.content[:4] == b"%PDF"

    research_pdf_resp = client.get(f"/api/v1/research/reports/{session_id}/pdf", headers=headers)
    assert research_pdf_resp.status_code == 200
    assert research_pdf_resp.content[:4] == b"%PDF"


def test_under_12m_and_over_36m_preserve_age_gating_on_report_and_pdf():
    headers = _public_session_headers()

    for age, expected_tier in [(8, "OBSERVATION_ONLY_UNDER_12M"), (42, "OUTSIDE_VALIDATED_AGE_RANGE")]:
        p_resp = client.post(
            "/api/v1/patients/",
            json={
                "anonymized_id": f"SYN-AGE-{age}-{uuid.uuid4().hex[:4]}",
                "age_months": age,
                "biological_sex": "Female",
                "referral_source": "Developer Synthetic Testing Mode",
                "consent_status": "pending",
                "is_synthetic": True,
            },
            headers=headers,
        )
        assert p_resp.status_code == 201
        pid = p_resp.json()["id"]

        s_resp = client.post(
            "/api/v1/screenings/",
            json={
                "patient_id": pid,
                "preferred_model": "catboost",
                "behavioral": _full_behavioral_payload(),
            },
            headers=headers,
        )
        assert s_resp.status_code == 201
        session_id = s_resp.json()["session"]["id"]
        assert s_resp.json()["session"]["risk_tier"] == expected_tier
        assert s_resp.json()["session"]["composite_risk_score"] is None
        assert s_resp.json()["session"]["is_calibrated"] is False

        detail_resp = client.get(f"/api/v1/screenings/{session_id}", headers=headers)
        assert detail_resp.status_code == 200
        detail = detail_resp.json()
        assert detail["session"]["risk_tier"] == expected_tier
        assert detail["explanations"][0]["prediction_value"] is None
        assert detail["model_status"]["supported_explainers"] == ["SHAP", "LIME"]

        pdf_resp = client.get(f"/api/v1/screenings/{session_id}/pdf", headers=headers)
        assert pdf_resp.status_code == 200
        assert pdf_resp.content[:4] == b"%PDF"


def test_failed_report_generation_and_access_isolation_paths():
    headers_a = _public_session_headers()
    headers_b = _public_session_headers()

    # 1. Real participant without consent is blocked from assessment & PDF
    p_real = client.post(
        "/api/v1/patients/",
        json={
            "anonymized_id": f"NS-NOCONS-{uuid.uuid4().hex[:4]}",
            "age_months": 24,
            "biological_sex": "Male",
            "referral_source": "Clinic",
            "consent_status": "pending",
            "is_synthetic": False,
        },
        headers=headers_a,
    )
    assert p_real.status_code == 201
    real_pid = p_real.json()["id"]

    blocked_submit = client.post(
        "/api/v1/screenings/",
        json={
            "patient_id": real_pid,
            "preferred_model": "toddler_qchat",
            "behavioral": _full_behavioral_payload(),
        },
        headers=headers_a,
    )
    assert blocked_submit.status_code == 422
    assert "consent" in blocked_submit.json()["detail"].lower()

    # Granting consent without IRB ref fails meaningfully
    missing_irb = client.post(
        f"/api/v1/research/consent/{real_pid}",
        json={
            "consent_status": "granted",
            "guardian_relationship": "Parent",
            "consent_version": "NS-ICF-v1.0",
        },
        headers=headers_a,
    )
    assert missing_irb.status_code == 400
    assert "ethics" in missing_irb.json()["detail"].lower() or "irb" in missing_irb.json()["detail"].lower()

    # 2. Missing session ID returns clean 404 on retrieval and PDF download
    assert client.get("/api/v1/screenings/nonexistent-session", headers=headers_a).status_code == 404
    assert client.get("/api/v1/screenings/nonexistent-session/pdf", headers=headers_a).status_code == 404
    assert client.get("/api/v1/research/reports/nonexistent-session/pdf", headers=headers_a).status_code == 404

    # 3. Cross-session isolation blocks Session B from reading Session A report or PDF
    p_syn = client.post(
        "/api/v1/patients/",
        json={
            "anonymized_id": f"SYN-ISO-{uuid.uuid4().hex[:4]}",
            "age_months": 20,
            "biological_sex": "Female",
            "referral_source": "Dev Test",
            "consent_status": "pending",
            "is_synthetic": True,
        },
        headers=headers_a,
    )
    assert p_syn.status_code == 201
    syn_pid = p_syn.json()["id"]
    s_syn = client.post(
        "/api/v1/screenings/",
        json={
            "patient_id": syn_pid,
            "preferred_model": "toddler_qchat",
            "behavioral": _full_behavioral_payload(),
        },
        headers=headers_a,
    )
    assert s_syn.status_code == 201
    syn_sid = s_syn.json()["session"]["id"]

    assert client.get(f"/api/v1/screenings/{syn_sid}", headers=headers_b).status_code == 403
    assert client.get(f"/api/v1/screenings/{syn_sid}/pdf", headers=headers_b).status_code == 403
    assert client.get(f"/api/v1/research/reports/{syn_sid}/pdf", headers=headers_b).status_code == 403


def test_combined_report_and_pdf_for_synthetic_and_consented_participants():
    headers = _public_session_headers()

    p_syn = client.post(
        "/api/v1/patients/",
        json={
            "anonymized_id": f"SYN-COMB-{uuid.uuid4().hex[:4]}",
            "age_months": 22,
            "biological_sex": "Male",
            "referral_source": "Dev Test",
            "consent_status": "pending",
            "is_synthetic": True,
        },
        headers=headers,
    )
    assert p_syn.status_code == 201
    syn_pid = p_syn.json()["id"]

    q_resp = client.post(
        "/api/v1/combined-screening/questionnaire",
        json={
            "patient_id": syn_pid,
            "a1": 1,
            "a2": 1,
            "a3": 1,
            "a4": 1,
            "a5": 0,
            "a6": 0,
            "a7": 0,
            "a8": 0,
            "a9": 0,
            "a10": 0,
            "preferred_model": "toddler_qchat",
        },
        headers=headers,
    )
    assert q_resp.status_code == 200
    sid = q_resp.json()["session_id"]

    rep_resp = client.get(f"/api/v1/combined-screening/patient/{syn_pid}?session_id={sid}", headers=headers)
    assert rep_resp.status_code == 200
    rep = rep_resp.json()
    assert rep["combined_autism_probability_computed"] is False
    assert rep["diagnosis_issued"] is False
    assert rep["visual_and_questionnaire_kept_separate"] is True
    assert rep["developmental_questionnaire_results"]["qchat_total_score"] == 4

    pdf_resp = client.get(f"/api/v1/combined-screening/patient/{syn_pid}/pdf?session_id={sid}", headers=headers)
    assert pdf_resp.status_code == 200
    assert pdf_resp.content[:4] == b"%PDF"

    # Ineligible model returns clear 400
    bad_model = client.post(
        "/api/v1/combined-screening/questionnaire",
        json={
            "patient_id": syn_pid,
            "a1": 1, "a2": 0, "a3": 0, "a4": 0, "a5": 0,
            "a6": 0, "a7": 0, "a8": 0, "a9": 0, "a10": 0,
            "preferred_model": "xgboost",
        },
        headers=headers,
    )
    assert bad_model.status_code == 400
