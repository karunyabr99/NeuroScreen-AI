import io
import os
import sys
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


def make_photo_bytes() -> bytes:
    arr = np.full((240, 320, 3), 130, dtype=np.uint8)
    cv2.rectangle(arr, (40, 40), (260, 200), (220, 220, 220), 3)
    rgb = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return buf.getvalue()


def test_public_intake_session_isolates_private_clinic_records():
    # 1. Seed a private clinic/admin child record separately
    db = TestingSessionLocal()
    clinic_pat = Patient(
        id=str(uuid.uuid4()),
        anonymized_id="CLINIC-PRIVATE-001",
        age_months=26,
        biological_sex="Male",
        referral_source="Hospital Clinic",
        consent_status="granted",
        assessor_id="ASSESSOR-01",
        is_synthetic=False,
    )
    db.add(clinic_pat)
    db.commit()
    clinic_pid = clinic_pat.id
    db.close()

    # 2. Initialize browser intake session without login
    sess_resp = client.post("/api/v1/auth/session-intake")
    assert sess_resp.status_code == 200
    sess = sess_resp.json()
    assert sess["role"] == "PublicParticipantSession"
    assert "admin@" not in str(sess).lower()
    headers_a = {"Authorization": f"Bearer {sess['access_token']}"}

    # 3. Session A MUST NOT see clinic_pat or access clinic_pat, admin routes, or datasets
    list_a = client.get("/api/v1/patients/", headers=headers_a)
    assert list_a.status_code == 200
    assert list_a.json() == []

    assert client.get(f"/api/v1/patients/{clinic_pid}", headers=headers_a).status_code == 403
    assert client.get(f"/api/v1/combined-screening/patient/{clinic_pid}", headers=headers_a).status_code == 403
    assert client.delete(f"/api/v1/patients/{clinic_pid}", headers=headers_a).status_code == 403
    assert client.get("/api/v1/auth/users", headers=headers_a).status_code == 403
    assert client.get("/api/v1/research/dataset/export-csv", headers=headers_a).status_code == 403

    # 4. Separate Session B must also be isolated from Session A
    sess_b = client.post("/api/v1/auth/session-intake").json()
    headers_b = {"Authorization": f"Bearer {sess_b['access_token']}"}
    assert sess["session_namespace"] != sess_b["session_namespace"]


def test_public_intake_session_enforces_consent_and_supports_workflows():
    headers = {"Authorization": f"Bearer {client.post('/api/v1/auth/session-intake').json()['access_token']}"}

    # 1. Create participant (defaults to pending consent)
    p_resp = client.post(
        "/api/v1/patients/",
        headers=headers,
        json={"age_months": 24, "biological_sex": "Female", "referral_source": "Parent"},
    )
    assert p_resp.status_code == 201
    pid = p_resp.json()["id"]
    assert p_resp.json()["consent_status"] == "pending"

    # 2. Pending consent MUST block media upload, live-probe, and questionnaire
    img = make_photo_bytes()
    assert (
        client.post(
            "/api/v1/media/upload",
            headers=headers,
            data={"patient_id": pid, "media_type": "image", "task_context": "free_play"},
            files={"file": ("photo.png", img, "image/png")},
        ).status_code
        == 403
    )
    assert (
        client.post(
            "/api/v1/combined-screening/questionnaire",
            headers=headers,
            json={
                "patient_id": pid,
                "a1": 0, "a2": 0, "a3": 0, "a4": 0, "a5": 0,
                "a6": 0, "a7": 0, "a8": 0, "a9": 0, "a10": 0,
            },
        ).status_code
        == 403
    )

    # 3. Granting consent without IRB ref MUST be rejected (400), while valid IRB + version succeeds
    no_irb = client.post(
        f"/api/v1/research/consent/{pid}",
        headers=headers,
        json={"consent_status": "granted", "guardian_relationship": "Mother"},
    )
    assert no_irb.status_code == 400

    consent_resp = client.post(
        f"/api/v1/research/consent/{pid}",
        headers=headers,
        json={
            "consent_status": "granted",
            "guardian_relationship": "Mother",
            "ethics_approval_ref": "IRB-2026-SESSION-01",
            "consent_version": "NS-ICF-v1.0",
        },
    )
    assert consent_resp.status_code == 200
    assert consent_resp.json()["consent_status"] == "granted"
    assert consent_resp.json()["ethics_approval_ref"] == "IRB-2026-SESSION-01"
    assert consent_resp.json()["consent_version"] == "NS-ICF-v1.0"
    assert consent_resp.json()["consent_granted_by"] is not None

    up = client.post(
        "/api/v1/media/upload",
        headers=headers,
        data={"patient_id": pid, "media_type": "image", "task_context": "free_play"},
        files={"file": ("photo.png", img, "image/png")},
    )
    assert up.status_code == 201
    mid = up.json()["id"]
    assert client.post(f"/api/v1/media/{mid}/analyze", headers=headers, json={"task_context": "free_play"}).status_code == 200

    # Other browser session STILL gets 403 on this participant & media
    headers_other = {"Authorization": f"Bearer {client.post('/api/v1/auth/session-intake').json()['access_token']}"}
    assert client.get(f"/api/v1/media/{mid}/stream", headers=headers_other).status_code == 403
    assert client.get(f"/api/v1/combined-screening/patient/{pid}/pdf", headers=headers_other).status_code == 403

    # Owner browser session gets Questionnaire + Combined Report + PDF cleanly
    q_resp = client.post(
        "/api/v1/combined-screening/questionnaire",
        headers=headers,
        json={
            "patient_id": pid,
            "a1": 0, "a2": 0, "a3": 0, "a4": 0, "a5": 0,
            "a6": 0, "a7": 0, "a8": 0, "a9": 0, "a10": 0,
        },
    )
    assert q_resp.status_code == 200
    pdf = client.get(f"/api/v1/combined-screening/patient/{pid}/pdf", headers=headers)
    assert pdf.status_code == 200
    assert pdf.content.startswith(b"%PDF")

    # Standard Assessments -> Screenings Results -> PDF retrieval in same session
    scr = client.post(
        "/api/v1/screenings/",
        headers=headers,
        json={
            "patient_id": pid,
            "preferred_model": "toddler_qchat",
            "behavioral": {
                "a1": 0, "a2": 0, "a3": 1, "a4": 0, "a5": 0,
                "a6": 0, "a7": 0, "a8": 0, "a9": 0, "a10": 0,
                "ethnicity": "Others", "jaundice": "no", "family_mem_with_asd": "no",
                "who_completed_test": "family member",
            },
        },
    )
    assert scr.status_code == 201, scr.text
    sid = scr.json()["session"]["id"]

    # Results list & detail work in owner session, blocked for other browser session
    listed = client.get("/api/v1/screenings/", headers=headers)
    assert listed.status_code == 200
    assert any(s["id"] == sid for s in listed.json())
    assert client.get(f"/api/v1/screenings/{sid}", headers=headers).status_code == 200
    scr_pdf = client.get(f"/api/v1/screenings/{sid}/pdf", headers=headers)
    assert scr_pdf.status_code == 200
    assert scr_pdf.content.startswith(b"%PDF")

    assert client.get(f"/api/v1/screenings/{sid}", headers=headers_other).status_code == 403
    assert client.get(f"/api/v1/screenings/{sid}/pdf", headers=headers_other).status_code == 403
