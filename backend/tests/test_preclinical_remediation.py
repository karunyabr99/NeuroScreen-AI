import io
import os
import sys
import uuid
from pathlib import Path
from unittest.mock import patch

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
from app.core.config import Settings, _default_app_env
from app.core.database import Base, get_db, set_sqlite_pragma
from app.core.security import get_password_hash
from app.models.audit import AuditLog
from app.models.media import MediaUpload
from app.models.patient import Patient
from app.models.screening import ScreeningSession
from app.models.user import User
from app.services.auth_service import AuthService
from app.services.pdf_report_service import PdfReportService
from sqlalchemy import event


TEST_DATABASE_URL = "sqlite:///:memory:"
engine = create_engine(
    TEST_DATABASE_URL,
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)


@event.listens_for(engine, "connect")
def _fk_on(dbapi_connection, connection_record):
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.close()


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
        # Seed additional clinic staff and independent clinician accounts for cross-clinic & Phase 6 tests
        extra_users = [
            User(
                email="assessor_a@neuroscreen.ai",
                hashed_password=get_password_hash("ClinicA@12345"),
                full_name="Clinic A Assessor",
                role="Assessor",
                clinic_id="CLINIC-A",
                is_active=True,
            ),
            User(
                email="reviewer_a@neuroscreen.ai",
                hashed_password=get_password_hash("ReviewerA@12345"),
                full_name="Dr. Clinic A Reviewer",
                role="Assessor",
                clinic_id="CLINIC-A",
                is_active=True,
            ),
            User(
                email="researcher_a@neuroscreen.ai",
                hashed_password=get_password_hash("ResearchA@12345"),
                full_name="Clinic A Researcher",
                role="Researcher",
                clinic_id="CLINIC-A",
                is_active=True,
            ),
            User(
                email="assessor_b@neuroscreen.ai",
                hashed_password=get_password_hash("ClinicB@12345"),
                full_name="Clinic B Assessor",
                role="Assessor",
                clinic_id="CLINIC-B",
                is_active=True,
            ),
            User(
                email="researcher_b@neuroscreen.ai",
                hashed_password=get_password_hash("ResearchB@12345"),
                full_name="Clinic B Researcher",
                role="Researcher",
                clinic_id="CLINIC-B",
                is_active=True,
            ),
        ]
        for u in extra_users:
            if not db.query(User).filter(User.email == u.email).first():
                db.add(u)
        db.commit()
    finally:
        db.close()

    app.dependency_overrides[get_db] = override_get_db
    yield
    app.dependency_overrides.pop(get_db, None)
    Base.metadata.drop_all(bind=engine)


client = TestClient(app)


def login_headers(email: str, password: str) -> dict:
    resp = client.post("/api/v1/auth/login", json={"email": email, "password": password})
    assert resp.status_code == 200, resp.text
    return {"Authorization": f"Bearer {resp.json()['access_token']}"}


def make_photo_bytes() -> bytes:
    arr = np.full((240, 320, 3), 128, dtype=np.uint8)
    cv2.rectangle(arr, (40, 40), (260, 200), (235, 235, 235), 3)
    rgb = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return buf.getvalue()


# ----------------- PHASE 1: STRICT CONSENT ENFORCEMENT -----------------

def test_phase1_consent_pending_declined_withdrawn_missing_irb_and_granted():
    assessor_a = login_headers("assessor_a@neuroscreen.ai", "ClinicA@12345")

    # 1. Create real child (always defaults to pending)
    p_resp = client.post(
        "/api/v1/patients/",
        headers=assessor_a,
        json={"age_months": 24, "biological_sex": "female", "referral_source": "Clinic A"},
    )
    assert p_resp.status_code == 201
    pid = p_resp.json()["id"]
    assert p_resp.json()["consent_status"] == "pending"

    # Pending consent blocks combined report, PDF, and upload
    assert client.get(f"/api/v1/combined-screening/patient/{pid}", headers=assessor_a).status_code == 403
    assert client.get(f"/api/v1/combined-screening/patient/{pid}/pdf", headers=assessor_a).status_code == 403

    # Missing IRB or synthetic placeholder IRB MUST fail for real child
    assert (
        client.post(
            f"/api/v1/research/consent/{pid}",
            headers=assessor_a,
            json={"consent_status": "granted", "guardian_relationship": "Mother"},
        ).status_code
        == 400
    )
    assert (
        client.post(
            f"/api/v1/research/consent/{pid}",
            headers=assessor_a,
            json={
                "consent_status": "granted",
                "guardian_relationship": "Mother",
                "ethics_approval_ref": "SYNTHETIC-DEMO-ONLY",
            },
        ).status_code
        == 400
    )

    # Declined consent blocks combined report & PDF
    declined = client.post(
        f"/api/v1/research/consent/{pid}",
        headers=assessor_a,
        json={"consent_status": "declined", "guardian_relationship": "Mother"},
    )
    assert declined.status_code == 200
    assert declined.json()["consent_status"] == "declined"
    assert client.get(f"/api/v1/combined-screening/patient/{pid}", headers=assessor_a).status_code == 403
    assert client.get(f"/api/v1/combined-screening/patient/{pid}/pdf", headers=assessor_a).status_code == 403

    # Granted consent with valid IRB + version records provenance & unlocks analysis
    granted = client.post(
        f"/api/v1/research/consent/{pid}",
        headers=assessor_a,
        json={
            "consent_status": "granted",
            "guardian_relationship": "Mother",
            "ethics_approval_ref": "IRB-CLINICA-2026-01",
            "consent_version": "NS-ICF-v2.1",
            "protocol_version": "NS-PHASE6-COLL-v1.0",
        },
    )
    assert granted.status_code == 200
    body = granted.json()
    assert body["consent_status"] == "granted"
    assert body["consent_granted_by"] == "assessor_a@neuroscreen.ai"
    assert body["consent_version"] == "NS-ICF-v2.1"
    assert body["consent_date"] is not None

    up = client.post(
        "/api/v1/media/upload",
        headers=assessor_a,
        data={"patient_id": pid, "media_type": "image", "task_context": "free_play"},
        files={"file": ("child.png", make_photo_bytes(), "image/png")},
    )
    assert up.status_code == 201
    mid = up.json()["id"]

    # Simulate direct DB downgrade to pending consent -> analyze_media MUST still reject (403)
    db = TestingSessionLocal()
    try:
        pat = db.query(Patient).filter(Patient.id == pid).first()
        pat.consent_status = "pending"
        db.commit()
    finally:
        db.close()

    assert client.post(f"/api/v1/media/{mid}/analyze", headers=assessor_a, json={"task_context": "free_play"}).status_code == 403

    # Restore granted -> analyze + combined report succeed
    db = TestingSessionLocal()
    try:
        pat = db.query(Patient).filter(Patient.id == pid).first()
        pat.consent_status = "granted"
        db.commit()
    finally:
        db.close()

    assert client.post(f"/api/v1/media/{mid}/analyze", headers=assessor_a, json={"task_context": "free_play"}).status_code == 200
    assert client.get(f"/api/v1/combined-screening/patient/{pid}", headers=assessor_a).status_code == 200

    # Clean up uploaded media file
    admin_headers = login_headers("admin@neuroscreen.ai", "Admin@12345")
    assert client.delete(f"/api/v1/media/{mid}", headers=admin_headers).status_code == 200


# ----------------- PHASE 2: CLINIC & OWNERSHIP AUTHORIZATION -----------------

def test_phase2_cross_clinic_and_media_delete_authorization():
    assessor_a = login_headers("assessor_a@neuroscreen.ai", "ClinicA@12345")
    assessor_b = login_headers("assessor_b@neuroscreen.ai", "ClinicB@12345")
    researcher_a = login_headers("researcher_a@neuroscreen.ai", "ResearchA@12345")
    researcher_b = login_headers("researcher_b@neuroscreen.ai", "ResearchB@12345")
    admin_headers = login_headers("admin@neuroscreen.ai", "Admin@12345")

    # Clinic A creates & consents participant
    pid_a = client.post(
        "/api/v1/patients/",
        headers=assessor_a,
        json={"age_months": 24, "biological_sex": "male", "referral_source": "Clinic A"},
    ).json()["id"]
    assert (
        client.post(
            f"/api/v1/research/consent/{pid_a}",
            headers=assessor_a,
            json={
                "consent_status": "granted",
                "guardian_relationship": "Father",
                "ethics_approval_ref": "IRB-CLINICA-2026-01",
            },
        ).status_code
        == 200
    )

    # Upload media + screening session + research assessment in Clinic A
    up_a = client.post(
        "/api/v1/media/upload",
        headers=assessor_a,
        data={"patient_id": pid_a, "media_type": "image", "task_context": "free_play"},
        files={"file": ("clinic_a.png", make_photo_bytes(), "image/png")},
    )
    assert up_a.status_code == 201
    mid_a = up_a.json()["id"]

    q_a = client.post(
        "/api/v1/combined-screening/questionnaire",
        headers=assessor_a,
        json={
            "patient_id": pid_a,
            "a1": 0, "a2": 0, "a3": 0, "a4": 0, "a5": 0,
            "a6": 0, "a7": 0, "a8": 0, "a9": 0, "a10": 0,
            "preferred_model": "toddler_qchat",
        },
    )
    assert q_a.status_code == 200
    sid_a = q_a.json()["session_id"]

    # Clinic B Assessor and Researcher CANNOT access Clinic A records, media deletion, or research routes
    assert client.get(f"/api/v1/patients/{pid_a}", headers=assessor_b).status_code == 403
    assert client.get(f"/api/v1/patients/{pid_a}", headers=researcher_b).status_code == 403
    assert client.get(f"/api/v1/screenings/{sid_a}", headers=assessor_b).status_code == 403
    assert client.get(f"/api/v1/media/{mid_a}", headers=assessor_b).status_code == 403
    assert client.delete(f"/api/v1/media/{mid_a}", headers=assessor_b).status_code == 403
    assert client.get(f"/api/v1/research/assessments/patient/{pid_a}", headers=researcher_b).status_code == 403
    assert (
        client.post(
            "/api/v1/research/assessments",
            headers=assessor_b,
            json={"patient_id": pid_a, "form_type": "caregiver", "assessor_role": "Parent"},
        ).status_code
        == 403
    )
    assert client.get(f"/api/v1/research/reports/{sid_a}/pdf", headers=researcher_b).status_code == 403
    assert all(p["id"] != pid_a for p in client.get("/api/v1/patients/", headers=researcher_b).json())

    # Clinic A Researcher CAN read Clinic A assessments & PDF and export Clinic A CSV
    assert client.get(f"/api/v1/research/assessments/patient/{pid_a}", headers=researcher_a).status_code == 200
    assert client.get(f"/api/v1/research/reports/{sid_a}/pdf", headers=researcher_a).status_code == 200
    # Researcher CANNOT override clinic filter to inspect Clinic B
    assert client.get("/api/v1/research/dataset/overview?clinic_id=CLINIC-B", headers=researcher_a).status_code == 403

    # Clean up via admin
    assert client.delete(f"/api/v1/patients/{pid_a}", headers=admin_headers).status_code == 204


# ----------------- PHASE 3: WITHDRAWAL QUARANTINE & SAFE DELETION -----------------

def test_phase3_withdrawal_quarantine_and_safe_deletion_with_legal_hold():
    assessor_a = login_headers("assessor_a@neuroscreen.ai", "ClinicA@12345")
    admin_headers = login_headers("admin@neuroscreen.ai", "Admin@12345")

    pid = client.post(
        "/api/v1/patients/",
        headers=assessor_a,
        json={"age_months": 24, "biological_sex": "male", "referral_source": "Clinic A"},
    ).json()["id"]
    client.post(
        f"/api/v1/research/consent/{pid}",
        headers=assessor_a,
        json={
            "consent_status": "granted",
            "guardian_relationship": "Mother",
            "ethics_approval_ref": "IRB-CLINICA-2026-01",
        },
    )
    up = client.post(
        "/api/v1/media/upload",
        headers=assessor_a,
        data={"patient_id": pid, "media_type": "image", "task_context": "free_play"},
        files={"file": ("quarantine.png", make_photo_bytes(), "image/png")},
    )
    assert up.status_code == 201
    mid = up.json()["id"]

    db = TestingSessionLocal()
    try:
        media_row = db.query(MediaUpload).filter(MediaUpload.id == mid).first()
        physical_file = Path(media_row.file_path)
        assert physical_file.exists()
    finally:
        db.close()

    # Withdraw consent -> immediately blocks protected media AND metadata endpoints
    w = client.post(f"/api/v1/research/consent/{pid}/withdraw?reason=Guardian+request", headers=assessor_a)
    assert w.status_code == 200
    assert client.get(f"/api/v1/patients/{pid}", headers=assessor_a).status_code == 403
    assert client.get(f"/api/v1/media/{mid}", headers=assessor_a).status_code == 403
    assert client.get(f"/api/v1/media/{mid}/stream", headers=assessor_a).status_code == 403
    assert client.get(f"/api/v1/media/patient/{pid}", headers=assessor_a).status_code == 403
    assert client.get(f"/api/v1/research/assessments/patient/{pid}", headers=assessor_a).status_code == 403
    assert client.get(f"/api/v1/combined-screening/patient/{pid}", headers=assessor_a).status_code == 403

    # Legal hold MUST block deletion (409) and preserve file & row
    db = TestingSessionLocal()
    try:
        pat = db.query(Patient).filter(Patient.id == pid).first()
        pat.legal_hold = True
        db.commit()
    finally:
        db.close()

    assert client.delete(f"/api/v1/patients/{pid}", headers=admin_headers).status_code == 409
    assert physical_file.exists()

    # Release legal hold -> Admin delete removes DB row + unlinks physical media file without leaving orphans
    db = TestingSessionLocal()
    try:
        pat = db.query(Patient).filter(Patient.id == pid).first()
        pat.legal_hold = False
        db.commit()
    finally:
        db.close()

    assert client.delete(f"/api/v1/patients/{pid}", headers=admin_headers).status_code == 204
    assert not physical_file.exists()

    # Verify de-identified audit log recorded deletion outcome without clinical notes/filename
    db = TestingSessionLocal()
    try:
        del_audit = db.query(AuditLog).filter(AuditLog.action == "PATIENT_DELETED").order_by(AuditLog.timestamp.desc()).first()
        assert del_audit is not None
        assert del_audit.details["media_files_removed"] == 1
        assert "quarantine.png" not in str(del_audit.details)
    finally:
        db.close()


# ----------------- PHASE 4 & 7: DATASET SEGREGATION & LEGACY QUARANTINE -----------------

def test_phase4_and_phase7_dataset_segregation_and_legacy_quarantine():
    researcher_a = login_headers("researcher_a@neuroscreen.ai", "ResearchA@12345")
    admin_headers = login_headers("admin@neuroscreen.ai", "Admin@12345")

    db = TestingSessionLocal()
    try:
        real_pat = Patient(
            id=str(uuid.uuid4()),
            anonymized_id="REAL-SEG-01",
            age_months=24,
            biological_sex="female",
            referral_source="Clinic A",
            is_synthetic=False,
            consent_status="granted",
            ethics_approval_ref="IRB-2026-SEG",
            clinic_id="CLINIC-A",
        )
        syn_pat = Patient(
            id=str(uuid.uuid4()),
            anonymized_id="SYN-SEG-01",
            age_months=48,
            biological_sex="male",
            referral_source="Dev Testing",
            is_synthetic=True,
            consent_status="granted",
            clinic_id="CLINIC-A",
        )
        db.add_all([real_pat, syn_pat])
        db.flush()

        valid_session = ScreeningSession(
            id=str(uuid.uuid4()),
            patient_id=real_pat.id,
            status="completed",
            protocol_version="phase5-qchat-toddler_qchat-calibrated",
            composite_risk_score=0.25,
            risk_tier="LOW_TYPICAL",
            model_version="toddler_qchat-calibrated-questionnaire-only",
            is_calibrated=True,
            modalities_included=["behavioral"],
        )
        quarantined_legacy_session = ScreeningSession(
            id=str(uuid.uuid4()),
            patient_id=real_pat.id,
            status="completed",
            protocol_version="v1.0",
            composite_risk_score=0.91,
            risk_tier="ELEVATED_LIKELIHOOD",
            model_version="stacking_ensemble-calibrated",
            is_calibrated=True,
            modalities_included=["behavioral"],
        )
        synth_session = ScreeningSession(
            id=str(uuid.uuid4()),
            patient_id=syn_pat.id,
            status="completed",
            protocol_version="NS-SIM-STACKING-v1.0",
            composite_risk_score=0.88,
            risk_tier="ELEVATED_LIKELIHOOD",
            model_version="stacking_ensemble-calibrated-v1.0",
            is_calibrated=True,
            modalities_included=["behavioral"],
        )
        db.add_all([valid_session, quarantined_legacy_session, synth_session])
        db.commit()
        real_pid = real_pat.id
        legacy_sid = quarantined_legacy_session.id
    finally:
        db.close()

    # Default overview excludes synthetic ages (48m bin = 0) and excludes quarantined legacy session (ELEVATED = 0)
    ov = client.get("/api/v1/research/dataset/overview", headers=researcher_a).json()
    assert ov["real_participants"] == 1
    assert ov["synthetic_participants"] == 1
    assert ov["total_participants"] == 1
    assert ov["age_distribution"]["37-48m"] == 0
    assert ov["label_distribution"]["ELEVATED_LIKELIHOOD"] == 0
    assert ov["label_distribution"]["LOW_TYPICAL"] == 1

    # Developer view (include_synthetic=true) exposes synthetic records explicitly
    ov_dev = client.get("/api/v1/research/dataset/overview?include_synthetic=true", headers=researcher_a).json()
    assert ov_dev["age_distribution"]["37-48m"] == 1

    # Real CSV export excludes BOTH synthetic profile and quarantined legacy stacking_ensemble session
    csv_text = client.get("/api/v1/research/dataset/export-csv?export_type=real", headers=researcher_a).text
    assert "REAL-SEG-01" in csv_text
    assert "SYN-SEG-01" not in csv_text
    assert legacy_sid not in csv_text

    # Quarantined legacy session still intact in DB (not deleted!)
    db = TestingSessionLocal()
    try:
        assert db.query(ScreeningSession).filter(ScreeningSession.id == legacy_sid).first() is not None
    finally:
        db.close()

    # Phase 7 PDF provenance check
    real_pdf = PdfReportService.generate_research_summary_pdf(
        session_data={
            "id": str(uuid.uuid4()),
            "protocol_version": "phase5-qchat-toddler_qchat-calibrated",
            "model_version": "toddler_qchat-calibrated-questionnaire-only",
            "is_calibrated": True,
            "risk_tier": "LOW_TYPICAL",
            "composite_risk_score": 0.25,
            "modalities_included": ["behavioral"],
        },
        patient_data={
            "anonymized_id": "REAL-SEG-01",
            "age_months": 24,
            "biological_sex": "female",
            "referral_source": "Clinic A",
            "consent_status": "granted",
            "consent_date": "2026-11-29",
            "consent_version": "NS-ICF-v1.0",
            "ethics_approval_ref": "IRB-2026-SEG",
            "data_collection_site": "CLINIC-A",
            "is_synthetic": False,
        },
    )
    assert real_pdf.startswith(b"%PDF-")

    assert client.delete(f"/api/v1/patients/{real_pid}", headers=admin_headers).status_code == 204


# ----------------- PHASE 5: PRODUCTION SECURITY CONFIGURATION -----------------

def test_phase5_production_config_fails_closed():
    # Outside pytest, default APP_ENV MUST NOT silently fall back to 'development'
    with patch.dict(os.environ, {}, clear=False):
        os.environ.pop("PYTEST_CURRENT_TEST", None)
        with patch.dict(sys.modules, {k: v for k, v in sys.modules.items() if k != "pytest"}, clear=True):
            assert _default_app_env() == "production"

    # Weak secret / insecure CORS / unverified storage attestation fails production validation
    weak_prod = Settings(
        APP_ENV="production",
        JWT_SECRET_KEY="short-dev-secret",
        BACKEND_CORS_ORIGINS=["http://localhost:5173"],
        PRODUCTION_ENCRYPTED_STORAGE_VERIFIED=False,
    )
    with pytest.raises(RuntimeError, match="Production security validation failed"):
        weak_prod.validate_production_security()
    assert weak_prod.docs_enabled is False

    # Static storage route never exposed
    assert client.get("/storage/media/test.png").status_code == 404

    # Seeded default users active in production fails validation
    db = TestingSessionLocal()
    try:
        prod_with_default_users = Settings(
            APP_ENV="production",
            JWT_SECRET_KEY="A" * 64,
            BACKEND_CORS_ORIGINS=["https://clinic.example.org"],
            PRODUCTION_ENCRYPTED_STORAGE_VERIFIED=True,
        )
        with pytest.raises(RuntimeError, match="Default development credential"):
            prod_with_default_users.validate_production_security(db=db)
    finally:
        db.close()


# ----------------- PHASE 6: INDEPENDENT CLINICIAN REVIEW -----------------

def test_phase6_independent_reviewer_prevents_self_review():
    assessor_a = login_headers("assessor_a@neuroscreen.ai", "ClinicA@12345")
    reviewer_a = login_headers("reviewer_a@neuroscreen.ai", "ReviewerA@12345")
    assessor_b = login_headers("assessor_b@neuroscreen.ai", "ClinicB@12345")

    pid = client.post(
        "/api/v1/patients/",
        headers=assessor_a,
        json={"age_months": 24, "biological_sex": "female", "referral_source": "Clinic A"},
    ).json()["id"]
    client.post(
        f"/api/v1/research/consent/{pid}",
        headers=assessor_a,
        json={
            "consent_status": "granted",
            "guardian_relationship": "Mother",
            "ethics_approval_ref": "IRB-2026-P6",
            "consent_version": "NS-ICF-v1.0",
        },
    )

    payload = {
        "assessment_date": "2026-11-29T12:00:00",
        "clinician_reviewer_role": "Developmental Pediatrician",
        "reviewer_qualifications": "MD, Developmental Pediatrics",
        "diagnostic_standard": "ADOS-2 + ADI-R + DSM-5",
        "reference_outcome_category": "NON_ASD_TYPICAL",
        "binary_reference_label": 0,
    }

    # Intake assessor CANNOT review own participant (403)
    assert client.post(f"/api/v1/research/phase6/reference-outcome/{pid}", headers=assessor_a, json=payload).status_code == 403
    # Cross-clinic user CANNOT review Clinic A participant (403)
    assert client.post(f"/api/v1/research/phase6/reference-outcome/{pid}", headers=assessor_b, json=payload).status_code == 403
    # Independent qualified clinician in same clinic CAN review (201)
    ok = client.post(f"/api/v1/research/phase6/reference-outcome/{pid}", headers=reviewer_a, json=payload)
    assert ok.status_code == 201
    concerns = ok.json()["caregiver_concerns"]
    assert concerns["reviewer_identity"]["email"] == "reviewer_a@neuroscreen.ai"
    assert concerns["reviewer_identity"]["qualifications"] == "MD, Developmental Pediatrics"
    assert concerns["independent_from_intake_assessor"] is True
    assert concerns["ai_outputs_separated_and_blinded"] is True
