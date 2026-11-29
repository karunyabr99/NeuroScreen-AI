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
    token = resp.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def create_patient(consent_status: str = "granted", age_months: int = 24) -> str:
    db = TestingSessionLocal()
    p = Patient(
        id=str(uuid.uuid4()),
        anonymized_id=f"NS-CV-{uuid.uuid4().hex[:6].upper()}",
        age_months=age_months,
        biological_sex="Female",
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


def make_photo_bytes(fmt: str = "PNG", width: int = 320, height: int = 240) -> bytes:
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    arr[:, :] = (90, 130, 175)
    # Draw crisp geometric shapes for non-zero Laplacian sharpness
    cv2.circle(arr, (width // 2, height // 3), 38, (230, 210, 190), -1)
    cv2.rectangle(arr, (40, height // 2), (width - 40, height - 30), (200, 200, 200), 3)
    rgb = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(rgb)
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def make_mp4_bytes(frames: int = 40, fps: float = 10.0) -> bytes:
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
        temp_path = Path(f.name)
    try:
        writer = cv2.VideoWriter(
            str(temp_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (320, 240),
        )
        assert writer.isOpened()
        for i in range(frames):
            frame = np.full((240, 320, 3), 115, dtype=np.uint8)
            cv2.circle(frame, (40 + i * 5, 110), 22, (240, 230, 220), -1)
            cv2.rectangle(frame, (20, 180), (140, 225), (40, 40, 40), 2)
            writer.write(frame)
        writer.release()
        return temp_path.read_bytes()
    finally:
        if temp_path.exists():
            temp_path.unlink()


def test_photo_upload_opencv_analysis_and_pdf():
    headers = get_auth_headers("Assessor")
    patient_id = create_patient(consent_status="granted", age_months=9)

    for ext, fmt, mime in [
        ("jpg", "JPEG", "image/jpeg"),
        ("png", "PNG", "image/png"),
        ("webp", "WEBP", "image/webp"),
    ]:
        img_bytes = make_photo_bytes(fmt=fmt)
        up = client.post(
            "/api/v1/media/upload",
            headers=headers,
            data={
                "patient_id": patient_id,
                "media_type": "image",
                "task_context": "structured_tabletop_assessment",
            },
            files={"file": (f"sample.{ext}", img_bytes, mime)},
        )
        assert up.status_code == 201, up.text
        media = up.json()
        assert media["resolution_width"] == 320
        assert media["resolution_height"] == 240

        an = client.post(
            f"/api/v1/media/{media['id']}/analyze",
            headers=headers,
            json={"task_context": "structured_tabletop_assessment"},
        )
        assert an.status_code == 200, an.text
        body = an.json()
        assert body["analysis_status"] == "completed"
        iq = body["image_quality_and_context"]
        assert iq["decoder"] == "opencv_imread"
        assert "landmark_overlays" in iq
        assert "missing_observations" in iq
        assert len(iq["non_extractable_temporal_metrics"]) >= 4
        assert body["ethical_safeguards"]["facial_autism_inference_attempted"] is False
        assert body["ethical_safeguards"]["facial_emotion_recognition_used"] is False
        assert body["ethical_safeguards"]["photographic_autism_classification_performed"] is False

        # PDF export should return valid PDF bytes even for photo + <12m participant
        pdf_resp = client.get(f"/api/v1/media/{media['id']}/pdf", headers=headers)
        assert pdf_resp.status_code == 200
        assert pdf_resp.headers["content-type"] == "application/pdf"
        assert pdf_resp.content.startswith(b"%PDF")


def test_corrupted_and_undersized_photo_rejected():
    headers = get_auth_headers("Assessor")
    patient_id = create_patient(consent_status="granted")

    corrupt_resp = client.post(
        "/api/v1/media/upload",
        headers=headers,
        data={"patient_id": patient_id, "media_type": "image", "task_context": "free_play"},
        files={"file": ("corrupt.jpg", b"not-a-valid-jpeg-payload-" * 20, "image/jpeg")},
    )
    assert corrupt_resp.status_code == 400
    assert "opencv" in corrupt_resp.json()["detail"].lower()

    small_bytes = make_photo_bytes(fmt="PNG", width=64, height=64)
    small_resp = client.post(
        "/api/v1/media/upload",
        headers=headers,
        data={"patient_id": patient_id, "media_type": "image", "task_context": "free_play"},
        files={"file": ("tiny.png", small_bytes, "image/png")},
    )
    assert small_resp.status_code == 400
    assert "minimum acceptable" in small_resp.json()["detail"].lower()


def test_video_pipeline_persistence_and_pdf_download():
    headers = get_auth_headers("Assessor")
    patient_id = create_patient(consent_status="granted", age_months=22)
    mp4_bytes = make_mp4_bytes(frames=40, fps=10.0)

    up = client.post(
        "/api/v1/media/upload",
        headers=headers,
        data={
            "patient_id": patient_id,
            "media_type": "video",
            "task_context": "structured_joint_attention",
        },
        files={"file": ("observation_clip.mp4", mp4_bytes, "video/mp4")},
    )
    assert up.status_code == 201, up.text
    media = up.json()
    media_id = media["id"]
    assert media["duration_seconds"] == pytest.approx(4.0, abs=0.3)

    an = client.post(
        f"/api/v1/media/{media_id}/analyze",
        headers=headers,
        json={"task_context": "structured_joint_attention"},
    )
    assert an.status_code == 200, an.text
    analysis = an.json()
    assert analysis["analysis_status"] == "completed"
    iq = analysis["image_quality_and_context"]
    assert "temporal_features" in iq
    assert "unified_cv_observations" in iq
    assert "feature_validity" in iq
    assert "missing_data_summary" in iq
    assert analysis["ethical_safeguards"]["autism_severity_percentage_generated"] is False

    # Re-fetch media detail to ensure full DB persistence
    detail_resp = client.get(f"/api/v1/media/{media_id}", headers=headers)
    assert detail_resp.status_code == 200
    assert detail_resp.json()["analysis"]["image_quality_and_context"]["temporal_features"]

    # Export observation PDF
    pdf_resp = client.get(f"/api/v1/media/{media_id}/pdf", headers=headers)
    assert pdf_resp.status_code == 200
    assert pdf_resp.headers["content-type"] == "application/pdf"
    assert pdf_resp.content.startswith(b"%PDF")
    assert len(pdf_resp.content) > 5000


def test_corrupted_webm_live_recording_rejected_and_consent_blocks_pdf():
    headers = get_auth_headers("Assessor")
    patient_id = create_patient(consent_status="granted")

    bad_webm = client.post(
        "/api/v1/media/upload",
        headers=headers,
        data={"patient_id": patient_id, "media_type": "video", "task_context": "free_movement"},
        files={"file": ("live_camera_capture.webm", b"invalid-webm-bytes" * 30, "video/webm")},
    )
    assert bad_webm.status_code == 400

    # Valid upload then withdraw consent -> PDF download must be blocked
    mp4_bytes = make_mp4_bytes(frames=35, fps=10.0)
    up = client.post(
        "/api/v1/media/upload",
        headers=headers,
        data={"patient_id": patient_id, "media_type": "video", "task_context": "free_movement"},
        files={"file": ("camera_session.mp4", mp4_bytes, "video/mp4")},
    )
    assert up.status_code == 201
    media_id = up.json()["id"]

    db = TestingSessionLocal()
    pat = db.query(Patient).filter(Patient.id == patient_id).first()
    pat.consent_status = "withdrawn"
    db.commit()
    db.close()

    pdf_blocked = client.get(f"/api/v1/media/{media_id}/pdf", headers=headers)
    assert pdf_blocked.status_code == 403


def test_live_camera_frame_probe_returns_overlays_and_respects_consent():
    headers = get_auth_headers("Assessor")
    pid = create_patient(consent_status="granted")
    img_bytes = make_photo_bytes(fmt="JPEG")

    probe_resp = client.post(
        "/api/v1/media/live-probe",
        headers=headers,
        data={"patient_id": pid, "task_context": "live_video_assessment"},
        files={"file": ("live_frame.jpg", img_bytes, "image/jpeg")},
    )
    assert probe_resp.status_code == 200, probe_resp.text
    body = probe_resp.json()
    assert body["status"] == "completed"
    assert "landmark_overlays" in body
    assert "quality_metrics" in body
    assert body["ethical_safeguards"]["facial_autism_inference_attempted"] is False

    # Pending consent must reject live probe
    pid_pending = create_patient(consent_status="pending")
    blocked = client.post(
        "/api/v1/media/live-probe",
        headers=headers,
        data={"patient_id": pid_pending, "task_context": "live_video_assessment"},
        files={"file": ("live_frame.jpg", img_bytes, "image/jpeg")},
    )
    assert blocked.status_code == 403
