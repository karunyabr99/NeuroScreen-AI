import sys
import tempfile
import uuid
from pathlib import Path

import cv2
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
from app.models.patient import Patient
from app.services.auth_service import AuthService
from ml_engine.vision.video_input import VideoInputProcessor
from ml_engine.vision.video_analyzer import VideoBehavioralAnalyzer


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


@pytest.fixture
def isolated_db():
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


def _generate_opencv_video(
    path: Path,
    fourcc_code: str,
    fps: float = 10.0,
    num_frames: int = 35,
    width: int = 320,
    height: int = 240,
    brightness: int = 128,
    sharp_pattern: bool = True,
    blur_kernel: int = 0,
) -> bool:
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*fourcc_code),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        writer.release()
        return False

    for i in range(num_frames):
        frame = np.full((height, width, 3), brightness, dtype=np.uint8)
        if sharp_pattern:
            # High-contrast checkerboard/moving box for measurable Laplacian sharpness
            x0 = 20 + (i * 4) % max(10, width - 90)
            cv2.rectangle(frame, (x0, 40), (x0 + 60, 140), (240, 240, 240), -1)
            cv2.rectangle(frame, (x0 + 10, 50), (x0 + 50, 130), (20, 20, 20), 2)
            cv2.line(frame, (0, height // 2), (width, height // 2), (255, 255, 255), 2)
        if blur_kernel >= 3:
            k = blur_kernel if blur_kernel % 2 == 1 else blur_kernel + 1
            frame = cv2.GaussianBlur(frame, (k, k), 0)
        writer.write(frame)

    writer.release()
    return path.exists() and path.stat().st_size >= 1024


@pytest.mark.parametrize(
    "ext,fourcc",
    [
        (".mp4", "mp4v"),
        (".mov", "mp4v"),
        (".avi", "MJPG"),
        (".mkv", "mp4v"),
    ],
)
def test_supported_video_containers_validation_and_extraction(ext: str, fourcc: str):
    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as f:
        video_path = Path(f.name)

    try:
        created = _generate_opencv_video(video_path, fourcc, fps=10.0, num_frames=40)
        assert created, f"Failed to generate test video for {ext}"

        val = VideoInputProcessor.validate_video(video_path)
        assert val["is_valid"] is True
        assert val["status"] == "validated"
        assert val["file_info"]["format"] == ext
        assert val["video_metadata"]["width"] == 320
        assert val["video_metadata"]["height"] == 240
        assert val["video_metadata"]["resolution"] == "320x240"
        assert val["video_metadata"]["fps"] == pytest.approx(10.0, abs=0.5)
        assert val["video_metadata"]["readable_frame_count"] == 40
        assert val["video_metadata"]["duration_seconds"] == pytest.approx(4.0, abs=0.3)

        ext_res = VideoInputProcessor.extract_frames(video_path, sample_fps=5.0, max_frames=50)
        assert ext_res["is_valid"] is True
        # 40 frames at 10 fps sampled at 5 fps -> every 2nd frame = 20 sampled, 20 skipped
        assert ext_res["frame_tracking"]["readable_frame_count"] == 40
        assert ext_res["frame_tracking"]["sampled_frame_count"] == 20
        assert ext_res["frame_tracking"]["skipped_frame_count"] == 20
        assert ext_res["frame_tracking"]["corrupted_frame_count"] == 0
        assert len(ext_res["frames"]) == 20
        assert len(ext_res["grayscale_frames"]) == 20
        assert len(ext_res["timestamps_sec"]) == 20
    finally:
        if video_path.exists():
            video_path.unlink()


def test_webm_codec_handling_where_supported():
    with tempfile.NamedTemporaryFile(suffix=".webm", delete=False) as f:
        video_path = Path(f.name)

    try:
        created = _generate_opencv_video(video_path, "VP80", fps=10.0, num_frames=35)
        if not created:
            pytest.skip("OpenCV VP80 WebM encoder not supported in this environment.")

        cap = cv2.VideoCapture(str(video_path))
        can_open = cap.isOpened()
        cap.release()

        val = VideoInputProcessor.validate_video(video_path)
        if can_open:
            assert val["is_valid"] is True
            assert val["video_metadata"]["readable_frame_count"] > 0
        else:
            assert val["is_valid"] is False
    finally:
        if video_path.exists():
            video_path.unlink()


def test_rejects_too_short_and_too_long_videos():
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
        short_path = Path(f.name)

    try:
        # 1.5 seconds @ 10 fps = 15 frames (< 3.0s minimum)
        assert _generate_opencv_video(short_path, "mp4v", fps=10.0, num_frames=15)
        short_val = VideoInputProcessor.validate_video(short_path)
        assert short_val["is_valid"] is False
        assert short_val["status"] == "rejected_too_short"
        assert short_val["error_code"] == "VIDEO_DURATION_TOO_SHORT"
        assert short_val["quality_metrics"] is None

        # Reject via VideoBehavioralAnalyzer with zero synthetic metrics
        short_analysis = VideoBehavioralAnalyzer.analyze_video(short_path)
        assert short_analysis["status"] == "failed"
        assert short_analysis["data_quality_score"] == 0.0
        assert "movement_and_pose" not in short_analysis

        # Test max_duration_sec limit enforcement (4.0s clip against 3.5s limit)
        assert _generate_opencv_video(short_path, "mp4v", fps=10.0, num_frames=40)
        long_val = VideoInputProcessor.validate_video(
            short_path, min_duration_sec=1.0, max_duration_sec=3.5
        )
        assert long_val["is_valid"] is False
        assert long_val["status"] == "rejected_too_long"
        assert long_val["error_code"] == "VIDEO_DURATION_TOO_LONG"
    finally:
        if short_path.exists():
            short_path.unlink()


def test_rejects_file_exceeding_size_limit_and_unsupported_extension():
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
        mp4_path = Path(f.name)
    with tempfile.NamedTemporaryFile(suffix=".exe", delete=False) as f:
        bad_ext_path = Path(f.name)

    try:
        assert _generate_opencv_video(mp4_path, "mp4v", fps=10.0, num_frames=35)
        size_val = VideoInputProcessor.validate_video(mp4_path, max_file_size_bytes=1024)
        assert size_val["is_valid"] is False
        assert size_val["status"] == "rejected_file_too_large"
        assert size_val["error_code"] == "FILE_TOO_LARGE"

        bad_ext_path.write_bytes(b"0" * 2048)
        ext_val = VideoInputProcessor.validate_video(bad_ext_path)
        assert ext_val["is_valid"] is False
        assert ext_val["status"] == "rejected_unsupported_format"
    finally:
        for p in (mp4_path, bad_ext_path):
            if p.exists():
                p.unlink()


def test_rejects_corrupted_unreadable_and_truncated_videos_without_synthetic_output():
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
        corrupt_path = Path(f.name)
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
        empty_path = Path(f.name)

    try:
        corrupt_path.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\xff" * 4096)
        empty_path.write_bytes(b"\x00" * 100)

        for p in (corrupt_path, empty_path, Path("/nonexistent_video_file_12345.mp4")):
            val = VideoInputProcessor.validate_video(p)
            assert val["is_valid"] is False
            assert val["quality_metrics"] is None

            ext = VideoInputProcessor.extract_frames(p)
            assert ext["is_valid"] is False
            assert ext["frames"] == []
            assert ext["grayscale_frames"] == []

            analysis = VideoBehavioralAnalyzer.analyze_video(p)
            assert analysis["status"] == "failed"
            assert analysis["data_quality_score"] == 0.0
            assert "movement_and_pose" not in analysis
            assert "repetitive_movements" not in analysis
            assert analysis["ethical_safeguards"]["facial_autism_inference_attempted"] is False
    finally:
        for p in (corrupt_path, empty_path):
            if p.exists():
                p.unlink()


def test_brightness_and_laplacian_sharpness_measurements():
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
        dark_blur_path = Path(f.name)
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
        sharp_balanced_path = Path(f.name)

    try:
        # Dark, heavily blurred video
        assert _generate_opencv_video(
            dark_blur_path,
            "mp4v",
            fps=10.0,
            num_frames=35,
            brightness=20,
            sharp_pattern=False,
            blur_kernel=15,
        )
        # Balanced, sharp high-contrast video
        assert _generate_opencv_video(
            sharp_balanced_path,
            "mp4v",
            fps=10.0,
            num_frames=35,
            brightness=125,
            sharp_pattern=True,
            blur_kernel=0,
        )

        dark_res = VideoInputProcessor.extract_frames(dark_blur_path, sample_fps=5.0)
        sharp_res = VideoInputProcessor.extract_frames(sharp_balanced_path, sample_fps=5.0)

        assert dark_res["is_valid"] is True
        assert sharp_res["is_valid"] is True

        dq = dark_res["quality_metrics"]
        sq = sharp_res["quality_metrics"]

        assert dq["mean_brightness"] < 40.0
        assert dq["lighting_status"] == "underexposed"
        assert dq["mean_laplacian_sharpness"] < 10.0
        assert dq["sharpness_status"] == "blurred"

        assert 90.0 <= sq["mean_brightness"] <= 160.0
        assert sq["lighting_status"] == "balanced"
        assert sq["mean_laplacian_sharpness"] > dq["mean_laplacian_sharpness"]
        assert sq["sharpness_status"] in ("adequate", "sharp")
        assert sq["data_quality_score"] > dq["data_quality_score"]
    finally:
        for p in (dark_blur_path, sharp_balanced_path):
            if p.exists():
                p.unlink()


def test_tracks_corrupted_and_skipped_frames_on_truncated_stream():
    with tempfile.NamedTemporaryFile(suffix=".avi", delete=False) as f:
        avi_path = Path(f.name)

    try:
        assert _generate_opencv_video(avi_path, "MJPG", fps=10.0, num_frames=45)
        raw = avi_path.read_bytes()
        # Truncate last 20% of AVI MJPG stream so trailing expected frames cannot be decoded
        avi_path.write_bytes(raw[: int(len(raw) * 0.8)])

        res = VideoInputProcessor.extract_frames(avi_path, sample_fps=5.0)
        assert res["is_valid"] is True
        ft = res["frame_tracking"]
        assert ft["readable_frame_count"] < 45
        assert ft["corrupted_frame_count"] > 0
        assert ft["skipped_frame_count"] > 0
        assert ft["sampled_frame_count"] > 0
        assert res["quality_metrics"]["media_quality_status"] == "degraded_corrupted_frames"
        assert any("expected frames could not be decoded" in w for w in res["warnings"])
    finally:
        if avi_path.exists():
            avi_path.unlink()


def test_api_upload_validates_opencv_metadata_and_rejects_corrupted_or_short_video(isolated_db):
    client = TestClient(app)
    login_resp = client.post(
        "/api/v1/auth/login",
        json={"email": "assessor@neuroscreen.ai", "password": "Assessor@12345"},
    )
    assert login_resp.status_code == 200
    headers = {"Authorization": f"Bearer {login_resp.json()['access_token']}"}

    db = TestingSessionLocal()
    patient = Patient(
        id=str(uuid.uuid4()),
        anonymized_id=f"NS-CV-{uuid.uuid4().hex[:6].upper()}",
        age_months=24,
        biological_sex="Male",
        referral_source="Clinic",
        clinical_notes="Phase 1 CV test",
        guardian_relationship="Parent",
        consent_status="granted",
        protocol_version="v2.1",
        ethics_approval_ref="IRB-NS-2026-088",
        assessor_id="ASSESSOR-01",
        is_synthetic=False,
    )
    db.add(patient)
    db.commit()
    patient_id = patient.id
    db.close()

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
        valid_path = Path(f.name)
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
        short_path = Path(f.name)

    try:
        assert _generate_opencv_video(valid_path, "mp4v", fps=10.0, num_frames=35)
        assert _generate_opencv_video(short_path, "mp4v", fps=10.0, num_frames=12)

        # 1. Valid 3.5s OpenCV video upload succeeds and stores OpenCV metadata
        up_ok = client.post(
            "/api/v1/media/upload",
            headers=headers,
            data={
                "patient_id": patient_id,
                "media_type": "video",
                "task_context": "structured_joint_attention",
                "media_training_authorized": "false",
            },
            files={"file": ("valid_session.mp4", valid_path.read_bytes(), "video/mp4")},
        )
        assert up_ok.status_code == 201
        body = up_ok.json()
        assert body["duration_seconds"] == pytest.approx(3.5, abs=0.3)
        assert body["resolution_width"] == 320
        assert body["resolution_height"] == 240
        assert body["fps"] == pytest.approx(10.0, abs=0.5)

        # 2. Too-short video (< 3.0s) rejected with 400
        up_short = client.post(
            "/api/v1/media/upload",
            headers=headers,
            data={"patient_id": patient_id, "media_type": "video"},
            files={"file": ("too_short.mp4", short_path.read_bytes(), "video/mp4")},
        )
        assert up_short.status_code == 400
        assert "below the minimum" in up_short.json()["detail"].lower()

        # 3. Corrupted bytes rejected with 400
        up_corrupt = client.post(
            "/api/v1/media/upload",
            headers=headers,
            data={"patient_id": patient_id, "media_type": "video"},
            files={"file": ("corrupt.mp4", b"\x00\x00\x00\x18ftypmp42" + b"\xff" * 4096, "video/mp4")},
        )
        assert up_corrupt.status_code == 400
    finally:
        for p in (valid_path, short_path):
            if p.exists():
                p.unlink()
