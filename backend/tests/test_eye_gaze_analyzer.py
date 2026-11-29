import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import mediapipe as mp
import numpy as np
import pytest

root_dir = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(root_dir))

from ml_engine.vision.eye_gaze_analyzer import EyeGazeObservationAnalyzer


def _write_test_mp4(path: Path, fps: float = 10.0, num_frames: int = 35) -> None:
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (320, 240),
    )
    assert writer.isOpened()
    for _ in range(num_frames):
        writer.write(np.full((240, 320, 3), 110, dtype=np.uint8))
    writer.release()


def _make_face_landmarks(
    include_iris: bool = True,
    left_iris_offset_x: float = 0.0,
    left_iris_offset_y: float = 0.0,
    right_iris_offset_x: float = 0.0,
    right_iris_offset_y: float = 0.0,
):
    n = 478 if include_iris else 468
    pts = [
        SimpleNamespace(x=0.5, y=0.5, z=0.0, visibility=0.95, presence=0.98)
        for _ in range(n)
    ]
    # Nose & face frame
    pts[1] = SimpleNamespace(x=0.50, y=0.52, z=-0.05, visibility=0.95, presence=0.98)

    # Subject Left Eye (362 inner -> 0.54, 263 outer -> 0.64; 386 top -> 0.38, 374 bottom -> 0.42)
    pts[362] = SimpleNamespace(x=0.54, y=0.40, z=0.0, visibility=0.95, presence=0.98)
    pts[263] = SimpleNamespace(x=0.64, y=0.40, z=0.0, visibility=0.95, presence=0.98)
    pts[386] = SimpleNamespace(x=0.59, y=0.38, z=0.0, visibility=0.95, presence=0.98)
    pts[374] = SimpleNamespace(x=0.59, y=0.42, z=0.0, visibility=0.95, presence=0.98)

    # Subject Right Eye (33 outer -> 0.36, 133 inner -> 0.46; 159 top -> 0.38, 145 bottom -> 0.42)
    pts[33] = SimpleNamespace(x=0.36, y=0.40, z=0.0, visibility=0.95, presence=0.98)
    pts[133] = SimpleNamespace(x=0.46, y=0.40, z=0.0, visibility=0.95, presence=0.98)
    pts[159] = SimpleNamespace(x=0.41, y=0.38, z=0.0, visibility=0.95, presence=0.98)
    pts[145] = SimpleNamespace(x=0.41, y=0.42, z=0.0, visibility=0.95, presence=0.98)

    if include_iris:
        for idx in EyeGazeObservationAnalyzer.LEFT_IRIS:
            pts[idx] = SimpleNamespace(
                x=0.59 + left_iris_offset_x,
                y=0.40 + left_iris_offset_y,
                z=-0.01,
                visibility=0.95,
                presence=0.98,
            )
        for idx in EyeGazeObservationAnalyzer.RIGHT_IRIS:
            pts[idx] = SimpleNamespace(
                x=0.41 + right_iris_offset_x,
                y=0.40 + right_iris_offset_y,
                z=-0.01,
                visibility=0.95,
                presence=0.98,
            )

    return pts


def test_eye_gaze_empty_frames_and_timestamp_ordering():
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
        video_path = Path(f.name)

    try:
        _write_test_mp4(video_path, fps=10.0, num_frames=35)
        res = EyeGazeObservationAnalyzer.analyze_video(video_path, sample_fps=5.0, max_frames=50)

        assert res["status"] == "completed"
        assert res["pipeline_version"] == "eye-gaze-obs-v1.0"
        assert res["frame_information"]["timestamps_strictly_increasing"] is True
        assert res["eye_gaze_summary"]["face_detected_frames"] == 0
        assert res["eye_gaze_summary"]["iris_detected_frames"] == 0
        assert res["eye_gaze_summary"]["mean_horizontal_ratio"] is None
        assert res["eye_gaze_summary"]["mean_vertical_ratio"] is None
        assert res["missing_and_confidence"]["missing_face_percentage"] == 100.0
        assert res["missing_and_confidence"]["missing_iris_percentage"] == 100.0
        assert res["temporal_gaze_dynamics"]["quality_permits_estimation"] is False
        assert res["temporal_gaze_dynamics"]["fixation_like_periods"] == []
        assert res["temporal_gaze_dynamics"]["rapid_gaze_shifts"] == []

        # Ethical safeguards
        sg = res["ethical_safeguards"]
        assert sg["autism_inference_attempted"] is False
        assert sg["emotion_recognition_used"] is False
        assert sg["attention_diagnosis_performed"] is False
        assert sg["developmental_ability_inferred"] is False
        assert sg["webcam_infrared_equivalence_claimed"] is False
    finally:
        video_path.unlink(missing_ok=True)


def test_eye_gaze_tracking_failure_on_corrupted_video_never_invents_coordinates():
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
        corrupt_path = Path(f.name)
        f.write(b"\x00\x00\x00\x18ftypmp42" + b"\xff" * 4096)

    try:
        res = EyeGazeObservationAnalyzer.analyze_video(corrupt_path)
        assert res["status"] == "failed"
        assert res["per_frame"] == []
        assert res["eye_gaze_summary"]["mean_horizontal_ratio"] is None
        assert res["eye_gaze_summary"]["mean_vertical_ratio"] is None
        assert len(res["processing_errors"]) >= 1
    finally:
        corrupt_path.unlink(missing_ok=True)


def test_eye_landmarks_missing_iris_and_gaze_calculations_with_calibration():
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
        video_path = Path(f.name)

    try:
        # 4.0s video @ 10 fps = 40 frames; sampled at 5 fps = 20 frames
        _write_test_mp4(video_path, fps=10.0, num_frames=40)

        call_state = {"idx": 0}
        identity_matrix = np.eye(4, dtype=float)

        class FakeFaceDetector:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def detect_for_video(self, image, timestamp_ms):
                i = call_state["idx"]
                call_state["idx"] += 1

                # Frames 0..5: stable center gaze (fixation-like period >= 0.25s)
                if i <= 5:
                    pts = _make_face_landmarks(include_iris=True, left_iris_offset_x=0.0, right_iris_offset_x=0.0)
                    return SimpleNamespace(face_landmarks=[pts], facial_transformation_matrixes=[identity_matrix])
                # Frames 6..9: rapid shift right & down
                if i <= 9:
                    pts = _make_face_landmarks(
                        include_iris=True,
                        left_iris_offset_x=0.03,
                        left_iris_offset_y=0.01,
                        right_iris_offset_x=0.03,
                        right_iris_offset_y=0.01,
                    )
                    return SimpleNamespace(face_landmarks=[pts], facial_transformation_matrixes=[identity_matrix])
                # Frames 10..13: 468 landmarks ONLY (missing iris landmarks!)
                if i <= 13:
                    pts = _make_face_landmarks(include_iris=False)
                    return SimpleNamespace(face_landmarks=[pts], facial_transformation_matrixes=[identity_matrix])
                # Frames 14..17: stable left gaze
                if i <= 17:
                    pts = _make_face_landmarks(
                        include_iris=True,
                        left_iris_offset_x=-0.03,
                        right_iris_offset_x=-0.03,
                    )
                    return SimpleNamespace(face_landmarks=[pts], facial_transformation_matrixes=[identity_matrix])
                # Frames 18..19: face missing
                return SimpleNamespace(face_landmarks=[], facial_transformation_matrixes=[])

        # Fit optional screen calibration
        cal = EyeGazeObservationAnalyzer.fit_screen_gaze_calibration([
            {"horizontal_ratio": 0.2, "vertical_ratio": 0.2, "yaw_deg": 0.0, "pitch_deg": 0.0, "screen_x": 0.1, "screen_y": 0.1},
            {"horizontal_ratio": 0.8, "vertical_ratio": 0.2, "yaw_deg": 0.0, "pitch_deg": 0.0, "screen_x": 0.9, "screen_y": 0.1},
            {"horizontal_ratio": 0.2, "vertical_ratio": 0.8, "yaw_deg": 0.0, "pitch_deg": 0.0, "screen_x": 0.1, "screen_y": 0.9},
            {"horizontal_ratio": 0.8, "vertical_ratio": 0.8, "yaw_deg": 0.0, "pitch_deg": 0.0, "screen_x": 0.9, "screen_y": 0.9},
        ])
        assert cal["is_calibrated"] is True

        _ = mp.tasks.vision.FaceLandmarker
        with patch.object(mp.tasks.vision.FaceLandmarker, "create_from_options", return_value=FakeFaceDetector()):
            res = EyeGazeObservationAnalyzer.analyze_video(
                video_path,
                sample_fps=5.0,
                max_frames=50,
                calibration=cal,
            )

        assert res["status"] == "completed"
        assert res["frame_information"]["timestamps_strictly_increasing"] is True

        summary = res["eye_gaze_summary"]
        assert summary["frames_analyzed"] == 20
        assert summary["face_detected_frames"] == 18
        assert summary["eye_landmarks_detected_frames"] == 18
        assert summary["iris_detected_frames"] == 14

        # Check center gaze (frame 0)
        f0 = res["per_frame"][0]
        assert f0["left_eye"]["iris_centre"]["x"] == pytest.approx(0.59, abs=1e-4)
        assert f0["right_eye"]["iris_centre"]["x"] == pytest.approx(0.41, abs=1e-4)
        assert f0["binocular_horizontal_ratio"] == pytest.approx(0.5, abs=1e-3)
        assert f0["binocular_vertical_ratio"] == pytest.approx(0.5, abs=1e-3)
        assert f0["relative_gaze_direction"] == "center"
        assert f0["head_pose"]["source"] == "facial_transformation_matrix"
        assert f0["screen_gaze_estimate"] is not None

        # Check right+down shift (frame 6)
        f6 = res["per_frame"][6]
        assert f6["binocular_horizontal_ratio"] == pytest.approx(0.8, abs=1e-3)
        assert f6["binocular_vertical_ratio"] == pytest.approx(0.75, abs=1e-3)
        assert f6["relative_gaze_direction"] == "down-right"

        # Check missing iris frames (frames 10..13): eye detected, iris NOT invented
        f10 = res["per_frame"][10]
        assert f10["face_detected"] is True
        assert f10["left_eye"]["eye_detected"] is True
        assert f10["left_eye"]["iris_detected"] is False
        assert f10["left_eye"]["iris_centre"] is None
        assert f10["binocular_horizontal_ratio"] is None
        assert f10["screen_gaze_estimate"] is None

        # Check left gaze (frame 14)
        f14 = res["per_frame"][14]
        assert f14["binocular_horizontal_ratio"] == pytest.approx(0.2, abs=1e-3)
        assert f14["relative_gaze_direction"] == "left"

        # Check missing face (frame 18)
        f18 = res["per_frame"][18]
        assert f18["face_detected"] is False
        assert f18["head_pose"] is None

        # Temporal dynamics: quality permits estimation (5 fps, 70% iris coverage, >=5 transitions)
        dyn = res["temporal_gaze_dynamics"]
        assert dyn["quality_permits_estimation"] is True
        assert len(dyn["fixation_like_periods"]) >= 2
        assert len(dyn["rapid_gaze_shifts"]) >= 1

        # Missing counts
        miss = res["missing_and_confidence"]
        assert miss["missing_face_frames"] == 2
        assert miss["missing_eye_frames"] == 2
        assert miss["missing_iris_frames"] == 6

        # Calibration output
        assert res["screen_gaze_estimation"]["calibration_applied"] is True
        assert len(res["screen_gaze_estimation"]["estimated_screen_points"]) == 14
    finally:
        video_path.unlink(missing_ok=True)


def test_low_sampling_rate_disables_fixation_and_shift_estimation():
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
        video_path = Path(f.name)

    try:
        # 4.0s @ 10 fps sampled at 2.0 fps (< 4.0 fps quality gate)
        _write_test_mp4(video_path, fps=10.0, num_frames=40)
        call_state = {"idx": 0}

        class FakeFaceDetector:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def detect_for_video(self, image, timestamp_ms):
                call_state["idx"] += 1
                return SimpleNamespace(
                    face_landmarks=[_make_face_landmarks(include_iris=True)],
                    facial_transformation_matrixes=[],
                )

        _ = mp.tasks.vision.FaceLandmarker
        with patch.object(mp.tasks.vision.FaceLandmarker, "create_from_options", return_value=FakeFaceDetector()):
            res = EyeGazeObservationAnalyzer.analyze_video(video_path, sample_fps=2.0, max_frames=50)

        assert res["status"] == "completed"
        assert res["temporal_gaze_dynamics"]["quality_permits_estimation"] is False
        assert res["temporal_gaze_dynamics"]["fixation_like_periods"] == []
        assert res["temporal_gaze_dynamics"]["rapid_gaze_shifts"] == []
        # Geometric head pose fallback used when transformation matrix is empty
        assert res["per_frame"][0]["head_pose"]["source"] == "geometric_landmark_approximation"
    finally:
        video_path.unlink(missing_ok=True)
