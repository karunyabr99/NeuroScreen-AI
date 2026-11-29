import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import pytest

root_dir = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(root_dir))

from ml_engine.vision.gesture_analyzer import GestureAnalyzer
from ml_engine.vision.object_detector import IoUObjectTracker, ObjectDetector
from ml_engine.vision.unified_cv_engine import UnifiedCVEngine
from ml_engine.vision.video_analyzer import VideoBehavioralAnalyzer


def _write_test_mp4(
    path: Path,
    fps: float = 10.0,
    num_frames: int = 35,
    width: int = 320,
    height: int = 240,
    draw_moving_rect: bool = True,
) -> None:
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    assert writer.isOpened()
    for i in range(num_frames):
        frame = np.full((height, width, 3), 100, dtype=np.uint8)
        if draw_moving_rect:
            x0 = 20 + (i * 3) % (width - 80)
            cv2.rectangle(frame, (x0, 50), (x0 + 50, 140), (230, 230, 230), -1)
        writer.write(frame)
    writer.release()


def _make_pose_landmark_set(offset: float = 0.0):
    return [
        SimpleNamespace(
            x=0.4 + offset + (i * 0.005),
            y=0.3 + offset + (i * 0.005),
            z=-0.1,
            visibility=0.92,
            presence=0.95,
        )
        for i in range(33)
    ]


def _make_hand_landmark_set(offset: float = 0.0):
    return [
        SimpleNamespace(
            x=0.5 + offset + (i * 0.004),
            y=0.5 + offset + (i * 0.003),
            z=-0.05,
        )
        for i in range(21)
    ]


def test_unified_cv_empty_detections_and_timestamp_ordering():
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
        video_path = Path(f.name)

    try:
        _write_test_mp4(video_path, fps=10.0, num_frames=35, draw_moving_rect=False)
        res = UnifiedCVEngine.analyze_video(video_path, sample_fps=5.0, max_frames=50)

        assert res["status"] == "completed"
        assert res["pipeline_version"] == "cv-unified-v2.0"

        # Verify strictly increasing MediaPipe timestamps
        fi = res["frame_information"]
        assert fi["frames_analyzed"] == 18
        assert fi["timestamps_strictly_increasing"] is True
        ts_ms = fi["timestamps_ms"]
        assert all(ts_ms[i] > ts_ms[i - 1] for i in range(1, len(ts_ms)))

        # Blank frames -> 0 pose, 0 hands, 0 persons/objects, no invented coordinates
        assert res["pose_landmarks"]["detected_frames"] == 0
        assert res["pose_landmarks"]["detection_coverage_percent"] == 0.0
        assert all(p["detected"] is False and p["landmarks"] == [] for p in res["pose_landmarks"]["per_frame"])

        assert res["hand_landmarks"]["detected_frames"] == 0
        assert res["hand_landmarks"]["total_hands_detected"] == 0
        assert res["hand_landmarks"]["movement_trajectories"]["tracked_transitions_count"] == 0
        assert res["hand_landmarks"]["movement_trajectories"]["mean_wrist_displacement"] is None

        assert res["person_detections"]["total_detections"] == 0
        assert res["object_detections"]["total_detections"] == 0

        missing = res["missing_landmark_information"]
        assert missing["frames_analyzed"] == 18
        assert missing["pose_missing_frames"] == 18
        assert missing["pose_missing_percentage"] == 100.0
        assert missing["hand_missing_frames"] == 18
        assert missing["hand_missing_percentage"] == 100.0
        assert missing["person_missing_frames"] == 18
        assert missing["empty_detection_frames"] == 18

        # Ethical safeguard checks
        safeguards = res["ethical_safeguards"]
        assert safeguards["facial_autism_inference_attempted"] is False
        assert safeguards["facial_emotion_recognition_used"] is False
        assert safeguards["autism_risk_score_generated"] is False
        assert safeguards["yolo_clinical_interpretation_performed"] is False
        assert safeguards["single_frame_interpretation_performed"] is False
        assert safeguards["diagnostic_claim_made"] is False
    finally:
        video_path.unlink(missing_ok=True)


def test_unified_cv_corrupted_video_handling_no_fake_detections():
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
        corrupt_path = Path(f.name)
        f.write(b"\x00\x00\x00\x18ftypmp42" + b"\xff" * 4096)

    try:
        res = UnifiedCVEngine.analyze_video(corrupt_path)
        assert res["status"] == "failed"
        assert len(res["processing_errors"]) >= 1
        assert res["pose_landmarks"]["per_frame"] == []
        assert res["hand_landmarks"]["per_frame"] == []
        assert res["person_detections"]["total_detections"] == 0
        assert res["object_detections"]["total_detections"] == 0
        assert res["tracking_confidence"]["overall_tracking_status"] == "failed"
        assert res["ethical_safeguards"]["diagnostic_claim_made"] is False
    finally:
        corrupt_path.unlink(missing_ok=True)


def test_pose_hand_person_object_and_missing_landmarks_structured_output():
    """
    Verify Pose (33 landmarks + visibility/presence), Hands (21 landmarks + handedness +
    wrist/fingertip trajectories), missing-frame handling, and YOLO person/object separation
    using a real OpenCV video and deterministic detector outputs across frames.
    """
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
        video_path = Path(f.name)

    try:
        # 3.2s video @ 10 fps = 32 frames -> sampled at 5 fps = 16 frames
        _write_test_mp4(video_path, fps=10.0, num_frames=32)

        pose_call = {"n": 0}
        hand_call = {"n": 0}

        class FakePoseDetector:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def detect_for_video(self, image, timestamp_ms):
                idx = pose_call["n"]
                pose_call["n"] += 1
                # Present on first 12 frames, missing on last 4 frames
                if idx < 12:
                    return SimpleNamespace(pose_landmarks=[_make_pose_landmark_set(offset=idx * 0.01)])
                return SimpleNamespace(pose_landmarks=[])

        class FakeHandDetector:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def detect_for_video(self, image, timestamp_ms):
                idx = hand_call["n"]
                hand_call["n"] += 1
                # Both hands on frames 0..9, missing on frames 10..15
                if idx < 10:
                    return SimpleNamespace(
                        hand_landmarks=[
                            _make_hand_landmark_set(offset=idx * 0.015),
                            _make_hand_landmark_set(offset=0.2 + idx * 0.01),
                        ],
                        handedness=[
                            [SimpleNamespace(category_name="Left", score=0.91)],
                            [SimpleNamespace(category_name="Right", score=0.88)],
                        ],
                    )
                return SimpleNamespace(hand_landmarks=[], handedness=[])

        # Build fake YOLO boxes: 1 person + 1 sports ball moving smoothly
        class FakeTensor:
            def __init__(self, vals):
                self._vals = vals

            def item(self):
                return self._vals[0]

            def tolist(self):
                return self._vals

        class FakeBox:
            def __init__(self, cls_id, conf, xyxy):
                self.cls = [FakeTensor([cls_id])]
                self.conf = [FakeTensor([conf])]
                self.xyxy = [FakeTensor(xyxy)]

        yolo_call = {"n": 0}

        class FakeYOLO:
            names = {0: "person", 32: "sports ball", 73: "book"}

            def predict(self, frame, verbose=False, conf=0.3):
                idx = yolo_call["n"]
                yolo_call["n"] += 1
                dx = idx * 2
                boxes = [FakeBox(0, 0.92, [40 + dx, 20, 140 + dx, 220])]
                if idx < 14:
                    boxes.append(FakeBox(32, 0.81, [180 + dx, 120, 220 + dx, 160]))
                if idx == 5:
                    boxes.append(FakeBox(73, 0.65, [230, 150, 290, 200]))
                return [SimpleNamespace(boxes=boxes)]

        import mediapipe as mp
        _ = mp.tasks.vision.PoseLandmarker
        _ = mp.tasks.vision.HandLandmarker

        with (
            patch.object(mp.tasks.vision.PoseLandmarker, "create_from_options", return_value=FakePoseDetector()),
            patch.object(mp.tasks.vision.HandLandmarker, "create_from_options", return_value=FakeHandDetector()),
            patch.object(ObjectDetector, "get_model", return_value=FakeYOLO()),
        ):
            res = UnifiedCVEngine.analyze_video(video_path, sample_fps=5.0, max_frames=50)

        assert res["status"] == "completed"

        # Required top-level keys
        for key in [
            "frame_information",
            "pose_landmarks",
            "hand_landmarks",
            "handedness",
            "person_detections",
            "object_detections",
            "tracking_confidence",
            "missing_landmark_information",
            "processing_errors",
            "ethical_safeguards",
        ]:
            assert key in res

        # 1. Pose verification (33 landmarks, visibility/presence, missing handled)
        pose = res["pose_landmarks"]
        assert pose["total_landmarks_per_pose"] == 33
        assert pose["detected_frames"] == 12
        assert pose["detection_coverage_percent"] == 75.0
        assert len(pose["per_frame"][0]["landmarks"]) == 33
        assert "visibility" in pose["per_frame"][0]["landmarks"][0]
        assert "presence" in pose["per_frame"][0]["landmarks"][0]
        assert pose["per_frame"][12]["detected"] is False
        assert pose["per_frame"][12]["landmarks"] == []

        # 2. Hand + handedness + wrist/fingertip trajectories verification
        hands = res["hand_landmarks"]
        assert hands["total_landmarks_per_hand"] == 21
        assert hands["detected_frames"] == 10
        assert hands["total_hands_detected"] == 20
        assert len(hands["per_frame"][0]["hands"][0]["landmarks"]) == 21
        assert hands["per_frame"][10]["hands"] == []

        hd = res["handedness"]
        assert hd["left_detections"] == 10
        assert hd["right_detections"] == 10
        assert hd["unknown_detections"] == 0

        traj = hands["movement_trajectories"]
        assert traj["tracked_transitions_count"] == 18  # 9 transitions * 2 hands
        assert traj["mean_wrist_displacement"] > 0
        assert traj["mean_wrist_speed_per_sec"] > 0
        assert set(traj["mean_fingertip_displacements"].keys()) == {
            "thumb_tip", "index_tip", "middle_tip", "ring_tip", "pinky_tip"
        }

        # 3. Person vs object separation & temporal tracking IDs
        persons = res["person_detections"]
        objects = res["object_detections"]
        assert persons["frames_with_person"] == 16
        assert persons["unique_track_count"] == 1
        assert persons["tracks"][0]["track_id"] == 1
        assert persons["tracks"][0]["frames_seen"] == 16
        assert persons["per_frame"][0]["detections"][0]["label"] == "person"

        assert objects["frames_with_objects"] == 14
        assert set(objects["categories_detected"]) == {"book", "sports ball"}
        assert "person" not in objects["categories_detected"]
        assert objects["unique_track_count"] == 2

        # 4. Confidence & missing landmark counts
        tc = res["tracking_confidence"]
        assert tc["mean_pose_visibility"] == pytest.approx(0.92, abs=1e-3)
        assert tc["mean_pose_presence"] == pytest.approx(0.95, abs=1e-3)
        assert tc["mean_hand_confidence"] == pytest.approx(0.895, abs=1e-3)
        assert tc["mean_person_confidence"] == pytest.approx(0.92, abs=1e-3)
        assert tc["overall_tracking_status"] == "adequate_tracking"

        miss = res["missing_landmark_information"]
        assert miss["pose_missing_frames"] == 4
        assert miss["pose_missing_percentage"] == 25.0
        assert miss["hand_missing_frames"] == 6
        assert miss["hand_missing_percentage"] == 37.5
        assert miss["person_missing_frames"] == 0
        assert miss["empty_detection_frames"] == 0
        assert res["processing_errors"] == []
    finally:
        video_path.unlink(missing_ok=True)


def test_iou_object_tracker_preserves_ids_across_frames():
    tracker = IoUObjectTracker(iou_threshold=0.25, max_missed_frames=2)

    f0 = tracker.update(
        [{"class_id": 32, "label": "sports ball", "confidence": 0.8, "bbox_xyxy": [100.0, 100.0, 150.0, 150.0]}],
        frame_idx=0,
        timestamp_sec=0.0,
    )
    f1 = tracker.update(
        [{"class_id": 32, "label": "sports ball", "confidence": 0.85, "bbox_xyxy": [108.0, 102.0, 158.0, 152.0]}],
        frame_idx=1,
        timestamp_sec=0.2,
    )
    f2 = tracker.update(
        [
            {"class_id": 32, "label": "sports ball", "confidence": 0.82, "bbox_xyxy": [112.0, 104.0, 162.0, 154.0]},
            {"class_id": 73, "label": "book", "confidence": 0.70, "bbox_xyxy": [10.0, 10.0, 40.0, 40.0]},
        ],
        frame_idx=2,
        timestamp_sec=0.4,
    )

    assert f0[0]["track_id"] == f1[0]["track_id"] == f2[0]["track_id"] == 1
    assert f2[1]["track_id"] == 2
    summaries = tracker.summarize_tracks()
    assert len(summaries) == 2
    assert summaries[0]["frames_seen"] == 3
    assert summaries[0]["duration_sec"] == pytest.approx(0.4, abs=1e-4)


def test_gesture_analyzer_hand_trajectories_handles_missing_hands():
    records = [
        {"timestamp_sec": 0.0, "hands": []},
        {
            "timestamp_sec": 0.2,
            "hands": [{"handedness": "Right", "landmarks": [{"x": 0.5, "y": 0.5, "z": 0.0} for _ in range(21)]}],
        },
        {"timestamp_sec": 0.4, "hands": []},
        {
            "timestamp_sec": 0.6,
            "hands": [{"handedness": "Right", "landmarks": [{"x": 0.58, "y": 0.56, "z": 0.0} for _ in range(21)]}],
        },
    ]
    traj = GestureAnalyzer.compute_hand_trajectories(records)
    assert traj["tracked_transitions_count"] == 1
    assert traj["mean_wrist_displacement"] == pytest.approx(0.1, abs=1e-4)
    assert traj["mean_wrist_speed_per_sec"] == pytest.approx(0.25, abs=1e-4)


def test_video_behavioral_analyzer_integrates_unified_cv_without_fake_data():
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
        video_path = Path(f.name)

    try:
        _write_test_mp4(video_path, fps=10.0, num_frames=35)
        res = VideoBehavioralAnalyzer.analyze_video(video_path, task_context="structured_joint_attention")
        assert res["status"] == "completed"
        assert res["pipeline_version"] == "cv-unified-v2.0"
        assert "unified_cv_observations" in res
        assert res["movement_and_pose"]["pose_frames_detected"] == 0
        assert res["gesture_and_actions"]["hand_frames_detected"] == 0
        assert res["ethical_safeguards"]["yolo_clinical_interpretation_performed"] is False
    finally:
        video_path.unlink(missing_ok=True)
