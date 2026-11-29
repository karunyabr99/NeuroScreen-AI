import math
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
import pytest

root_dir = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(root_dir))

from ml_engine.vision.temporal_feature_extractor import TemporalFeatureExtractor
from ml_engine.vision.video_analyzer import VideoBehavioralAnalyzer


def _build_synthetic_cv_and_gaze(
    timestamps_sec: List[float],
    pose_xs: List[Any],
    hand_xs: List[Any],
    head_yaws: List[Any],
    gaze_hs: List[Any],
    person_present: List[bool] = None,
    object_present: List[bool] = None,
    fps_requested: float = 5.0,
) -> tuple:
    """
    Build deterministic software-test observation sequences matching Phase 2 schemas.
    Used exclusively for unit testing temporal kinematics, never for clinical training.
    """
    n = len(timestamps_sec)
    person_present = person_present if person_present is not None else [True] * n
    object_present = object_present if object_present is not None else [False] * n
    duration = float(timestamps_sec[-1] - timestamps_sec[0]) if n >= 2 else 0.0

    pose_per_frame = []
    hand_per_frame = []
    person_pf = []
    object_pf = []
    gaze_pf = []

    for i, ts in enumerate(timestamps_sec):
        px = pose_xs[i]
        if px is None:
            pose_per_frame.append({"frame_index": i, "timestamp_sec": ts, "detected": False, "landmarks": []})
        else:
            lms = [
                {"index": k, "x": float(px), "y": 0.5, "z": 0.0, "visibility": 0.95, "presence": 0.95}
                for k in range(33)
            ]
            pose_per_frame.append({"frame_index": i, "timestamp_sec": ts, "detected": True, "landmarks": lms})

        hx = hand_xs[i]
        if hx is None:
            hand_per_frame.append({"frame_index": i, "timestamp_sec": ts, "detected_hands_count": 0, "hands": []})
        else:
            hlms = [{"index": k, "x": float(hx), "y": 0.4, "z": 0.0} for k in range(21)]
            hand_per_frame.append({
                "frame_index": i,
                "timestamp_sec": ts,
                "detected_hands_count": 1,
                "hands": [{"hand_index": 0, "handedness": "Right", "confidence": 0.9, "landmarks": hlms}],
            })

        person_pf.append({
            "frame_index": i,
            "timestamp_sec": ts,
            "detected_count": 1 if person_present[i] else 0,
            "detections": [{"track_id": 1, "label": "person"}] if person_present[i] else [],
        })
        object_pf.append({
            "frame_index": i,
            "timestamp_sec": ts,
            "detected_count": 1 if object_present[i] else 0,
            "detections": [{"track_id": 2, "label": "sports ball"}] if object_present[i] else [],
        })

        hy = head_yaws[i]
        gh = gaze_hs[i]
        gaze_pf.append({
            "frame_index": i,
            "timestamp_sec": ts,
            "face_detected": (hy is not None or gh is not None),
            "binocular_horizontal_ratio": float(gh) if gh is not None else None,
            "binocular_vertical_ratio": 0.5 if gh is not None else None,
            "head_pose": {"yaw_deg": float(hy), "pitch_deg": 0.0, "roll_deg": 0.0} if hy is not None else None,
        })

    pose_det_frames = sum(1 for p in pose_per_frame if p["detected"])
    hand_det_frames = sum(1 for h in hand_per_frame if h["detected_hands_count"] > 0)
    person_det_frames = sum(1 for p in person_pf if p["detected_count"] > 0)
    obj_det_frames = sum(1 for o in object_pf if o["detected_count"] > 0)
    gaze_det_frames = sum(1 for g in gaze_pf if g["binocular_horizontal_ratio"] is not None)

    cv_out = {
        "status": "completed",
        "pipeline_version": "cv-unified-v2.0",
        "frame_information": {
            "file_info": {"filename": "test.mp4", "format": ".mp4", "file_size_bytes": 10000, "file_size_mb": 0.01},
            "video_metadata": {"width": 320, "height": 240, "resolution": "320x240", "fps": 10.0, "duration_seconds": duration},
            "quality_metrics": {"data_quality_score": 0.9, "media_quality_status": "validated_high"},
            "frame_tracking": {"readable_frame_count": n * 2, "sampled_frame_count": n, "skipped_frame_count": n, "corrupted_frame_count": 0},
            "sampling_fps_requested": fps_requested,
            "frames_analyzed": n,
            "timestamps_sec": timestamps_sec,
        },
        "pose_landmarks": {
            "detected_frames": pose_det_frames,
            "detection_coverage_percent": round(pose_det_frames / n * 100, 2) if n else 0.0,
            "per_frame": pose_per_frame,
        },
        "hand_landmarks": {
            "detected_frames": hand_det_frames,
            "detection_coverage_percent": round(hand_det_frames / n * 100, 2) if n else 0.0,
            "per_frame": hand_per_frame,
        },
        "person_detections": {
            "frames_with_person": person_det_frames,
            "detection_coverage_percent": round(person_det_frames / n * 100, 2) if n else 0.0,
            "tracks": [{"track_id": 1, "label": "person", "duration_sec": duration}] if person_det_frames else [],
            "per_frame": person_pf,
        },
        "object_detections": {
            "frames_with_objects": obj_det_frames,
            "detection_coverage_percent": round(obj_det_frames / n * 100, 2) if n else 0.0,
            "categories_detected": ["sports ball"] if obj_det_frames else [],
            "tracks": [{"track_id": 2, "label": "sports ball", "duration_sec": duration}] if obj_det_frames else [],
            "per_frame": object_pf,
        },
        "missing_landmark_information": {
            "frames_analyzed": n,
            "pose_missing_frames": n - pose_det_frames,
            "pose_missing_percentage": round((n - pose_det_frames) / n * 100, 2) if n else 100.0,
            "hand_missing_frames": n - hand_det_frames,
            "hand_missing_percentage": round((n - hand_det_frames) / n * 100, 2) if n else 100.0,
            "person_missing_frames": n - person_det_frames,
            "person_missing_percentage": round((n - person_det_frames) / n * 100, 2) if n else 100.0,
        },
        "processing_errors": [],
    }

    eff_fps = (n / duration) if duration > 0 else fps_requested
    gaze_cov = round(gaze_det_frames / n * 100, 2) if n else 0.0
    gaze_out = {
        "status": "completed",
        "pipeline_version": "eye-gaze-obs-v1.0",
        "eye_gaze_summary": {"frames_analyzed": n, "iris_detected_frames": gaze_det_frames, "iris_detection_coverage_percent": gaze_cov},
        "temporal_gaze_dynamics": {
            "quality_permits_estimation": (eff_fps >= 4.0 and gaze_cov >= 50.0 and gaze_det_frames >= 6),
            "fixation_like_periods": [{"start_sec": 0.0, "end_sec": 0.4}] if gaze_det_frames >= 6 else [],
            "rapid_gaze_shifts": [{"start_sec": 0.4, "end_sec": 0.6}] if gaze_det_frames >= 6 else [],
        },
        "missing_and_confidence": {
            "missing_face_frames": n - gaze_det_frames,
            "missing_face_percentage": round((n - gaze_det_frames) / n * 100, 2) if n else 100.0,
            "missing_iris_frames": n - gaze_det_frames,
            "missing_iris_percentage": round((n - gaze_det_frames) / n * 100, 2) if n else 100.0,
        },
        "per_frame": gaze_pf,
        "processing_errors": [],
    }
    return cv_out, gaze_out


def test_known_movement_trajectory_displacement_speed_and_acceleration():
    # Constant-rate motion: dt = 0.2s (5 Hz), x increases by 0.04 per frame -> speed = 0.20 / sec
    ts = [round(i * 0.2, 2) for i in range(10)]
    xs = [0.1 + 0.04 * i for i in range(10)]
    # Accelerating hand motion: speeds increase over steps
    hxs = [0.1, 0.12, 0.16, 0.22, 0.30, 0.40, 0.52, 0.66, 0.82, 0.98]
    yaws = [float(i * 2.0) for i in range(10)]  # 2 deg/frame -> 10 deg/sec
    gaze = [0.3 + 0.02 * i for i in range(10)]  # 0.02/frame -> 0.10/sec

    cv_out, gaze_out = _build_synthetic_cv_and_gaze(ts, xs, hxs, yaws, gaze, object_present=[True] * 10)
    res = TemporalFeatureExtractor.extract_from_observations(cv_out, gaze_out)

    # Check all required top-level keys
    for key in [
        "pipeline_version",
        "video_metadata",
        "observation_duration",
        "sampling_quality",
        "pose_temporal_features",
        "hand_temporal_features",
        "head_motion_features",
        "gaze_temporal_features",
        "object_tracking_features",
        "missing_data_summary",
        "feature_validity",
        "errors",
        "ethical_status",
    ]:
        assert key in res

    ptf = res["pose_temporal_features"]
    assert ptf["mean_pose_displacement"]["value"] == pytest.approx(0.04, abs=1e-4)
    assert ptf["mean_pose_displacement"]["unit"] == "normalized_units"
    assert ptf["mean_pose_displacement"]["valid_observation_count"] == 9
    assert ptf["mean_pose_speed"]["value"] == pytest.approx(0.20, abs=1e-3)
    assert ptf["mean_pose_acceleration"]["value"] == pytest.approx(0.0, abs=1e-4)
    assert ptf["pose_active_movement_duration"]["value"] == pytest.approx(1.8, abs=1e-3)

    htf = res["hand_temporal_features"]
    assert htf["mean_wrist_speed"]["value"] > 0.2
    assert htf["mean_wrist_acceleration"]["value"] > 0.0
    assert htf["hand_movement_episode_count"]["value"] >= 1
    assert htf["hand_movement_frequency_hz"]["status"] == "valid"

    hmf = res["head_motion_features"]
    assert hmf["mean_head_angular_displacement"]["value"] == pytest.approx(2.0, abs=1e-3)
    assert hmf["mean_head_angular_speed"]["value"] == pytest.approx(10.0, abs=1e-2)
    assert hmf["yaw_range"]["value"] == pytest.approx(18.0, abs=1e-3)

    gtf = res["gaze_temporal_features"]
    assert gtf["mean_relative_gaze_displacement"]["value"] == pytest.approx(0.02, abs=1e-4)
    assert gtf["mean_relative_gaze_speed"]["value"] == pytest.approx(0.10, abs=1e-3)
    assert gtf["fixation_like_periods_count"]["status"] == "valid"

    eth = res["ethical_status"]
    assert eth["experimental_observational_only"] is True
    assert eth["clinical_finding"] is False
    assert eth["autism_inference_attempted"] is False
    assert eth["autism_probability_generated"] is False
    assert eth["object_detection_treated_as_clinical"] is False


def test_stationary_landmarks_yield_zero_motion_and_zero_active_duration():
    ts = [round(i * 0.2, 2) for i in range(10)]
    cv_out, gaze_out = _build_synthetic_cv_and_gaze(
        ts,
        pose_xs=[0.5] * 10,
        hand_xs=[0.4] * 10,
        head_yaws=[0.0] * 10,
        gaze_hs=[0.5] * 10,
    )
    res = TemporalFeatureExtractor.extract_from_observations(cv_out, gaze_out)

    ptf = res["pose_temporal_features"]
    assert ptf["mean_pose_displacement"]["value"] == 0.0
    assert ptf["mean_pose_speed"]["value"] == 0.0
    assert ptf["movement_variability_std"]["value"] == 0.0
    assert ptf["pose_active_movement_duration"]["value"] == 0.0

    htf = res["hand_temporal_features"]
    assert htf["mean_wrist_speed"]["value"] == 0.0
    assert htf["hand_active_movement_duration"]["value"] == 0.0
    assert htf["hand_movement_episode_count"]["value"] == 0.0
    assert htf["hand_movement_frequency_hz"]["value"] == 0.0


def test_missing_landmarks_not_treated_as_zero_and_long_gaps_excluded():
    # Frames 0,1,2 valid; frames 3,4,5,6 missing (gap > 0.75s); frames 7,8,9 valid
    ts = [round(i * 0.2, 2) for i in range(10)]
    pose_xs = [0.10, 0.14, 0.18, None, None, None, None, 0.90, 0.94, 0.98]
    hand_xs = [0.20, 0.24, 0.28, None, None, None, None, 0.80, 0.84, 0.88]
    head_yaws = [0.0, 2.0, 4.0, None, None, None, None, 40.0, 42.0, 44.0]
    gaze_hs = [0.5, 0.52, 0.54, None, None, None, None, 0.90, 0.92, 0.94]

    cv_out, gaze_out = _build_synthetic_cv_and_gaze(ts, pose_xs, hand_xs, head_yaws, gaze_hs)
    res = TemporalFeatureExtractor.extract_from_observations(cv_out, gaze_out, max_gap_sec=0.75)

    # Only 4 valid contiguous transitions (0->1, 1->2, 7->8, 8->9); the 0.18->0.90 jump across missing frames MUST be excluded!
    ptf = res["pose_temporal_features"]
    assert ptf["mean_pose_displacement"]["valid_observation_count"] == 4
    assert ptf["mean_pose_displacement"]["value"] == pytest.approx(0.04, abs=1e-4)
    assert ptf["mean_pose_speed"]["value"] == pytest.approx(0.20, abs=1e-3)
    assert ptf["pose_tracking_gaps_count"]["value"] == 1.0
    assert ptf["longest_pose_gap"]["value"] == pytest.approx(1.0, abs=1e-3)

    htf = res["hand_temporal_features"]
    assert htf["mean_wrist_displacement"]["valid_observation_count"] == 4
    assert htf["mean_wrist_displacement"]["value"] == pytest.approx(0.04, abs=1e-4)
    assert htf["hand_tracking_gaps_count"]["value"] == 1.0

    gtf = res["gaze_temporal_features"]
    assert gtf["mean_relative_gaze_displacement"]["valid_observation_count"] == 4
    assert gtf["mean_relative_gaze_displacement"]["value"] == pytest.approx(0.02, abs=1e-4)
    assert gtf["gaze_tracking_gaps_count"]["value"] == 1.0


def test_irregular_timestamps_and_non_monotonic_timestamp_handling():
    # Irregular intervals: 0.1s, 0.3s, 0.2s, plus one duplicate/non-monotonic timestamp (0.6 -> 0.6)
    ts = [0.0, 0.1, 0.4, 0.6, 0.6, 0.8]
    pose_xs = [0.10, 0.12, 0.18, 0.22, 0.24, 0.28]  # speeds: 0.2, 0.2, 0.2, (skipped!), 0.2
    cv_out, gaze_out = _build_synthetic_cv_and_gaze(
        ts,
        pose_xs=pose_xs,
        hand_xs=pose_xs,
        head_yaws=[0.0] * 6,
        gaze_hs=[0.5] * 6,
    )
    res = TemporalFeatureExtractor.extract_from_observations(cv_out, gaze_out, max_gap_sec=0.75)

    assert res["sampling_quality"]["timestamps_strictly_increasing"] is False
    assert res["sampling_quality"]["is_irregular_sampling"] is True
    assert len(res["errors"]) >= 1
    # Valid transitions: (0->1: 0.2/s), (1->2: 0.2/s), (2->3: 0.2/s), (4->5: 0.2/s); transition 3->4 skipped!
    assert res["pose_temporal_features"]["mean_pose_speed"]["valid_observation_count"] == 4
    assert res["pose_temporal_features"]["mean_pose_speed"]["value"] == pytest.approx(0.2, abs=1e-3)


def test_insufficient_sampling_rate_and_missing_gaze():
    # 1.5 Hz sampling rate (< 3.0 Hz threshold) and completely missing gaze
    ts = [0.0, 0.67, 1.34, 2.01, 2.68]
    cv_out, _ = _build_synthetic_cv_and_gaze(
        ts,
        pose_xs=[0.1, 0.12, 0.14, 0.16, 0.18],
        hand_xs=[0.2, 0.22, 0.24, 0.26, 0.28],
        head_yaws=[None] * 5,
        gaze_hs=[None] * 5,
        fps_requested=1.5,
    )
    res = TemporalFeatureExtractor.extract_from_observations(cv_out, eye_gaze_output=None)

    assert res["sampling_quality"]["sampling_quality_status"] == "insufficient_sampling_rate"
    assert res["hand_temporal_features"]["hand_movement_frequency_hz"]["value"] is None
    assert res["hand_temporal_features"]["hand_movement_frequency_hz"]["status"] == "insufficient_sampling_rate"

    # Missing gaze -> null values, no invented coordinates
    gtf = res["gaze_temporal_features"]
    assert gtf["mean_relative_gaze_displacement"]["value"] is None
    assert gtf["mean_relative_gaze_speed"]["value"] is None
    assert gtf["fixation_like_periods_count"]["value"] is None
    assert gtf["fixation_like_periods_count"]["status"] == "insufficient_data"
    assert res["feature_validity"]["gaze_features_valid"] is False


def test_empty_observation_sequences_and_corrupted_video_no_invented_metrics():
    # 1. Empty observation sequences
    cv_empty, gaze_empty = _build_synthetic_cv_and_gaze([], [], [], [], [])
    res_empty = TemporalFeatureExtractor.extract_from_observations(cv_empty, gaze_empty)
    assert res_empty["sampling_quality"]["sampling_quality_status"] == "no_observations"
    assert res_empty["pose_temporal_features"]["mean_pose_speed"]["value"] is None
    assert res_empty["hand_temporal_features"]["mean_wrist_speed"]["value"] is None
    assert res_empty["head_motion_features"]["mean_head_angular_speed"]["value"] is None
    assert res_empty["gaze_temporal_features"]["mean_relative_gaze_speed"]["value"] is None
    assert res_empty["feature_validity"]["overall_feature_completeness_percent"] == 0.0

    # 2. Corrupted video file end-to-end
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
        corrupt_path = Path(f.name)
        f.write(b"\x00\x00\x00\x18ftypmp42" + b"\xff" * 4096)

    try:
        res_corrupt = TemporalFeatureExtractor.extract_from_video(corrupt_path)
        assert res_corrupt["sampling_quality"]["sampling_quality_status"] == "no_observations"
        assert len(res_corrupt["errors"]) >= 1
        assert res_corrupt["pose_temporal_features"]["mean_pose_speed"]["value"] is None
        assert res_corrupt["hand_temporal_features"]["mean_wrist_speed"]["value"] is None
        assert res_corrupt["ethical_status"]["clinical_finding"] is False
    finally:
        corrupt_path.unlink(missing_ok=True)


def test_video_behavioral_analyzer_includes_temporal_features_on_real_opencv_video():
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
        video_path = Path(f.name)

    try:
        writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 240))
        assert writer.isOpened()
        for i in range(35):
            frame = np.full((240, 320, 3), 110, dtype=np.uint8)
            cv2.rectangle(frame, (20 + i * 2, 40), (70 + i * 2, 110), (230, 230, 230), -1)
            writer.write(frame)
        writer.release()

        res = VideoBehavioralAnalyzer.analyze_video(video_path)
        assert res["status"] == "completed"
        assert "temporal_features" in res
        tf = res["temporal_features"]
        assert tf["pipeline_version"] == "temporal-features-v3.0"
        assert tf["sampling_quality"]["timestamps_strictly_increasing"] is True
        assert tf["ethical_status"]["experimental_observational_only"] is True
        assert tf["ethical_status"]["clinical_finding"] is False
        # Blank synthetic rectangle has no real people/hands/faces -> no invented motion values
        assert tf["pose_temporal_features"]["mean_pose_speed"]["value"] is None
        assert tf["hand_temporal_features"]["mean_wrist_speed"]["value"] is None
    finally:
        video_path.unlink(missing_ok=True)
