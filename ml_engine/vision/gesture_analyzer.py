from pathlib import Path
from typing import Any, Dict

import cv2
import mediapipe as mp
import numpy as np

from ml_engine.config import get_vision_models_dir


class GestureAnalyzer:
    """
    Measures wrist and fingertip landmark movement over time.

    This module measures physical hand motion patterns only.
    It does not diagnose autism or classify clinical gestures.
    """

    _DEFAULT_MODEL_PATH = (
        Path(__file__).parent / "models" / "hand_landmarker.task"
    )
    MODEL_PATH = _DEFAULT_MODEL_PATH

    @classmethod
    def get_model_path(cls) -> Path:
        if cls.MODEL_PATH != cls._DEFAULT_MODEL_PATH:
            return Path(cls.MODEL_PATH)
        return get_vision_models_dir() / "hand_landmarker.task"
    WRIST_INDEX = 0
    FINGERTIP_INDICES = {
        "thumb_tip": 4,
        "index_tip": 8,
        "middle_tip": 12,
        "ring_tip": 16,
        "pinky_tip": 20,
    }

    @classmethod
    def compute_hand_trajectories(
        cls,
        hand_frame_records: list,
    ) -> Dict[str, Any]:
        """
        Compute frame-to-frame wrist and fingertip displacement and speed across
        detected hand frames without inventing coordinates for missing hands.
        """
        previous_by_label: Dict[str, Tuple[float, Dict[str, np.ndarray]]] = {}
        wrist_displacements: list = []
        wrist_speeds: list = []
        fingertip_displacements: Dict[str, list] = {k: [] for k in cls.FINGERTIP_INDICES}
        fingertip_speeds: Dict[str, list] = {k: [] for k in cls.FINGERTIP_INDICES}
        step_records: list = []

        for rec in hand_frame_records:
            ts_sec = float(rec.get("timestamp_sec", 0.0))
            hands = rec.get("hands", [])
            if not hands:
                continue

            for h_idx, hand in enumerate(hands):
                landmarks = hand.get("landmarks", [])
                if len(landmarks) < 21:
                    continue

                label = str(hand.get("handedness", "Unknown"))
                track_key = label if label in ("Left", "Right") else f"Unknown_{h_idx}"

                current_pts: Dict[str, np.ndarray] = {
                    "wrist": np.array([landmarks[cls.WRIST_INDEX]["x"], landmarks[cls.WRIST_INDEX]["y"]], dtype=float)
                }
                for tip_name, tip_idx in cls.FINGERTIP_INDICES.items():
                    current_pts[tip_name] = np.array([landmarks[tip_idx]["x"], landmarks[tip_idx]["y"]], dtype=float)

                if track_key in previous_by_label:
                    prev_ts, prev_pts = previous_by_label[track_key]
                    dt = ts_sec - prev_ts
                    if dt > 1e-6:
                        wrist_dist = float(np.linalg.norm(current_pts["wrist"] - prev_pts["wrist"]))
                        wrist_speed = wrist_dist / dt
                        wrist_displacements.append(wrist_dist)
                        wrist_speeds.append(wrist_speed)

                        tip_step_dists: Dict[str, float] = {}
                        for tip_name in cls.FINGERTIP_INDICES:
                            d = float(np.linalg.norm(current_pts[tip_name] - prev_pts[tip_name]))
                            fingertip_displacements[tip_name].append(d)
                            fingertip_speeds[tip_name].append(d / dt)
                            tip_step_dists[tip_name] = round(d, 5)

                        step_records.append({
                            "timestamp_sec": round(ts_sec, 4),
                            "dt_sec": round(dt, 4),
                            "handedness": track_key,
                            "wrist_displacement": round(wrist_dist, 5),
                            "wrist_speed_per_sec": round(wrist_speed, 5),
                            "fingertip_displacements": tip_step_dists,
                        })

                previous_by_label[track_key] = (ts_sec, current_pts)

        return {
            "tracked_transitions_count": len(step_records),
            "mean_wrist_displacement": round(float(np.mean(wrist_displacements)), 5) if wrist_displacements else None,
            "max_wrist_displacement": round(float(np.max(wrist_displacements)), 5) if wrist_displacements else None,
            "mean_wrist_speed_per_sec": round(float(np.mean(wrist_speeds)), 5) if wrist_speeds else None,
            "mean_fingertip_displacements": {
                k: round(float(np.mean(v)), 5) if v else None
                for k, v in fingertip_displacements.items()
            },
            "mean_fingertip_speeds_per_sec": {
                k: round(float(np.mean(v)), 5) if v else None
                for k, v in fingertip_speeds.items()
            },
            "step_records": step_records,
        }

    @classmethod
    def analyze_video(
        cls,
        video_path: str,
        sample_fps: float = 5.0
    ) -> Dict[str, Any]:

        path = Path(video_path)

        if not path.is_file():
            return {"status": "error", "message": "Video file not found"}

        model_path = cls.get_model_path()
        if not model_path.is_file():
            return {"status": "error", "message": "Hand model not found"}

        if sample_fps <= 0:
            return {"status": "error", "message": "sample_fps must be positive"}

        cap = cv2.VideoCapture(str(path))

        if not cap.isOpened():
            return {"status": "error", "message": "Cannot open video"}

        fps = cap.get(cv2.CAP_PROP_FPS)

        if not fps or fps <= 0:
            cap.release()
            return {"status": "error", "message": "Invalid video frame rate"}

        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path=str(model_path)
            ),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=2
        )

        sampled_frames = 0
        detected_frames = 0
        motion_values = []
        previous_positions = None
        last_timestamp = -1
        frame_interval = max(1, round(fps / sample_fps))
        frame_no = 0

        try:
            with mp.tasks.vision.HandLandmarker.create_from_options(
                options
            ) as detector:

                while True:
                    ok, frame = cap.read()

                    if not ok:
                        break

                    if frame_no % frame_interval == 0:
                        rgb = cv2.cvtColor(
                            frame, cv2.COLOR_BGR2RGB
                        )

                        image = mp.Image(
                            image_format=mp.ImageFormat.SRGB,
                            data=rgb
                        )

                        timestamp = int(frame_no * 1000 / fps)
                        timestamp = max(timestamp, last_timestamp + 1)
                        last_timestamp = timestamp

                        result = detector.detect_for_video(
                            image, timestamp
                        )

                        sampled_frames += 1

                        current_positions = []

                        if result.hand_landmarks:
                            detected_frames += 1

                            for hand in result.hand_landmarks:
                                wrist = hand[0]
                                current_positions.append(
                                    np.array([wrist.x, wrist.y])
                                )

                            if previous_positions is not None:
                                for current in current_positions:
                                    distances = [
                                        np.linalg.norm(current - previous)
                                        for previous in previous_positions
                                    ]

                                    if distances:
                                        motion_values.append(
                                            float(min(distances))
                                        )

                            previous_positions = current_positions

                    frame_no += 1

        finally:
            cap.release()

        average_motion = (
            round(float(np.mean(motion_values)), 5)
            if motion_values else None
        )

        return {
            "status": "completed",
            "frames_sampled": sampled_frames,
            "frames_with_hands": detected_frames,
            "hand_detection_coverage_percent": round(
                detected_frames / sampled_frames * 100, 2
            ) if sampled_frames else 0,
            "average_wrist_position_change": average_motion,
            "motion_measurement": (
                "Normalized wrist-position change between sampled frames; "
                "not a validated gesture classification."
            ),
            "gesture_classification": "not_implemented",
            "clinical_interpretation": "not_performed"
        }