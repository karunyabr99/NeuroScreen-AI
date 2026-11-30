import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import mediapipe as mp
import numpy as np
from sklearn.linear_model import Ridge

from ml_engine.config import get_vision_models_dir
from ml_engine.vision.video_input import VideoInputProcessor


class EyeGazeObservationAnalyzer:
    """
    Independent MediaPipe Face Landmarker eye-gaze technical observation module.

    Reuses ml_engine/vision/models/face_landmarker.task to measure:
      - Left and right eye landmarks
      - Iris landmarks and iris centre coordinates (when >= 478 landmarks are returned)
      - Relative horizontal and vertical gaze ratios/directions
      - Head pose (yaw, pitch, roll) and strictly monotonic timestamps
      - Frame-to-frame gaze changes, fixation-like stability windows, and rapid shifts
        (only when sampling rate and iris coverage satisfy quality thresholds)
      - Optional calibrated screen-gaze estimation

    STRICT ETHICAL & SCIENTIFIC SAFEGUARDS:
      - NEVER infers autism, emotion, attention deficit, or developmental ability.
      - NEVER invents gaze or iris coordinates when detection fails.
      - NEVER claims ordinary monocular webcam tracking equals infrared eye tracking.
    """

    PIPELINE_VERSION = "eye-gaze-obs-v1.0"
    _DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "models" / "face_landmarker.task"
    MODEL_PATH = _DEFAULT_MODEL_PATH

    @classmethod
    def get_model_path(cls) -> Path:
        if cls.MODEL_PATH != cls._DEFAULT_MODEL_PATH:
            return Path(cls.MODEL_PATH)
        return get_vision_models_dir() / "face_landmarker.task"

    # Official MediaPipe FaceLandmarksConnections indices (anatomical subject left/right)
    LEFT_EYE_CONTOUR = [249, 263, 362, 373, 374, 380, 381, 382, 384, 385, 386, 387, 388, 390, 398, 466]
    RIGHT_EYE_CONTOUR = [7, 33, 133, 144, 145, 153, 154, 155, 157, 158, 159, 160, 161, 163, 173, 246]
    LEFT_EYE_CORNERS = (362, 263)   # inner, outer
    RIGHT_EYE_CORNERS = (33, 133)   # outer, inner
    LEFT_EYE_LIDS = (386, 374)      # upper, lower
    RIGHT_EYE_LIDS = (159, 145)     # upper, lower

    LEFT_IRIS = [473, 474, 475, 476, 477]   # 473 is center
    RIGHT_IRIS = [468, 469, 470, 471, 472]  # 468 is center

    # Quality thresholds for estimating temporal fixation-like periods & rapid shifts
    MIN_SAMPLING_FPS_FOR_DYNAMICS = 4.0
    MIN_IRIS_COVERAGE_FOR_DYNAMICS = 50.0
    MIN_TRANSITIONS_FOR_DYNAMICS = 5

    @classmethod
    def get_ethical_safeguards(cls) -> Dict[str, Any]:
        return {
            "autism_inference_attempted": False,
            "emotion_recognition_used": False,
            "attention_diagnosis_performed": False,
            "developmental_ability_inferred": False,
            "facial_appearance_evaluated": False,
            "webcam_infrared_equivalence_claimed": False,
            "clinical_interpretation": "not_performed",
            "compliance_statement": (
                "Eye-gaze measurements represent geometric webcam observations only. "
                "Autism, emotion, attention disorders, and developmental ability are never inferred."
            ),
        }

    @staticmethod
    def _extract_head_pose_from_matrix(matrix: Any) -> Optional[Dict[str, float]]:
        try:
            mat = np.asarray(matrix, dtype=float)
            if mat.shape != (4, 4):
                return None
            R = mat[:3, :3]
            sy = math.sqrt(R[0, 0] * R[0, 0] + R[1, 0] * R[1, 0])
            singular = sy < 1e-6
            if not singular:
                pitch = math.atan2(R[2, 1], R[2, 2])
                yaw = math.atan2(-R[2, 0], sy)
                roll = math.atan2(R[1, 0], R[0, 0])
            else:
                pitch = math.atan2(-R[1, 2], R[1, 1])
                yaw = math.atan2(-R[2, 0], sy)
                roll = 0.0
            return {
                "yaw_deg": round(math.degrees(yaw), 2),
                "pitch_deg": round(math.degrees(pitch), 2),
                "roll_deg": round(math.degrees(roll), 2),
                "source": "facial_transformation_matrix",
            }
        except Exception:
            return None

    @staticmethod
    def _extract_head_pose_geometric(points: List[Any]) -> Optional[Dict[str, float]]:
        if len(points) <= 263:
            return None
        try:
            nose = points[1]
            left_outer = points[263]
            right_outer = points[33]
            eye_mid_x = 0.5 * (float(left_outer.x) + float(right_outer.x))
            eye_mid_y = 0.5 * (float(left_outer.y) + float(right_outer.y))
            eye_span = max(1e-5, abs(float(left_outer.x) - float(right_outer.x)))
            yaw_approx = ((float(nose.x) - eye_mid_x) / eye_span) * 60.0
            pitch_approx = ((float(nose.y) - eye_mid_y) / eye_span) * 45.0
            dx = float(left_outer.x) - float(right_outer.x)
            dy = float(left_outer.y) - float(right_outer.y)
            roll_approx = math.degrees(math.atan2(dy, dx))
            return {
                "yaw_deg": round(yaw_approx, 2),
                "pitch_deg": round(pitch_approx, 2),
                "roll_deg": round(roll_approx, 2),
                "source": "geometric_landmark_approximation",
            }
        except Exception:
            return None

    @staticmethod
    def _compute_single_eye_metrics(
        points: List[Any],
        contour_indices: List[int],
        corner_pair: Tuple[int, int],
        lid_pair: Tuple[int, int],
        iris_indices: List[int],
    ) -> Dict[str, Any]:
        if len(points) <= max(contour_indices):
            return {
                "eye_detected": False,
                "iris_detected": False,
                "contour_landmarks": [],
                "iris_landmarks": [],
                "iris_centre": None,
                "horizontal_ratio": None,
                "vertical_ratio": None,
            }

        contour_lms = [
            {
                "index": idx,
                "x": round(float(points[idx].x), 5),
                "y": round(float(points[idx].y), 5),
                "z": round(float(points[idx].z), 5),
            }
            for idx in contour_indices
        ]

        xs = [float(points[idx].x) for idx in corner_pair]
        ys = [float(points[idx].y) for idx in lid_pair]
        eye_min_x, eye_max_x = min(xs), max(xs)
        eye_min_y, eye_max_y = min(ys), max(ys)
        eye_width = eye_max_x - eye_min_x
        eye_height = eye_max_y - eye_min_y

        if len(points) <= max(iris_indices):
            return {
                "eye_detected": True,
                "iris_detected": False,
                "contour_landmarks": contour_lms,
                "iris_landmarks": [],
                "iris_centre": None,
                "horizontal_ratio": None,
                "vertical_ratio": None,
                "eye_width_norm": round(eye_width, 5),
                "eye_height_norm": round(eye_height, 5),
            }

        iris_lms = [
            {
                "index": idx,
                "x": round(float(points[idx].x), 5),
                "y": round(float(points[idx].y), 5),
                "z": round(float(points[idx].z), 5),
            }
            for idx in iris_indices
        ]
        cx = float(np.mean([float(points[idx].x) for idx in iris_indices]))
        cy = float(np.mean([float(points[idx].y) for idx in iris_indices]))
        cz = float(np.mean([float(points[idx].z) for idx in iris_indices]))

        h_ratio: Optional[float] = None
        v_ratio: Optional[float] = None
        if eye_width > 1e-4:
            h_ratio = round(float(np.clip((cx - eye_min_x) / eye_width, 0.0, 1.0)), 4)
        if eye_height > 1e-4:
            v_ratio = round(float(np.clip((cy - eye_min_y) / eye_height, 0.0, 1.0)), 4)

        return {
            "eye_detected": True,
            "iris_detected": True,
            "contour_landmarks": contour_lms,
            "iris_landmarks": iris_lms,
            "iris_centre": {"x": round(cx, 5), "y": round(cy, 5), "z": round(cz, 5)},
            "horizontal_ratio": h_ratio,
            "vertical_ratio": v_ratio,
            "eye_width_norm": round(eye_width, 5),
            "eye_height_norm": round(eye_height, 5),
        }

    @staticmethod
    def _classify_relative_direction(
        h_ratio: Optional[float],
        v_ratio: Optional[float],
    ) -> Optional[str]:
        if h_ratio is None and v_ratio is None:
            return None

        h_dir = "center"
        if h_ratio is not None:
            if h_ratio < 0.42:
                h_dir = "left"
            elif h_ratio > 0.58:
                h_dir = "right"

        v_dir = "center"
        if v_ratio is not None:
            if v_ratio < 0.40:
                v_dir = "up"
            elif v_ratio > 0.60:
                v_dir = "down"

        if h_dir == "center" and v_dir == "center":
            return "center"
        if v_dir == "center":
            return h_dir
        if h_dir == "center":
            return v_dir
        return f"{v_dir}-{h_dir}"

    @classmethod
    def fit_screen_gaze_calibration(
        cls,
        calibration_samples: List[Dict[str, float]],
    ) -> Dict[str, Any]:
        """
        Fit an optional Ridge linear mapping from observed eye-gaze + head-pose features
        [horizontal_ratio, vertical_ratio, yaw_deg, pitch_deg] to normalized screen (x, y) in [0, 1].
        Requires at least 4 valid calibration target samples.
        """
        valid_rows = []
        targets = []
        for sample in calibration_samples:
            hr = sample.get("horizontal_ratio")
            vr = sample.get("vertical_ratio")
            sx = sample.get("screen_x")
            sy = sample.get("screen_y")
            if hr is None or vr is None or sx is None or sy is None:
                continue
            yaw = float(sample.get("yaw_deg", 0.0) or 0.0)
            pitch = float(sample.get("pitch_deg", 0.0) or 0.0)
            valid_rows.append([float(hr), float(vr), yaw, pitch])
            targets.append([float(sx), float(sy)])

        if len(valid_rows) < 4:
            return {
                "is_calibrated": False,
                "status": "insufficient_calibration_points",
                "message": "At least 4 valid calibration samples are required for screen-gaze calibration.",
                "sample_count": len(valid_rows),
            }

        X = np.asarray(valid_rows, dtype=float)
        Y = np.asarray(targets, dtype=float)
        reg_x = Ridge(alpha=0.1).fit(X, Y[:, 0])
        reg_y = Ridge(alpha=0.1).fit(X, Y[:, 1])

        pred_x = np.clip(reg_x.predict(X), 0.0, 1.0)
        pred_y = np.clip(reg_y.predict(X), 0.0, 1.0)
        rmse = float(np.sqrt(np.mean((pred_x - Y[:, 0]) ** 2 + (pred_y - Y[:, 1]) ** 2)))

        return {
            "is_calibrated": True,
            "status": "calibrated",
            "sample_count": len(valid_rows),
            "fit_rmse_normalized": round(rmse, 4),
            "x_coef": [float(v) for v in reg_x.coef_],
            "x_intercept": float(reg_x.intercept_),
            "y_coef": [float(v) for v in reg_y.coef_],
            "y_intercept": float(reg_y.intercept_),
        }

    @staticmethod
    def _apply_screen_calibration(
        calibration: Optional[Dict[str, Any]],
        h_ratio: Optional[float],
        v_ratio: Optional[float],
        head_pose: Optional[Dict[str, float]],
    ) -> Optional[Dict[str, float]]:
        if not calibration or not calibration.get("is_calibrated"):
            return None
        if h_ratio is None or v_ratio is None:
            return None
        yaw = float((head_pose or {}).get("yaw_deg", 0.0) or 0.0)
        pitch = float((head_pose or {}).get("pitch_deg", 0.0) or 0.0)
        feat = np.array([float(h_ratio), float(v_ratio), yaw, pitch], dtype=float)
        sx = float(np.dot(np.asarray(calibration["x_coef"], dtype=float), feat) + calibration["x_intercept"])
        sy = float(np.dot(np.asarray(calibration["y_coef"], dtype=float), feat) + calibration["y_intercept"])
        return {
            "screen_x": round(float(np.clip(sx, 0.0, 1.0)), 4),
            "screen_y": round(float(np.clip(sy, 0.0, 1.0)), 4),
        }

    @classmethod
    def _analyze_temporal_gaze_dynamics(
        cls,
        per_frame: List[Dict[str, Any]],
        effective_sampling_fps: float,
        iris_coverage_pct: float,
    ) -> Dict[str, Any]:
        transitions: List[Dict[str, Any]] = []
        prev_valid: Optional[Dict[str, Any]] = None

        for rec in per_frame:
            h_r = rec.get("binocular_horizontal_ratio")
            v_r = rec.get("binocular_vertical_ratio")
            if h_r is None or v_r is None:
                continue

            if prev_valid is not None:
                dt = float(rec["timestamp_sec"]) - float(prev_valid["timestamp_sec"])
                if dt > 1e-6:
                    dh = float(h_r) - float(prev_valid["binocular_horizontal_ratio"])
                    dv = float(v_r) - float(prev_valid["binocular_vertical_ratio"])
                    delta = math.sqrt(dh * dh + dv * dv)
                    vel = delta / dt
                    transitions.append({
                        "from_frame": prev_valid["frame_index"],
                        "to_frame": rec["frame_index"],
                        "start_sec": prev_valid["timestamp_sec"],
                        "end_sec": rec["timestamp_sec"],
                        "dt_sec": round(dt, 4),
                        "delta_gaze": round(delta, 5),
                        "gaze_velocity_per_sec": round(vel, 5),
                    })
            prev_valid = rec

        quality_permits = (
            effective_sampling_fps >= cls.MIN_SAMPLING_FPS_FOR_DYNAMICS
            and iris_coverage_pct >= cls.MIN_IRIS_COVERAGE_FOR_DYNAMICS
            and len(transitions) >= cls.MIN_TRANSITIONS_FOR_DYNAMICS
        )

        if not quality_permits:
            return {
                "quality_permits_estimation": False,
                "status_reason": (
                    "Sampling rate, iris detection coverage, or consecutive transition count "
                    "is insufficient for reliable fixation-like or rapid-shift estimation."
                ),
                "consecutive_valid_transitions": len(transitions),
                "mean_gaze_change": round(float(np.mean([t["delta_gaze"] for t in transitions])), 5) if transitions else None,
                "mean_gaze_velocity_per_sec": round(float(np.mean([t["gaze_velocity_per_sec"] for t in transitions])), 5) if transitions else None,
                "transitions": transitions,
                "fixation_like_periods": [],
                "rapid_gaze_shifts": [],
            }

        fixation_like_periods: List[Dict[str, Any]] = []
        rapid_gaze_shifts: List[Dict[str, Any]] = []

        current_fix_start: Optional[float] = None
        current_fix_end: Optional[float] = None
        current_fix_frames: int = 0

        for tr in transitions:
            is_stable = tr["delta_gaze"] <= 0.035
            is_rapid = tr["gaze_velocity_per_sec"] >= 0.25 or tr["delta_gaze"] >= 0.06

            if is_stable:
                if current_fix_start is None:
                    current_fix_start = float(tr["start_sec"])
                    current_fix_frames = 2
                else:
                    current_fix_frames += 1
                current_fix_end = float(tr["end_sec"])
            else:
                if current_fix_start is not None and current_fix_end is not None:
                    dur = current_fix_end - current_fix_start
                    if dur >= 0.25:
                        fixation_like_periods.append({
                            "start_sec": round(current_fix_start, 4),
                            "end_sec": round(current_fix_end, 4),
                            "duration_sec": round(dur, 4),
                            "sample_count": current_fix_frames,
                        })
                current_fix_start = None
                current_fix_end = None
                current_fix_frames = 0

            if is_rapid:
                rapid_gaze_shifts.append(tr)

        if current_fix_start is not None and current_fix_end is not None:
            dur = current_fix_end - current_fix_start
            if dur >= 0.25:
                fixation_like_periods.append({
                    "start_sec": round(current_fix_start, 4),
                    "end_sec": round(current_fix_end, 4),
                    "duration_sec": round(dur, 4),
                    "sample_count": current_fix_frames,
                })

        return {
            "quality_permits_estimation": True,
            "status_reason": "Sampling rate and iris coverage met minimum thresholds for coarse temporal gaze dynamics.",
            "consecutive_valid_transitions": len(transitions),
            "mean_gaze_change": round(float(np.mean([t["delta_gaze"] for t in transitions])), 5),
            "mean_gaze_velocity_per_sec": round(float(np.mean([t["gaze_velocity_per_sec"] for t in transitions])), 5),
            "transitions": transitions,
            "fixation_like_periods": fixation_like_periods,
            "rapid_gaze_shifts": rapid_gaze_shifts,
        }

    @classmethod
    def analyze_video(
        cls,
        file_path: Union[str, Path],
        sample_fps: float = 5.0,
        max_frames: int = 150,
        calibration: Optional[Dict[str, Any]] = None,
        min_duration_sec: Optional[float] = None,
        max_duration_sec: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Execute independent MediaPipe Face Landmarker eye-gaze technical observations
        on a video validated via Phase 1 VideoInputProcessor.
        """
        extraction = VideoInputProcessor.extract_frames(
            file_path=file_path,
            sample_fps=sample_fps,
            max_frames=max_frames,
            color_mode="rgb",
            min_duration_sec=min_duration_sec,
            max_duration_sec=max_duration_sec,
        )

        if not extraction.get("is_valid") or not extraction.get("frames"):
            return {
                "status": "failed",
                "pipeline_version": cls.PIPELINE_VERSION,
                "frame_information": {
                    "file_info": extraction.get("file_info", {}),
                    "video_metadata": extraction.get("video_metadata", {}),
                },
                "eye_gaze_summary": {
                    "frames_analyzed": 0,
                    "face_detected_frames": 0,
                    "eye_landmarks_detected_frames": 0,
                    "iris_detected_frames": 0,
                    "mean_horizontal_ratio": None,
                    "mean_vertical_ratio": None,
                },
                "temporal_gaze_dynamics": {
                    "quality_permits_estimation": False,
                    "fixation_like_periods": [],
                    "rapid_gaze_shifts": [],
                    "transitions": [],
                },
                "screen_gaze_estimation": {
                    "calibration_applied": bool(calibration and calibration.get("is_calibrated")),
                    "estimated_screen_points": [],
                },
                "missing_and_confidence": {
                    "missing_face_frames": 0,
                    "missing_eye_frames": 0,
                    "missing_iris_frames": 0,
                    "missing_face_percentage": 100.0,
                    "missing_iris_percentage": 100.0,
                    "mean_landmark_visibility": None,
                    "mean_landmark_presence": None,
                },
                "per_frame": [],
                "processing_errors": [{
                    "stage": "video_input_validation",
                    "error_code": extraction.get("error_code", "VIDEO_VALIDATION_FAILED"),
                    "message": extraction.get("message", "Video decoding or validation failed."),
                }],
                "ethical_safeguards": cls.get_ethical_safeguards(),
            }

        face_model_path = cls.get_model_path()
        if not face_model_path.is_file():
            return {
                "status": "failed",
                "pipeline_version": cls.PIPELINE_VERSION,
                "processing_errors": [{
                    "stage": "model_loading",
                    "error_code": "FACE_MODEL_MISSING",
                    "message": f"MediaPipe Face Landmarker model missing: {face_model_path}",
                }],
                "per_frame": [],
                "ethical_safeguards": cls.get_ethical_safeguards(),
            }

        frames_rgb: List[np.ndarray] = extraction["frames"]
        timestamps_sec: List[float] = extraction["timestamps_sec"]
        n_frames = len(frames_rgb)
        duration_sec = float(extraction["video_metadata"].get("duration_seconds") or 0.0)
        effective_sampling_fps = (n_frames / duration_sec) if duration_sec > 0 else float(sample_fps)

        face_options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(face_model_path)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.35,
            min_face_presence_confidence=0.35,
            min_tracking_confidence=0.35,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=True,
        )

        per_frame: List[Dict[str, Any]] = []
        processing_errors: List[Dict[str, Any]] = []
        timestamps_ms_list: List[int] = []

        face_detected_frames = 0
        eye_detected_frames = 0
        iris_detected_frames = 0
        left_iris_frames = 0
        right_iris_frames = 0

        vis_scores: List[float] = []
        pres_scores: List[float] = []
        h_ratios_all: List[float] = []
        v_ratios_all: List[float] = []
        screen_points: List[Dict[str, Any]] = []

        last_timestamp_ms = -1

        with mp.tasks.vision.FaceLandmarker.create_from_options(face_options) as face_detector:
            for idx, rgb_frame in enumerate(frames_rgb):
                ts_sec = float(timestamps_sec[idx])
                raw_ts_ms = int(round(ts_sec * 1000.0))
                timestamp_ms = max(raw_ts_ms, last_timestamp_ms + 1)
                last_timestamp_ms = timestamp_ms
                timestamps_ms_list.append(timestamp_ms)

                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                frame_rec: Dict[str, Any] = {
                    "frame_index": idx,
                    "timestamp_sec": ts_sec,
                    "timestamp_ms": timestamp_ms,
                    "face_detected": False,
                    "left_eye": None,
                    "right_eye": None,
                    "binocular_horizontal_ratio": None,
                    "binocular_vertical_ratio": None,
                    "relative_gaze_direction": None,
                    "head_pose": None,
                    "screen_gaze_estimate": None,
                }

                try:
                    res = face_detector.detect_for_video(mp_image, timestamp_ms)
                    if res.face_landmarks and len(res.face_landmarks) > 0:
                        points = res.face_landmarks[0]
                        face_detected_frames += 1
                        frame_rec["face_detected"] = True

                        # Collect visibility/presence confidence where populated
                        for lm in points:
                            vis = getattr(lm, "visibility", None)
                            pres = getattr(lm, "presence", None)
                            if vis is not None and float(vis) > 0:
                                vis_scores.append(float(vis))
                            if pres is not None and float(pres) > 0:
                                pres_scores.append(float(pres))

                        left_eye = cls._compute_single_eye_metrics(
                            points,
                            cls.LEFT_EYE_CONTOUR,
                            cls.LEFT_EYE_CORNERS,
                            cls.LEFT_EYE_LIDS,
                            cls.LEFT_IRIS,
                        )
                        right_eye = cls._compute_single_eye_metrics(
                            points,
                            cls.RIGHT_EYE_CONTOUR,
                            cls.RIGHT_EYE_CORNERS,
                            cls.RIGHT_EYE_LIDS,
                            cls.RIGHT_IRIS,
                        )
                        frame_rec["left_eye"] = left_eye
                        frame_rec["right_eye"] = right_eye

                        if left_eye["eye_detected"] or right_eye["eye_detected"]:
                            eye_detected_frames += 1
                        if left_eye["iris_detected"]:
                            left_iris_frames += 1
                        if right_eye["iris_detected"]:
                            right_iris_frames += 1
                        if left_eye["iris_detected"] or right_eye["iris_detected"]:
                            iris_detected_frames += 1

                        hrs = [v for v in (left_eye["horizontal_ratio"], right_eye["horizontal_ratio"]) if v is not None]
                        vrs = [v for v in (left_eye["vertical_ratio"], right_eye["vertical_ratio"]) if v is not None]
                        bin_h = round(float(np.mean(hrs)), 4) if hrs else None
                        bin_v = round(float(np.mean(vrs)), 4) if vrs else None
                        frame_rec["binocular_horizontal_ratio"] = bin_h
                        frame_rec["binocular_vertical_ratio"] = bin_v
                        frame_rec["relative_gaze_direction"] = cls._classify_relative_direction(bin_h, bin_v)

                        if bin_h is not None:
                            h_ratios_all.append(bin_h)
                        if bin_v is not None:
                            v_ratios_all.append(bin_v)

                        # Head pose
                        head_pose = None
                        if getattr(res, "facial_transformation_matrixes", None) and len(res.facial_transformation_matrixes) > 0:
                            head_pose = cls._extract_head_pose_from_matrix(res.facial_transformation_matrixes[0])
                        if head_pose is None:
                            head_pose = cls._extract_head_pose_geometric(points)
                        frame_rec["head_pose"] = head_pose

                        screen_est = cls._apply_screen_calibration(calibration, bin_h, bin_v, head_pose)
                        frame_rec["screen_gaze_estimate"] = screen_est
                        if screen_est is not None:
                            screen_points.append({
                                "frame_index": idx,
                                "timestamp_sec": ts_sec,
                                **screen_est,
                            })
                except Exception as exc:
                    processing_errors.append({
                        "stage": "mediapipe_face_landmarker",
                        "frame_index": idx,
                        "timestamp_ms": timestamp_ms,
                        "message": str(exc),
                    })

                per_frame.append(frame_rec)

        iris_coverage_pct = round(iris_detected_frames / n_frames * 100, 2) if n_frames else 0.0
        temporal_dynamics = cls._analyze_temporal_gaze_dynamics(
            per_frame=per_frame,
            effective_sampling_fps=effective_sampling_fps,
            iris_coverage_pct=iris_coverage_pct,
        )

        missing_face_frames = n_frames - face_detected_frames
        missing_eye_frames = n_frames - eye_detected_frames
        missing_iris_frames = n_frames - iris_detected_frames

        return {
            "status": "completed",
            "pipeline_version": cls.PIPELINE_VERSION,
            "frame_information": {
                "file_info": extraction["file_info"],
                "video_metadata": extraction["video_metadata"],
                "frames_analyzed": n_frames,
                "effective_sampling_fps": round(effective_sampling_fps, 2),
                "timestamps_sec": timestamps_sec,
                "timestamps_ms": timestamps_ms_list,
                "timestamps_strictly_increasing": all(
                    timestamps_ms_list[i] > timestamps_ms_list[i - 1]
                    for i in range(1, len(timestamps_ms_list))
                ),
            },
            "eye_gaze_summary": {
                "frames_analyzed": n_frames,
                "face_detected_frames": face_detected_frames,
                "eye_landmarks_detected_frames": eye_detected_frames,
                "iris_detected_frames": iris_detected_frames,
                "left_iris_detected_frames": left_iris_frames,
                "right_iris_detected_frames": right_iris_frames,
                "iris_detection_coverage_percent": iris_coverage_pct,
                "mean_horizontal_ratio": round(float(np.mean(h_ratios_all)), 4) if h_ratios_all else None,
                "mean_vertical_ratio": round(float(np.mean(v_ratios_all)), 4) if v_ratios_all else None,
            },
            "temporal_gaze_dynamics": temporal_dynamics,
            "screen_gaze_estimation": {
                "calibration_applied": bool(calibration and calibration.get("is_calibrated")),
                "calibration_fit_rmse_normalized": (
                    calibration.get("fit_rmse_normalized")
                    if calibration and calibration.get("is_calibrated") else None
                ),
                "estimated_screen_points": screen_points,
            },
            "missing_and_confidence": {
                "missing_face_frames": missing_face_frames,
                "missing_eye_frames": missing_eye_frames,
                "missing_iris_frames": missing_iris_frames,
                "missing_face_percentage": round(missing_face_frames / n_frames * 100, 2) if n_frames else 100.0,
                "missing_eye_percentage": round(missing_eye_frames / n_frames * 100, 2) if n_frames else 100.0,
                "missing_iris_percentage": round(missing_iris_frames / n_frames * 100, 2) if n_frames else 100.0,
                "mean_landmark_visibility": round(float(np.mean(vis_scores)), 4) if vis_scores else None,
                "mean_landmark_presence": round(float(np.mean(pres_scores)), 4) if pres_scores else None,
            },
            "per_frame": per_frame,
            "processing_errors": processing_errors,
            "ethical_safeguards": cls.get_ethical_safeguards(),
        }
