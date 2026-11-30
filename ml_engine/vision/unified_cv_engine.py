from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import cv2
import mediapipe as mp
import numpy as np

from ml_engine.config import get_vision_models_dir
from ml_engine.vision.gesture_analyzer import GestureAnalyzer
from ml_engine.vision.object_detector import ObjectDetector
from ml_engine.vision.video_input import VideoInputProcessor


class UnifiedCVEngine:
    """
    Phase 2 Unified Computer Vision Engine.

    Processes OpenCV-validated video frames across:
      1. MediaPipe Pose Landmarker (33 body landmarks + visibility & presence)
      2. MediaPipe Hand Landmarker (21 landmarks per hand + handedness & confidence + wrist/fingertip motion)
      3. YOLO11n Person & Object Detection + Temporal Tracking (separated person vs object detections)

    STRICT ETHICAL & SCIENTIFIC SAFEGUARDS:
      - Does NOT run facial autism inference or facial emotion recognition.
      - Does NOT produce autism risk scores or percentages.
      - Does NOT treat general YOLO object/person detections as clinical findings.
      - Never invents coordinates or synthetic behavioral data when detections are absent or video fails.
    """

    PIPELINE_VERSION = "cv-unified-v2.0"
    MODEL_DIR = Path(__file__).resolve().parent / "models"
    _DEFAULT_POSE_MODEL_PATH = MODEL_DIR / "pose_landmarker_lite.task"
    _DEFAULT_HAND_MODEL_PATH = MODEL_DIR / "hand_landmarker.task"
    _DEFAULT_YOLO_MODEL_PATH = MODEL_DIR / "yolo11n.pt"
    POSE_MODEL_PATH = _DEFAULT_POSE_MODEL_PATH
    HAND_MODEL_PATH = _DEFAULT_HAND_MODEL_PATH
    YOLO_MODEL_PATH = _DEFAULT_YOLO_MODEL_PATH

    @classmethod
    def get_pose_model_path(cls) -> Path:
        if cls.POSE_MODEL_PATH != cls._DEFAULT_POSE_MODEL_PATH:
            return Path(cls.POSE_MODEL_PATH)
        return get_vision_models_dir() / "pose_landmarker_lite.task"

    @classmethod
    def get_hand_model_path(cls) -> Path:
        if cls.HAND_MODEL_PATH != cls._DEFAULT_HAND_MODEL_PATH:
            return Path(cls.HAND_MODEL_PATH)
        return get_vision_models_dir() / "hand_landmarker.task"

    @classmethod
    def get_yolo_model_path(cls) -> Path:
        if cls.YOLO_MODEL_PATH != cls._DEFAULT_YOLO_MODEL_PATH:
            return Path(cls.YOLO_MODEL_PATH)
        return ObjectDetector.get_model_path()

    @classmethod
    def get_ethical_safeguards(cls) -> Dict[str, Any]:
        return {
            "facial_autism_inference_attempted": False,
            "facial_emotion_recognition_used": False,
            "facial_appearance_or_attractiveness_evaluated": False,
            "photograph_autism_classification_attempted": False,
            "autism_risk_score_generated": False,
            "autism_severity_percentage_generated": False,
            "webcam_infrared_equivalence_claimed": False,
            "yolo_clinical_interpretation_performed": False,
            "yolo_model_purpose": "general_person_and_object_detection_only",
            "single_frame_interpretation_performed": False,
            "diagnostic_claim_made": False,
            "compliance_statement": (
                "Outputs represent technical visual observations only (body/hand landmarks, "
                "person/object detections, and temporal tracking metrics). No facial diagnosis, "
                "emotion recognition, or autism classification is performed."
            ),
        }

    @classmethod
    def _empty_failed_response(
        cls,
        errors: List[Dict[str, Any]],
        frame_information: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        return {
            "status": "failed",
            "pipeline_version": cls.PIPELINE_VERSION,
            "frame_information": frame_information or {},
            "pose_landmarks": {
                "detected_frames": 0,
                "total_landmarks_per_pose": 33,
                "detection_coverage_percent": 0.0,
                "per_frame": [],
            },
            "hand_landmarks": {
                "detected_frames": 0,
                "total_hands_detected": 0,
                "total_landmarks_per_hand": 21,
                "detection_coverage_percent": 0.0,
                "movement_trajectories": {
                    "tracked_transitions_count": 0,
                    "mean_wrist_displacement": None,
                    "max_wrist_displacement": None,
                    "mean_wrist_speed_per_sec": None,
                    "mean_fingertip_displacements": {},
                    "mean_fingertip_speeds_per_sec": {},
                    "step_records": [],
                },
                "per_frame": [],
            },
            "handedness": {
                "left_detections": 0,
                "right_detections": 0,
                "unknown_detections": 0,
                "per_frame_summary": [],
            },
            "person_detections": {
                "frames_with_person": 0,
                "detection_coverage_percent": 0.0,
                "total_detections": 0,
                "unique_track_count": 0,
                "mean_confidence": None,
                "tracks": [],
                "per_frame": [],
            },
            "object_detections": {
                "frames_with_objects": 0,
                "detection_coverage_percent": 0.0,
                "total_detections": 0,
                "unique_track_count": 0,
                "categories_detected": [],
                "category_detection_counts": {},
                "mean_confidence": None,
                "tracks": [],
                "per_frame": [],
            },
            "tracking_confidence": {
                "mean_pose_visibility": None,
                "mean_pose_presence": None,
                "mean_hand_confidence": None,
                "mean_person_confidence": None,
                "mean_object_confidence": None,
                "overall_tracking_status": "failed",
            },
            "missing_landmark_information": {
                "frames_analyzed": 0,
                "pose_missing_frames": 0,
                "pose_missing_percentage": 100.0,
                "hand_missing_frames": 0,
                "hand_missing_percentage": 100.0,
                "person_missing_frames": 0,
                "person_missing_percentage": 100.0,
                "empty_detection_frames": 0,
            },
            "processing_errors": errors,
            "ethical_safeguards": cls.get_ethical_safeguards(),
        }

    @classmethod
    def analyze_video(
        cls,
        file_path: Union[str, Path],
        sample_fps: float = 5.0,
        max_frames: int = 150,
        yolo_conf: float = 0.30,
        min_duration_sec: Optional[float] = None,
        max_duration_sec: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Execute unified OpenCV + MediaPipe Pose/Hand + YOLO11n detection and temporal tracking
        on a video file validated via Phase 1 VideoInputProcessor.
        """
        extraction = VideoInputProcessor.extract_frames(
            file_path=file_path,
            sample_fps=sample_fps,
            max_frames=max_frames,
            color_mode="bgr",
            min_duration_sec=min_duration_sec,
            max_duration_sec=max_duration_sec,
        )

        if not extraction.get("is_valid") or not extraction.get("frames"):
            return cls._empty_failed_response(
                errors=[{
                    "stage": "video_input_validation",
                    "error_code": extraction.get("error_code", "VIDEO_VALIDATION_FAILED"),
                    "message": extraction.get("message", "Video decoding or validation failed."),
                }],
                frame_information={
                    "file_info": extraction.get("file_info", {}),
                    "video_metadata": extraction.get("video_metadata", {}),
                    "frame_tracking": extraction.get("frame_tracking", {}),
                    "quality_metrics": extraction.get("quality_metrics"),
                },
            )

        pose_model_path = cls.get_pose_model_path()
        hand_model_path = cls.get_hand_model_path()
        yolo_model_path = cls.get_yolo_model_path()

        for model_name, model_path in [
            ("pose_landmarker_lite.task", pose_model_path),
            ("hand_landmarker.task", hand_model_path),
            ("yolo11n.pt", yolo_model_path),
        ]:
            if not model_path.is_file():
                return cls._empty_failed_response(
                    errors=[{
                        "stage": "model_loading",
                        "error_code": "MODEL_ASSET_MISSING",
                        "message": f"Required model file missing: {model_name} at {model_path}",
                    }]
                )

        frames_bgr: List[np.ndarray] = extraction["frames"]
        timestamps_sec: List[float] = extraction["timestamps_sec"]
        n_frames = len(frames_bgr)

        processing_errors: List[Dict[str, Any]] = []
        pose_per_frame: List[Dict[str, Any]] = []
        hand_per_frame: List[Dict[str, Any]] = []
        handedness_per_frame: List[Dict[str, Any]] = []
        timestamps_ms_list: List[int] = []

        pose_detected_frames = 0
        hand_detected_frames = 0
        total_hands_detected = 0

        pose_visibilities: List[float] = []
        pose_presences: List[float] = []
        hand_confidences: List[float] = []

        left_count = 0
        right_count = 0
        unknown_hand_count = 0

        # 1. Run YOLO11n person + object detection & temporal tracking before MediaPipe
        # LiteRT XNNPACK initialization (avoids PyTorch Conv+BN fusion conflict on macOS).
        yolo_res = ObjectDetector.detect_and_track_frames(
            frames_bgr=frames_bgr,
            timestamps_sec=timestamps_sec,
            conf=yolo_conf,
        )
        processing_errors.extend(yolo_res.get("processing_errors", []))

        pose_options = mp.tasks.vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(pose_model_path)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.35,
            min_pose_presence_confidence=0.35,
            min_tracking_confidence=0.35,
        )
        hand_options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(hand_model_path)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.25,
            min_hand_presence_confidence=0.25,
            min_tracking_confidence=0.25,
        )

        last_timestamp_ms = -1

        with (
            mp.tasks.vision.PoseLandmarker.create_from_options(pose_options) as pose_detector,
            mp.tasks.vision.HandLandmarker.create_from_options(hand_options) as hand_detector,
        ):
            for idx, bgr_frame in enumerate(frames_bgr):
                ts_sec = float(timestamps_sec[idx])
                raw_ts_ms = int(round(ts_sec * 1000.0))
                timestamp_ms = max(raw_ts_ms, last_timestamp_ms + 1)
                last_timestamp_ms = timestamp_ms
                timestamps_ms_list.append(timestamp_ms)

                rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

                # 1. MediaPipe Pose (33 landmarks)
                pose_entry: Dict[str, Any] = {
                    "frame_index": idx,
                    "timestamp_sec": ts_sec,
                    "timestamp_ms": timestamp_ms,
                    "detected": False,
                    "landmarks": [],
                }
                try:
                    pose_res = pose_detector.detect_for_video(mp_image, timestamp_ms)
                    if pose_res.pose_landmarks and len(pose_res.pose_landmarks) > 0:
                        raw_lms = pose_res.pose_landmarks[0]
                        lms = []
                        for lm_idx, lm in enumerate(raw_lms):
                            vis = float(getattr(lm, "visibility", 0.0) or 0.0)
                            pres = float(getattr(lm, "presence", 0.0) or 0.0)
                            pose_visibilities.append(vis)
                            pose_presences.append(pres)
                            lms.append({
                                "index": lm_idx,
                                "x": round(float(lm.x), 5),
                                "y": round(float(lm.y), 5),
                                "z": round(float(lm.z), 5),
                                "visibility": round(vis, 4),
                                "presence": round(pres, 4),
                            })
                        pose_entry["detected"] = True
                        pose_entry["landmarks"] = lms
                        pose_detected_frames += 1
                except Exception as exc:
                    processing_errors.append({
                        "stage": "mediapipe_pose",
                        "frame_index": idx,
                        "timestamp_ms": timestamp_ms,
                        "message": str(exc),
                    })
                pose_per_frame.append(pose_entry)

                # 2. MediaPipe Hands (21 landmarks per hand + handedness)
                hand_entry: Dict[str, Any] = {
                    "frame_index": idx,
                    "timestamp_sec": ts_sec,
                    "timestamp_ms": timestamp_ms,
                    "detected_hands_count": 0,
                    "hands": [],
                }
                frame_handedness_list: List[Dict[str, Any]] = []
                try:
                    hand_res = hand_detector.detect_for_video(mp_image, timestamp_ms)
                    if hand_res.hand_landmarks:
                        hand_detected_frames += 1
                        hands_list = []
                        for h_idx, h_lms in enumerate(hand_res.hand_landmarks):
                            total_hands_detected += 1
                            label = "Unknown"
                            conf = 0.0
                            if (
                                hand_res.handedness
                                and h_idx < len(hand_res.handedness)
                                and len(hand_res.handedness[h_idx]) > 0
                            ):
                                cat = hand_res.handedness[h_idx][0]
                                label = str(getattr(cat, "category_name", "Unknown") or "Unknown")
                                conf = float(getattr(cat, "score", 0.0) or 0.0)

                            if label.lower() == "left":
                                left_count += 1
                            elif label.lower() == "right":
                                right_count += 1
                            else:
                                unknown_hand_count += 1

                            hand_confidences.append(conf)
                            lm_dicts = [
                                {
                                    "index": lm_i,
                                    "x": round(float(lm.x), 5),
                                    "y": round(float(lm.y), 5),
                                    "z": round(float(lm.z), 5),
                                }
                                for lm_i, lm in enumerate(h_lms)
                            ]
                            hands_list.append({
                                "hand_index": h_idx,
                                "handedness": label,
                                "confidence": round(conf, 4),
                                "landmarks": lm_dicts,
                            })
                            frame_handedness_list.append({
                                "hand_index": h_idx,
                                "handedness": label,
                                "confidence": round(conf, 4),
                            })

                        hand_entry["detected_hands_count"] = len(hands_list)
                        hand_entry["hands"] = hands_list
                except Exception as exc:
                    processing_errors.append({
                        "stage": "mediapipe_hands",
                        "frame_index": idx,
                        "timestamp_ms": timestamp_ms,
                        "message": str(exc),
                    })
                hand_per_frame.append(hand_entry)
                handedness_per_frame.append({
                    "frame_index": idx,
                    "timestamp_sec": ts_sec,
                    "hands": frame_handedness_list,
                })

        # 3. Hand wrist + fingertip temporal trajectory calculations
        hand_trajectories = GestureAnalyzer.compute_hand_trajectories(hand_per_frame)

        person_det = yolo_res["person_detections"]
        object_det = yolo_res["object_detections"]

        # 5. Missing landmark & empty frame statistics
        pose_missing_frames = n_frames - pose_detected_frames
        hand_missing_frames = n_frames - hand_detected_frames
        person_missing_frames = n_frames - int(person_det.get("frames_with_person", 0))

        empty_detection_frames = 0
        person_pf = person_det.get("per_frame", [])
        object_pf = object_det.get("per_frame", [])
        for i in range(n_frames):
            has_pose = pose_per_frame[i]["detected"]
            has_hand = hand_per_frame[i]["detected_hands_count"] > 0
            has_person = person_pf[i]["detected_count"] > 0 if i < len(person_pf) else False
            has_obj = object_pf[i]["detected_count"] > 0 if i < len(object_pf) else False
            if not (has_pose or has_hand or has_person or has_obj):
                empty_detection_frames += 1

        pose_cov = round(pose_detected_frames / n_frames * 100, 2) if n_frames else 0.0
        hand_cov = round(hand_detected_frames / n_frames * 100, 2) if n_frames else 0.0

        mean_pose_vis = round(float(np.mean(pose_visibilities)), 4) if pose_visibilities else None
        mean_pose_pres = round(float(np.mean(pose_presences)), 4) if pose_presences else None
        mean_hand_conf = round(float(np.mean(hand_confidences)), 4) if hand_confidences else None
        mean_person_conf = person_det.get("mean_confidence")
        mean_obj_conf = object_det.get("mean_confidence")

        if pose_detected_frames == 0 and hand_detected_frames == 0 and person_det.get("total_detections", 0) == 0:
            tracking_status = "no_human_or_object_detections"
        elif pose_cov >= 70.0 or person_det.get("detection_coverage_percent", 0.0) >= 70.0:
            tracking_status = "adequate_tracking"
        else:
            tracking_status = "partial_tracking"

        return {
            "status": "completed",
            "pipeline_version": cls.PIPELINE_VERSION,
            "frame_information": {
                "file_info": extraction["file_info"],
                "video_metadata": extraction["video_metadata"],
                "quality_metrics": extraction["quality_metrics"],
                "frame_tracking": extraction["frame_tracking"],
                "sampling_fps_requested": sample_fps,
                "frames_analyzed": n_frames,
                "timestamps_sec": timestamps_sec,
                "timestamps_ms": timestamps_ms_list,
                "timestamps_strictly_increasing": all(
                    timestamps_ms_list[i] > timestamps_ms_list[i - 1]
                    for i in range(1, len(timestamps_ms_list))
                ),
            },
            "pose_landmarks": {
                "detected_frames": pose_detected_frames,
                "total_landmarks_per_pose": 33,
                "detection_coverage_percent": pose_cov,
                "per_frame": pose_per_frame,
            },
            "hand_landmarks": {
                "detected_frames": hand_detected_frames,
                "total_hands_detected": total_hands_detected,
                "total_landmarks_per_hand": 21,
                "detection_coverage_percent": hand_cov,
                "movement_trajectories": hand_trajectories,
                "per_frame": hand_per_frame,
            },
            "handedness": {
                "left_detections": left_count,
                "right_detections": right_count,
                "unknown_detections": unknown_hand_count,
                "per_frame_summary": handedness_per_frame,
            },
            "person_detections": person_det,
            "object_detections": object_det,
            "tracking_confidence": {
                "mean_pose_visibility": mean_pose_vis,
                "mean_pose_presence": mean_pose_pres,
                "mean_hand_confidence": mean_hand_conf,
                "mean_person_confidence": mean_person_conf,
                "mean_object_confidence": mean_obj_conf,
                "tracking_method": yolo_res.get("tracking_method"),
                "overall_tracking_status": tracking_status,
            },
            "missing_landmark_information": {
                "frames_analyzed": n_frames,
                "pose_missing_frames": pose_missing_frames,
                "pose_missing_percentage": round(pose_missing_frames / n_frames * 100, 2) if n_frames else 100.0,
                "hand_missing_frames": hand_missing_frames,
                "hand_missing_percentage": round(hand_missing_frames / n_frames * 100, 2) if n_frames else 100.0,
                "person_missing_frames": person_missing_frames,
                "person_missing_percentage": round(person_missing_frames / n_frames * 100, 2) if n_frames else 100.0,
                "empty_detection_frames": empty_detection_frames,
            },
            "processing_errors": processing_errors,
            "ethical_safeguards": cls.get_ethical_safeguards(),
        }
