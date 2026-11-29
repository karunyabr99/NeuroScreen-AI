from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
import numpy as np

from ml_engine.vision.eye_gaze_analyzer import EyeGazeObservationAnalyzer
from ml_engine.vision.temporal_feature_extractor import TemporalFeatureExtractor
from ml_engine.vision.unified_cv_engine import UnifiedCVEngine
from ml_engine.vision.video_input import VideoInputProcessor


class VideoBehavioralAnalyzer:
    """
    Modular computer-vision behavioral pipeline for child video analysis.
    Uses Phase 1 OpenCV validation/extraction (VideoInputProcessor) and
    Phase 2 UnifiedCVEngine (MediaPipe Pose + Hand + YOLO11n Person/Object tracking).

    STRICT ETHICAL & SCIENTIFIC SAFEGUARDS:
      - NEVER infers autism from facial appearance, facial expressions, attractiveness, or emotion.
      - NEVER diagnoses autism or assigns autism severity percentages.
      - NEVER claims monocular webcam tracking is equivalent to clinical infrared eye tracking.
      - NEVER fabricates synthetic behavioral measurements when video decoding fails or detections are missing.
    """

    SUPPORTED_VIDEO_FORMATS = VideoInputProcessor.SUPPORTED_VIDEO_FORMATS
    MAX_FILE_SIZE_BYTES = VideoInputProcessor.MAX_FILE_SIZE_BYTES
    MIN_DURATION_SEC = VideoInputProcessor.MIN_DURATION_SEC
    MAX_DURATION_SEC = VideoInputProcessor.MAX_DURATION_SEC

    @classmethod
    def validate_video_file(cls, file_path: Path) -> Tuple[bool, str, Dict[str, Any]]:
        """Validates video container format, size, resolution, FPS, duration, and readability via OpenCV."""
        result = VideoInputProcessor.validate_video(file_path)
        if not result["is_valid"]:
            return False, result["message"], {
                **result.get("file_info", {}),
                **result.get("video_metadata", {}),
                "validation": result,
            }

        meta = {
            **result["file_info"],
            **result["video_metadata"],
            "quality_metrics": result["quality_metrics"],
            "frame_tracking": result["frame_tracking"],
            "warnings": result["warnings"],
            "validation": result,
        }
        return True, result["message"], meta

    @classmethod
    def extract_frames(cls, file_path: Path, max_frames: int = 150) -> List[np.ndarray]:
        """
        Extracts sampled grayscale frames from the video file using OpenCV.
        Returns an empty list if decoding or validation fails (no synthetic frames).
        """
        result = VideoInputProcessor.extract_frames(
            file_path=file_path,
            sample_fps=5.0,
            max_frames=max_frames,
            color_mode="gray",
        )
        if not result.get("is_valid"):
            return []
        return result.get("grayscale_frames", [])

    @classmethod
    def analyze_video(
        cls,
        file_path: Path,
        task_context: str = "structured_joint_attention",
        duration_hint: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Executes unified OpenCV + MediaPipe + YOLO analysis on child video recording.
        Rejects unreadable or invalid videos without generating synthetic behavioral metrics.
        Preserves existing API response keys while replacing legacy placeholders with real CV observations.
        """
        unified = UnifiedCVEngine.analyze_video(
            file_path=file_path,
            sample_fps=5.0,
            max_frames=150,
            yolo_conf=0.30,
        )

        if unified.get("status") != "completed":
            errs = unified.get("processing_errors", [])
            err_msg = errs[0]["message"] if errs else "Video decoding or validation failed."
            err_code = errs[0].get("error_code", "VIDEO_VALIDATION_FAILED") if errs else "VIDEO_VALIDATION_FAILED"
            return {
                "status": "failed",
                "error": err_msg,
                "error_code": err_code,
                "data_quality_score": 0.0,
                "media_quality_status": "rejected_unreadable",
                "validation": unified.get("frame_information", {}),
                "ethical_safeguards": cls._get_ethical_safeguards(),
            }

        frame_info = unified["frame_information"]
        file_meta = frame_info["file_info"]
        video_meta = frame_info["video_metadata"]
        quality_metrics = frame_info["quality_metrics"]
        frame_tracking = frame_info["frame_tracking"]

        pose_info = unified["pose_landmarks"]
        hand_info = unified["hand_landmarks"]
        handedness_info = unified["handedness"]
        person_info = unified["person_detections"]
        object_info = unified["object_detections"]
        tracking_conf = unified["tracking_confidence"]
        missing_info = unified["missing_landmark_information"]

        duration = float(video_meta.get("duration_seconds") or duration_hint or 0.0)
        quality_score = float(quality_metrics["data_quality_score"])
        quality_status = quality_metrics["media_quality_status"]
        mean_luminance = float(quality_metrics["mean_brightness"])
        traj = hand_info.get("movement_trajectories", {})

        # 1. Body Pose & Movement Observations (strictly from real MediaPipe Pose + YOLO Person)
        movement_and_pose = {
            "pose_frames_detected": pose_info["detected_frames"],
            "pose_detection_coverage_percent": pose_info["detection_coverage_percent"],
            "person_frames_detected": person_info["frames_with_person"],
            "person_detection_coverage_percent": person_info["detection_coverage_percent"],
            "unique_person_tracks": person_info["unique_track_count"],
            "mean_pose_visibility": tracking_conf["mean_pose_visibility"],
            "mean_pose_presence": tracking_conf["mean_pose_presence"],
            "pose_missing_percentage": missing_info["pose_missing_percentage"],
            "observation_notes": (
                "Technical visual observation from MediaPipe Pose (33 landmarks) and YOLO11n person detection. "
                "Temporal movement kinematics will be computed in Phase 3."
            ),
        }

        # 2. Hand & Gesture Movement Observations (strictly from real MediaPipe Hands)
        gesture_and_actions = {
            "hand_frames_detected": hand_info["detected_frames"],
            "total_hands_detected": hand_info["total_hands_detected"],
            "hand_detection_coverage_percent": hand_info["detection_coverage_percent"],
            "left_hand_detections": handedness_info["left_detections"],
            "right_hand_detections": handedness_info["right_detections"],
            "tracked_hand_transitions": traj.get("tracked_transitions_count", 0),
            "mean_wrist_displacement": traj.get("mean_wrist_displacement"),
            "mean_wrist_speed_per_sec": traj.get("mean_wrist_speed_per_sec"),
            "mean_fingertip_displacements": traj.get("mean_fingertip_displacements", {}),
            "gesture_classification": "pending_phase3_temporal_features",
        }

        # 3. Independent Eye-Gaze Technical Observations (returned separately from pose/hand/object)
        eye_gaze_res = EyeGazeObservationAnalyzer.analyze_video(
            file_path=file_path,
            sample_fps=5.0,
            max_frames=150,
        )
        # 4. Phase 3 Temporal Feature Extraction (reuses Phase 2 outputs without re-detecting)
        temporal_features = TemporalFeatureExtractor.extract_from_observations(
            cv_output=unified,
            eye_gaze_output=eye_gaze_res,
        )

        pose_tf = temporal_features["pose_temporal_features"]
        hand_tf = temporal_features["hand_temporal_features"]

        movement_and_pose["mean_pose_speed"] = pose_tf["mean_pose_speed"]["value"]
        movement_and_pose["mean_pose_acceleration"] = pose_tf["mean_pose_acceleration"]["value"]
        movement_and_pose["movement_variability_std"] = pose_tf["movement_variability_std"]["value"]
        movement_and_pose["pose_active_movement_duration"] = pose_tf["pose_active_movement_duration"]["value"]
        movement_and_pose["observation_notes"] = (
            "Experimental observational motion kinematics extracted across consecutive valid frames "
            "(MediaPipe Pose 33 landmarks & YOLO11n person tracking). Not a clinical finding."
        )

        gesture_and_actions["hand_active_movement_duration"] = hand_tf["hand_active_movement_duration"]["value"]
        gesture_and_actions["hand_movement_episode_count"] = hand_tf["hand_movement_episode_count"]["value"]
        gesture_and_actions["hand_movement_frequency_hz"] = hand_tf["hand_movement_frequency_hz"]["value"]
        gesture_and_actions["gesture_classification"] = "observational_kinematics_only"

        gaze_summary = dict(eye_gaze_res.get("eye_gaze_summary", {}))
        frames_analyzed_g = max(1, int(gaze_summary.get("frames_analyzed") or 0))
        if gaze_summary.get("frames_analyzed"):
            gaze_summary["face_detection_coverage_percent"] = round(
                float(gaze_summary.get("face_detected_frames", 0)) / frames_analyzed_g * 100.0, 2
            )
            gaze_summary["eye_detection_coverage_percent"] = round(
                float(gaze_summary.get("eye_landmarks_detected_frames", 0)) / frames_analyzed_g * 100.0, 2
            )

        gaze_dyn = eye_gaze_res.get("temporal_gaze_dynamics", {})
        gaze_miss = eye_gaze_res.get("missing_and_confidence", {})
        gaze_timeline = [
            {
                "frame_index": rec.get("frame_index"),
                "timestamp_sec": rec.get("timestamp_sec"),
                "face_detected": rec.get("face_detected", False),
                "iris_detected": bool(
                    (rec.get("left_eye") or {}).get("iris_detected")
                    or (rec.get("right_eye") or {}).get("iris_detected")
                ),
                "left_iris_centre": (rec.get("left_eye") or {}).get("iris_centre"),
                "right_iris_centre": (rec.get("right_eye") or {}).get("iris_centre"),
                "left_horizontal_ratio": (rec.get("left_eye") or {}).get("horizontal_ratio"),
                "left_vertical_ratio": (rec.get("left_eye") or {}).get("vertical_ratio"),
                "right_horizontal_ratio": (rec.get("right_eye") or {}).get("horizontal_ratio"),
                "right_vertical_ratio": (rec.get("right_eye") or {}).get("vertical_ratio"),
                "binocular_horizontal_ratio": rec.get("binocular_horizontal_ratio"),
                "binocular_vertical_ratio": rec.get("binocular_vertical_ratio"),
                "relative_gaze_direction": rec.get("relative_gaze_direction"),
                "head_pose": rec.get("head_pose"),
            }
            for rec in (eye_gaze_res.get("per_frame") or [])[:150]
        ]

        gaze_measurements = {
            "status": eye_gaze_res.get("status", "completed"),
            "pipeline_version": eye_gaze_res.get("pipeline_version"),
            "eye_gaze_summary": gaze_summary,
            "temporal_gaze_dynamics": {
                "quality_permits_estimation": gaze_dyn.get("quality_permits_estimation", False),
                "status_reason": gaze_dyn.get("status_reason"),
                "consecutive_valid_transitions": gaze_dyn.get("consecutive_valid_transitions", 0),
                "mean_gaze_change": gaze_dyn.get("mean_gaze_change"),
                "mean_gaze_velocity_per_sec": gaze_dyn.get("mean_gaze_velocity_per_sec"),
                "fixation_like_periods_count": len(gaze_dyn.get("fixation_like_periods", [])),
                "rapid_gaze_shifts_count": len(gaze_dyn.get("rapid_gaze_shifts", [])),
                "fixation_like_periods": gaze_dyn.get("fixation_like_periods", [])[:30],
                "rapid_gaze_shifts": gaze_dyn.get("rapid_gaze_shifts", [])[:30],
            },
            "gaze_timeline": gaze_timeline,
            "screen_gaze_estimation": eye_gaze_res.get("screen_gaze_estimation", {}),
            "missing_and_confidence": gaze_miss,
            "clinical_gaze_estimation": False,
            "sensor_caveat": (
                "Ordinary monocular webcam tracking is NOT scientifically or clinically equivalent "
                "to dedicated high-speed infrared pupil-corneal reflection eye tracking."
            ),
        }

        # 5. Joint-Attention & Object Context (strictly factual YOLO object detections)
        joint_attention_observations = {
            "task_context_administered": task_context,
            "object_categories_detected": object_info["categories_detected"],
            "object_category_counts": object_info["category_detection_counts"],
            "unique_object_tracks": object_info["unique_track_count"],
            "object_detection_coverage_percent": object_info["detection_coverage_percent"],
            "object_tracking_features": temporal_features["object_tracking_features"],
            "yolo_clinical_interpretation": "not_performed",
        }

        # 6. Repetitive Movement Observations (experimental frequency/episode kinematics only)
        repetitive_movements = {
            "status": hand_tf["hand_movement_frequency_hz"]["status"],
            "hand_movement_frequency_hz": hand_tf["hand_movement_frequency_hz"]["value"],
            "hand_movement_episode_count": hand_tf["hand_movement_episode_count"]["value"],
            "tracked_hand_transitions": traj.get("tracked_transitions_count", 0),
            "clinical_caveat": "Experimental observational motion kinematics only; not a diagnostic or stereotypy label.",
        }

        # 6. Social Interaction Context
        social_interaction_opportunities = {
            "task_context": task_context,
            "unique_person_tracks": person_info["unique_track_count"],
            "person_detection_coverage_percent": person_info["detection_coverage_percent"],
            "clinical_interpretation": "not_performed",
        }

        # 7. Image Quality & Frame Information
        image_quality_and_context = {
            "resolution": video_meta.get("resolution", "unknown"),
            "resolution_width": video_meta.get("width"),
            "resolution_height": video_meta.get("height"),
            "fps": video_meta.get("fps"),
            "codec_fourcc": video_meta.get("codec_fourcc"),
            "file_size_mb": file_meta.get("file_size_mb", 0),
            "mean_luminance": round(mean_luminance, 2),
            "mean_brightness": quality_metrics.get("mean_brightness"),
            "lighting_status": quality_metrics.get("lighting_status"),
            "mean_laplacian_sharpness": quality_metrics.get("mean_laplacian_sharpness"),
            "sharpness_status": quality_metrics.get("sharpness_status"),
            "readable_frame_count": frame_tracking.get("readable_frame_count", 0),
            "sampled_frames_count": frame_info["frames_analyzed"],
            "skipped_frame_count": frame_tracking.get("skipped_frame_count", 0),
            "corrupted_frame_count": frame_tracking.get("corrupted_frame_count", 0),
            "duration_seconds": round(duration, 3),
            "tracking_confidence": tracking_conf,
            "missing_landmark_information": missing_info,
            "media_type": "video",
        }

        ethical_safeguards = cls._get_ethical_safeguards()

        limitations_summary = (
            "1. Video analysis provides technical visual observations only and does not represent a diagnostic test.\n"
            "2. Non-invasive webcam video cannot provide clinical-grade infrared pupillometry or corneal reflection gaze tracking.\n"
            "3. General YOLO person/object detections and MediaPipe landmarks depend on lighting, occlusion, and camera angle."
        )

        clinical_rec = (
            "This video observation summary reports technical computer-vision measurements only. "
            "It does NOT diagnose autism or assign an autism severity percentage. "
            "A comprehensive in-person multidisciplinary developmental assessment (e.g., ADOS-2, ADI-R) by licensed specialists is required."
        )

        return {
            "status": "completed",
            "pipeline_version": UnifiedCVEngine.PIPELINE_VERSION,
            "data_quality_score": round(quality_score, 2),
            "media_quality_status": quality_status,
            "movement_and_pose": movement_and_pose,
            "gesture_and_actions": gesture_and_actions,
            "gaze_measurements": gaze_measurements,
            "joint_attention_observations": joint_attention_observations,
            "repetitive_movements": repetitive_movements,
            "social_interaction_opportunities": social_interaction_opportunities,
            "image_quality_and_context": image_quality_and_context,
            "temporal_features": temporal_features,
            "unified_cv_observations": {
                "frame_information": frame_info,
                "pose_summary": {
                    "detected_frames": pose_info["detected_frames"],
                    "detection_coverage_percent": pose_info["detection_coverage_percent"],
                },
                "hand_summary": {
                    "detected_frames": hand_info["detected_frames"],
                    "total_hands_detected": hand_info["total_hands_detected"],
                    "handedness": {
                        "left_detections": handedness_info["left_detections"],
                        "right_detections": handedness_info["right_detections"],
                        "unknown_detections": handedness_info["unknown_detections"],
                    },
                    "movement_trajectories": {
                        k: v for k, v in traj.items() if k != "step_records"
                    },
                },
                "person_detections_summary": {
                    k: v for k, v in person_info.items() if k != "per_frame"
                },
                "object_detections_summary": {
                    k: v for k, v in object_info.items() if k != "per_frame"
                },
                "tracking_confidence": tracking_conf,
                "missing_landmark_information": missing_info,
                "processing_errors": unified["processing_errors"],
            },
            "ethical_safeguards": ethical_safeguards,
            "limitations_summary": limitations_summary,
            "clinical_recommendation": clinical_rec,
        }

    @classmethod
    def _get_ethical_safeguards(cls) -> Dict[str, Any]:
        """Mandatory negative constraint audit flags."""
        return UnifiedCVEngine.get_ethical_safeguards()
