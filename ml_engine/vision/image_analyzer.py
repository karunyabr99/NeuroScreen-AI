from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np

from ml_engine.vision.eye_gaze_analyzer import EyeGazeObservationAnalyzer
from ml_engine.vision.object_detector import ObjectDetector
from ml_engine.vision.unified_cv_engine import UnifiedCVEngine


class ImageQualityAndContextAnalyzer:
    """
    OpenCV-first visual quality and static landmark observation pipeline for uploaded photographs.

    Uses real OpenCV decoding and MediaPipe static image detectors + YOLO11n to extract:
      - Technical image quality metrics (resolution, Laplacian sharpness, brightness, RMS contrast, clipping)
      - Static body pose landmarks (33 normalized landmarks, visibility & presence when detected)
      - Static hand landmarks (up to 2 hands x 21 normalized landmarks, handedness & confidence when detected)
      - Static eye contour, iris center, coarse head pose, and relative gaze geometry (NO blendshapes/emotion)
      - Separated YOLO11n person and non-person object bounding boxes & confidence scores
      - Overlay coordinates & explicit missing-observation + non-extractable temporal-metric disclosures

    MANDATORY SCIENTIFIC & ETHICAL NEGATIVE SAFEGUARDS:
      - STRICTLY REFUSES to classify autism from facial appearance, shape, geometry, or expressions.
      - STRICTLY REFUSES to infer emotion, developmental ability, attention deficit, or severity from photos.
      - NEVER invents landmark coordinates when a body part, hand, face, or iris is not detected.
      - Explicitly discloses which temporal measurements cannot be obtained from a static photograph.
    """

    SUPPORTED_IMAGE_FORMATS = {".jpg", ".jpeg", ".png", ".webp"}
    MAX_FILE_SIZE_BYTES = 15 * 1024 * 1024  # 15 MB
    MIN_RESOLUTION = (128, 128)

    # Standard 33-landmark MediaPipe Pose skeleton connections for frontend canvas overlays
    POSE_CONNECTIONS: List[Tuple[int, int]] = [
        (0, 1), (1, 2), (2, 3), (3, 7),
        (0, 4), (4, 5), (5, 6), (6, 8),
        (9, 10),
        (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
        (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
        (11, 23), (12, 24), (23, 24),
        (23, 25), (25, 27), (27, 29), (27, 31), (29, 31),
        (24, 26), (26, 28), (28, 30), (28, 32), (30, 32),
    ]

    HAND_CONNECTIONS: List[Tuple[int, int]] = [
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (5, 9), (9, 10), (10, 11), (11, 12),
        (9, 13), (13, 14), (14, 15), (15, 16),
        (13, 17), (17, 18), (18, 19), (19, 20),
        (0, 17),
    ]

    CANNOT_MEASURE_FROM_PHOTO: List[str] = [
        "Movement displacement, velocity, and acceleration across time",
        "Hand movement frequency (Hz) and active movement duration",
        "Repetitive motor patterns or rhythmic burst frequency",
        "Temporal gaze shift velocity and fixation-like stability windows",
        "Multi-frame object tracking persistence and response latency",
        "Social reciprocity and dynamic joint-attention transitions",
    ]

    @classmethod
    def validate_image_file(cls, file_path: Path) -> Tuple[bool, str, Dict[str, Any]]:
        """Validates image container format, existence, size, resolution, and OpenCV readability."""
        if not file_path.exists():
            return False, "Image file does not exist on disk.", {}

        ext = file_path.suffix.lower()
        if ext not in cls.SUPPORTED_IMAGE_FORMATS:
            return (
                False,
                f"Unsupported image format '{ext}'. Supported: {', '.join(sorted(cls.SUPPORTED_IMAGE_FORMATS))}",
                {},
            )

        file_size = file_path.stat().st_size
        if file_size > cls.MAX_FILE_SIZE_BYTES:
            return (
                False,
                f"Image file size ({round(file_size / (1024 * 1024), 2)} MB) exceeds maximum limit of 15 MB.",
                {},
            )

        if file_size < 128:
            return False, "Image file is too small or corrupted (< 128 bytes).", {}

        try:
            cv2.setNumThreads(0)
            bgr_img = cv2.imread(str(file_path), cv2.IMREAD_COLOR)
            if bgr_img is None or bgr_img.size == 0:
                return False, "OpenCV could not decode image file (corrupted or unsupported encoding).", {}

            height, width = bgr_img.shape[:2]
            channels = bgr_img.shape[2] if bgr_img.ndim == 3 else 1
            if width < cls.MIN_RESOLUTION[0] or height < cls.MIN_RESOLUTION[1]:
                return (
                    False,
                    f"Image resolution ({width}x{height}) is below minimum acceptable {cls.MIN_RESOLUTION[0]}x{cls.MIN_RESOLUTION[1]}.",
                    {},
                )

            meta = {
                "format": ext,
                "decoder": "opencv_imread",
                "file_size_bytes": file_size,
                "file_size_kb": round(file_size / 1024, 1),
                "resolution_width": int(width),
                "resolution_height": int(height),
                "aspect_ratio": round(width / max(1, height), 2),
                "channels": int(channels),
                "color_mode": "BGR" if channels == 3 else f"{channels}CH",
            }
            return True, "Image file validated successfully with OpenCV.", meta
        except Exception as e:
            return False, f"OpenCV image decoding error: {str(e)}", {}

    @classmethod
    def compute_quality_metrics(cls, bgr_img: np.ndarray) -> Dict[str, Any]:
        """
        Computes real OpenCV technical image quality metrics:
          - Sharpness via cv2.Laplacian variance
          - Mean luminance & RMS contrast
          - Over/underexposure clipping ratios
        """
        gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
        gray_f = gray.astype(np.float32)

        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        laplacian_var = float(np.var(laplacian))

        is_motion_blurred = laplacian_var < 80.0
        sharpness_rating = (
            "sharp" if laplacian_var >= 200.0 else ("adequate" if laplacian_var >= 80.0 else "blurred")
        )

        mean_lum = float(np.mean(gray_f))
        std_lum = float(np.std(gray_f))
        rms_contrast = round(std_lum / max(1.0, mean_lum), 3)

        underexposed_ratio = float(np.mean(gray_f < 25.0))
        overexposed_ratio = float(np.mean(gray_f > 235.0))

        lighting_status = "balanced"
        if mean_lum < 50.0 or underexposed_ratio > 0.25:
            lighting_status = "underexposed"
        elif mean_lum > 205.0 or overexposed_ratio > 0.25:
            lighting_status = "overexposed"
        elif std_lum < 20.0:
            lighting_status = "low_contrast"

        quality_score = 0.50
        if not is_motion_blurred:
            quality_score += 0.25
        if lighting_status == "balanced":
            quality_score += 0.25
        quality_score = round(min(1.0, max(0.1, quality_score)), 2)

        return {
            "laplacian_variance_sharpness": round(laplacian_var, 1),
            "sharpness_rating": sharpness_rating,
            "is_blurred": is_motion_blurred,
            "mean_luminance": round(mean_lum, 1),
            "rms_contrast": rms_contrast,
            "lighting_status": lighting_status,
            "underexposed_pixel_ratio": round(underexposed_ratio, 3),
            "overexposed_pixel_ratio": round(overexposed_ratio, 3),
            "data_quality_score": quality_score,
        }

    @classmethod
    def infer_scene_and_interaction_context(
        cls,
        bgr_img: np.ndarray,
        task_context: str = "structured_joint_attention",
    ) -> Dict[str, Any]:
        """Infers observable physical activity setting from pixel statistics without clinical profiling."""
        gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        height, width = gray.shape[:2]
        quadrants = [
            gray[: height // 2, : width // 2],
            gray[: height // 2, width // 2 :],
            gray[height // 2 :, : width // 2],
            gray[height // 2 :, width // 2 :],
        ]
        quadrant_variances = [float(np.var(q)) for q in quadrants]
        spatial_clutter_score = round(
            float(np.std(quadrant_variances) / (np.mean(quadrant_variances) + 1e-5)), 2
        )

        environment_type = "structured_clinical_or_assessment_room"
        lower_ctx = task_context.lower()
        if "play" in lower_ctx:
            environment_type = "free_play_mat_area"
        elif "classroom" in lower_ctx:
            environment_type = "inclusive_classroom_station"
        elif "tabletop" in lower_ctx:
            environment_type = "structured_tabletop_assessment"

        return {
            "recorded_task_context": task_context,
            "inferred_environment": environment_type,
            "structured_materials_present": bool(spatial_clutter_score > 0.3),
            "spatial_scene_complexity": spatial_clutter_score,
            "observer_viewpoint": "static_camera_frame",
            "interaction_setting_notes": (
                f"Static activity frame evaluated in '{environment_type}' context with OpenCV quality checks."
            ),
        }

    @classmethod
    def _extract_static_cv_landmarks(cls, bgr_img: np.ndarray) -> Dict[str, Any]:
        """
        Runs static IMAGE-mode MediaPipe Pose, Hand, and Face (eye/iris only) landmarker models
        plus YOLO11n object/person detection. Never invents absent detections.
        """
        processing_errors: List[Dict[str, Any]] = []
        height, width = bgr_img.shape[:2]

        # 1. Run YOLO11n BEFORE MediaPipe LiteRT init to avoid macOS thread-pool conflict
        person_detections: List[Dict[str, Any]] = []
        object_detections: List[Dict[str, Any]] = []
        object_categories: Dict[str, int] = {}
        yolo_model_path = ObjectDetector.get_model_path()
        try:
            if yolo_model_path.is_file():
                yolo_res = ObjectDetector.detect_and_track_frames(
                    frames_bgr=[bgr_img],
                    timestamps_sec=[0.0],
                    conf=0.30,
                )
                processing_errors.extend(yolo_res.get("processing_errors", []))
                person_frames = yolo_res.get("person_detections", {}).get("per_frame", [])
                object_frames = yolo_res.get("object_detections", {}).get("per_frame", [])
                if person_frames:
                    person_detections = person_frames[0].get("detections", [])
                if object_frames:
                    object_detections = object_frames[0].get("detections", [])
                object_categories = yolo_res.get("object_detections", {}).get("detected_categories", {})
            else:
                processing_errors.append({
                    "stage": "yolo_init",
                    "message": f"YOLO model missing at {yolo_model_path}",
                })
        except Exception as e:
            processing_errors.append({"stage": "yolo_static", "message": str(e)})

        rgb_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_img)

        # 2. Pose Landmarker (33 body landmarks)
        pose_result_dict: Dict[str, Any] = {
            "detected": False,
            "total_landmarks_per_pose": 33,
            "landmark_count": 0,
            "mean_visibility": None,
            "mean_presence": None,
            "landmarks": [],
        }
        pose_model_path = UnifiedCVEngine.get_pose_model_path()
        try:
            if pose_model_path.is_file():
                pose_options = mp.tasks.vision.PoseLandmarkerOptions(
                    base_options=mp.tasks.BaseOptions(model_asset_path=str(pose_model_path)),
                    running_mode=mp.tasks.vision.RunningMode.IMAGE,
                    num_poses=1,
                    min_pose_detection_confidence=0.35,
                    min_pose_presence_confidence=0.35,
                )
                with mp.tasks.vision.PoseLandmarker.create_from_options(pose_options) as pose_detector:
                    pose_res = pose_detector.detect(mp_image)
                    if pose_res and pose_res.pose_landmarks:
                        pose_lms = []
                        vis_vals: List[float] = []
                        pres_vals: List[float] = []
                        for lm_idx, lm in enumerate(pose_res.pose_landmarks[0]):
                            vis = float(getattr(lm, "visibility", 0.0) or 0.0)
                            pres = float(getattr(lm, "presence", 0.0) or 0.0)
                            vis_vals.append(vis)
                            pres_vals.append(pres)
                            pose_lms.append({
                                "index": lm_idx,
                                "x": round(float(lm.x), 5),
                                "y": round(float(lm.y), 5),
                                "z": round(float(lm.z), 5),
                                "visibility": round(vis, 4),
                                "presence": round(pres, 4),
                            })
                        pose_result_dict.update({
                            "detected": True,
                            "landmark_count": len(pose_lms),
                            "mean_visibility": round(float(np.mean(vis_vals)), 4) if vis_vals else None,
                            "mean_presence": round(float(np.mean(pres_vals)), 4) if pres_vals else None,
                            "landmarks": pose_lms,
                        })
            else:
                processing_errors.append({
                    "stage": "pose_init",
                    "message": f"Pose model missing at {pose_model_path}",
                })
        except Exception as e:
            processing_errors.append({"stage": "pose_static", "message": str(e)})

        # 3. Hand Landmarker (21 landmarks per hand)
        hand_result_dict: Dict[str, Any] = {
            "detected": False,
            "hand_count": 0,
            "total_landmarks_per_hand": 21,
            "hands": [],
        }
        hand_model_path = UnifiedCVEngine.get_hand_model_path()
        try:
            if hand_model_path.is_file():
                hand_options = mp.tasks.vision.HandLandmarkerOptions(
                    base_options=mp.tasks.BaseOptions(model_asset_path=str(hand_model_path)),
                    running_mode=mp.tasks.vision.RunningMode.IMAGE,
                    num_hands=2,
                    min_hand_detection_confidence=0.25,
                    min_hand_presence_confidence=0.25,
                )
                with mp.tasks.vision.HandLandmarker.create_from_options(hand_options) as hand_detector:
                    hand_res = hand_detector.detect(mp_image)
                    if hand_res and hand_res.hand_landmarks:
                        hands_out: List[Dict[str, Any]] = []
                        for h_idx, h_lms in enumerate(hand_res.hand_landmarks):
                            handedness_label = "Unknown"
                            handedness_score: Optional[float] = None
                            if hand_res.handedness and h_idx < len(hand_res.handedness) and hand_res.handedness[h_idx]:
                                cat = hand_res.handedness[h_idx][0]
                                handedness_label = getattr(cat, "category_name", "Unknown") or "Unknown"
                                handedness_score = round(float(getattr(cat, "score", 0.0) or 0.0), 4)
                            pts = [
                                {
                                    "index": lm_idx,
                                    "x": round(float(lm.x), 5),
                                    "y": round(float(lm.y), 5),
                                    "z": round(float(lm.z), 5),
                                }
                                for lm_idx, lm in enumerate(h_lms)
                            ]
                            hands_out.append({
                                "hand_index": h_idx,
                                "handedness": handedness_label,
                                "confidence": handedness_score,
                                "landmark_count": len(pts),
                                "landmarks": pts,
                            })
                        hand_result_dict.update({
                            "detected": len(hands_out) > 0,
                            "hand_count": len(hands_out),
                            "hands": hands_out,
                        })
            else:
                processing_errors.append({
                    "stage": "hand_init",
                    "message": f"Hand model missing at {hand_model_path}",
                })
        except Exception as e:
            processing_errors.append({"stage": "hand_static", "message": str(e)})

        # 4. Face Landmarker (Eye & Iris geometry + coarse head pose ONLY; NO blendshapes/emotion)
        eye_gaze_dict: Dict[str, Any] = {
            "face_detected": False,
            "left_eye": None,
            "right_eye": None,
            "iris_detected": False,
            "binocular_horizontal_ratio": None,
            "binocular_vertical_ratio": None,
            "relative_gaze_direction": None,
            "head_pose": None,
        }
        face_model_path = EyeGazeObservationAnalyzer.get_model_path()
        try:
            if face_model_path.is_file():
                face_options = mp.tasks.vision.FaceLandmarkerOptions(
                    base_options=mp.tasks.BaseOptions(model_asset_path=str(face_model_path)),
                    running_mode=mp.tasks.vision.RunningMode.IMAGE,
                    num_faces=1,
                    min_face_detection_confidence=0.35,
                    min_face_presence_confidence=0.35,
                    output_face_blendshapes=False,
                    output_facial_transformation_matrixes=True,
                )
                with mp.tasks.vision.FaceLandmarker.create_from_options(face_options) as face_detector:
                    face_res = face_detector.detect(mp_image)
                    if face_res and face_res.face_landmarks:
                        points = face_res.face_landmarks[0]
                        left_eye = EyeGazeObservationAnalyzer._compute_single_eye_metrics(
                            points,
                            EyeGazeObservationAnalyzer.LEFT_EYE_CONTOUR,
                            EyeGazeObservationAnalyzer.LEFT_EYE_CORNERS,
                            EyeGazeObservationAnalyzer.LEFT_EYE_LIDS,
                            EyeGazeObservationAnalyzer.LEFT_IRIS,
                        )
                        right_eye = EyeGazeObservationAnalyzer._compute_single_eye_metrics(
                            points,
                            EyeGazeObservationAnalyzer.RIGHT_EYE_CONTOUR,
                            EyeGazeObservationAnalyzer.RIGHT_EYE_CORNERS,
                            EyeGazeObservationAnalyzer.RIGHT_EYE_LIDS,
                            EyeGazeObservationAnalyzer.RIGHT_IRIS,
                        )
                        h_ratios = [
                            m["horizontal_ratio"]
                            for m in (left_eye, right_eye)
                            if m.get("horizontal_ratio") is not None
                        ]
                        v_ratios = [
                            m["vertical_ratio"]
                            for m in (left_eye, right_eye)
                            if m.get("vertical_ratio") is not None
                        ]
                        binoc_h = round(float(np.mean(h_ratios)), 4) if h_ratios else None
                        binoc_v = round(float(np.mean(v_ratios)), 4) if v_ratios else None
                        rel_dir = EyeGazeObservationAnalyzer._classify_relative_direction(binoc_h, binoc_v)

                        head_pose = None
                        if face_res.facial_transformation_matrixes:
                            head_pose = EyeGazeObservationAnalyzer._extract_head_pose_from_matrix(
                                face_res.facial_transformation_matrixes[0]
                            )
                        if head_pose is None:
                            head_pose = EyeGazeObservationAnalyzer._extract_head_pose_geometric(points)

                        eye_gaze_dict = {
                            "face_detected": True,
                            "left_eye": left_eye,
                            "right_eye": right_eye,
                            "iris_detected": bool(
                                left_eye.get("iris_detected") or right_eye.get("iris_detected")
                            ),
                            "binocular_horizontal_ratio": binoc_h,
                            "binocular_vertical_ratio": binoc_v,
                            "relative_gaze_direction": rel_dir,
                            "head_pose": head_pose,
                        }
            else:
                processing_errors.append({
                    "stage": "face_init",
                    "message": f"Face model missing at {face_model_path}",
                })
        except Exception as e:
            processing_errors.append({"stage": "face_static", "message": str(e)})

        missing_observations: List[str] = []
        if not pose_result_dict["detected"]:
            missing_observations.append("Body pose landmarks were not detected in this static image.")
        if not hand_result_dict["detected"]:
            missing_observations.append("No hands were detected in this static image.")
        if not eye_gaze_dict["face_detected"]:
            missing_observations.append("Face/eye landmarks were not detected in this static image.")
        elif not eye_gaze_dict["iris_detected"]:
            missing_observations.append("Eye contour detected, but iris landmarks were not clearly resolved.")
        if not person_detections:
            missing_observations.append("YOLO person detector did not localize a person bounding box above threshold.")
        if not object_detections:
            missing_observations.append("No non-person objects exceeded detection confidence threshold.")

        overlays = {
            "image_width": int(width),
            "image_height": int(height),
            "pose_points": pose_result_dict["landmarks"],
            "pose_connections": cls.POSE_CONNECTIONS,
            "hands": hand_result_dict["hands"],
            "hand_connections": cls.HAND_CONNECTIONS,
            "left_eye_contour": (eye_gaze_dict.get("left_eye") or {}).get("contour_landmarks", []),
            "right_eye_contour": (eye_gaze_dict.get("right_eye") or {}).get("contour_landmarks", []),
            "left_iris_points": (eye_gaze_dict.get("left_eye") or {}).get("iris_landmarks", []),
            "right_iris_points": (eye_gaze_dict.get("right_eye") or {}).get("iris_landmarks", []),
            "left_iris_centre": (eye_gaze_dict.get("left_eye") or {}).get("iris_centre"),
            "right_iris_centre": (eye_gaze_dict.get("right_eye") or {}).get("iris_centre"),
            "persons": person_detections,
            "objects": object_detections,
        }

        return {
            "pose_landmarks": pose_result_dict,
            "hand_landmarks": hand_result_dict,
            "eye_gaze_observations": eye_gaze_dict,
            "person_detections": {
                "count": len(person_detections),
                "detections": person_detections,
            },
            "object_detections": {
                "count": len(object_detections),
                "detected_categories": object_categories,
                "detections": object_detections,
            },
            "landmark_overlays": overlays,
            "missing_observations": missing_observations,
            "non_extractable_temporal_metrics": cls.CANNOT_MEASURE_FROM_PHOTO,
            "processing_errors": processing_errors,
        }

    @classmethod
    def _get_mandatory_ethical_safeguards(cls) -> Dict[str, Any]:
        """Explicit ethical safeguard flags enforcing strict negative constraints."""
        return {
            "facial_autism_inference_attempted": False,
            "facial_emotion_recognition_used": False,
            "facial_appearance_or_attractiveness_evaluated": False,
            "photographic_autism_classification_performed": False,
            "diagnostic_severity_score_generated": False,
            "biometric_identity_recognition_performed": False,
            "webcam_infrared_equivalence_claimed": False,
            "non_diagnostic_photograph_disclaimer": (
                "STRICT CLINICAL SAFEGUARD: Static photographs must NEVER be used to classify autism, "
                "infer neurodevelopmental status, infer emotion, or evaluate facial appearance. "
                "Photographic analysis is strictly limited to OpenCV technical quality checks and "
                "observable static landmark measurements. Comprehensive in-person multidisciplinary "
                "evaluation is required for clinical decisions."
            ),
        }

    @classmethod
    def analyze_image(
        cls,
        file_path: Path,
        task_context: str = "structured_joint_attention",
    ) -> Dict[str, Any]:
        """
        Executes OpenCV validation, image quality computation, and static MediaPipe/YOLO
        landmark observation on an uploaded photograph while enforcing non-diagnostic safeguards.
        """
        valid, msg, file_meta = cls.validate_image_file(file_path)
        if not valid:
            return {
                "status": "failed",
                "error": msg,
                "data_quality_score": 0.0,
                "image_quality_and_context": {},
                "ethical_safeguards": cls._get_mandatory_ethical_safeguards(),
                "clinical_recommendation": (
                    "Direct in-person multidisciplinary clinical evaluation by qualified licensed specialists is required."
                ),
            }

        try:
            cv2.setNumThreads(0)
            bgr_img = cv2.imread(str(file_path), cv2.IMREAD_COLOR)
            if bgr_img is None or bgr_img.size == 0:
                return {
                    "status": "failed",
                    "error": "OpenCV could not decode the uploaded photograph.",
                    "data_quality_score": 0.0,
                    "image_quality_and_context": {},
                    "ethical_safeguards": cls._get_mandatory_ethical_safeguards(),
                    "clinical_recommendation": (
                        "Direct in-person multidisciplinary clinical evaluation by qualified licensed specialists is required."
                    ),
                }

            quality_metrics = cls.compute_quality_metrics(bgr_img)
            scene_context = cls.infer_scene_and_interaction_context(bgr_img, task_context=task_context)
            static_cv = cls._extract_static_cv_landmarks(bgr_img)

            combined_context = {
                **file_meta,
                **quality_metrics,
                **scene_context,
                "media_modality": "photo",
                "landmark_overlays": static_cv["landmark_overlays"],
                "person_detections": static_cv["person_detections"],
                "object_detections": static_cv["object_detections"],
                "missing_observations": static_cv["missing_observations"],
                "non_extractable_temporal_metrics": static_cv["non_extractable_temporal_metrics"],
                "processing_errors": static_cv["processing_errors"],
            }

            limitations = [
                "Photographs represent a single instantaneous static moment; movement velocity, hand frequency, and gaze dynamics cannot be measured.",
                "Lighting, camera angle, and occlusion affect static landmark visibility.",
                "Photographic computer-vision observations are non-diagnostic and do NOT screen for or classify autism.",
            ]
            if quality_metrics["is_blurred"]:
                limitations.append("Image exhibits low sharpness (Laplacian variance < 80); fine landmark accuracy may be degraded.")
            if quality_metrics["lighting_status"] != "balanced":
                limitations.append(f"Lighting condition is {quality_metrics['lighting_status']}, potentially affecting contrast.")

            pose_lm = static_cv["pose_landmarks"]
            hand_lm = static_cv["hand_landmarks"]
            eye_lm = static_cv["eye_gaze_observations"]
            person_cnt = static_cv["person_detections"]["count"]
            obj_cnt = static_cv["object_detections"]["count"]

            return {
                "status": "completed",
                "data_quality_score": quality_metrics["data_quality_score"],
                "movement_and_pose": {
                    "measurement_mode": "static_photo_pose",
                    "pose_detected": pose_lm["detected"],
                    "landmarks_detected_count": pose_lm["landmark_count"],
                    "mean_visibility": pose_lm["mean_visibility"],
                    "mean_presence": pose_lm["mean_presence"],
                    "observable_posture": "pose_landmarks_localized" if pose_lm["detected"] else "pose_not_detected",
                    "gross_motor_stability_index": None,
                    "temporal_motion_available": False,
                    "movement_notes": (
                        f"Static MediaPipe Pose detected {pose_lm['landmark_count']} body landmarks."
                        if pose_lm["detected"]
                        else "Body pose landmarks were not detected in this photo; dynamic movement requires video."
                    ),
                },
                "gesture_and_actions": {
                    "measurement_mode": "static_photo_hands",
                    "hands_detected": hand_lm["detected"],
                    "hand_count": hand_lm["hand_count"],
                    "handedness_summary": [h.get("handedness") for h in hand_lm["hands"]],
                    "hand_confidences": [h.get("confidence") for h in hand_lm["hands"]],
                    "observable_manual_engagement": (
                        f"{hand_lm['hand_count']}_hand(s)_localized"
                        if hand_lm["detected"]
                        else ("no_hands_detected" if obj_cnt == 0 else "objects_present_hands_unlocalized")
                    ),
                    "temporal_trajectory_available": False,
                    "notes": "Static hand landmarks localized where visible; movement frequency and duration require video.",
                },
                "gaze_measurements": {
                    "measurement_mode": "static_photo_eye_iris",
                    "face_detected": eye_lm["face_detected"],
                    "iris_detected": eye_lm["iris_detected"],
                    "binocular_horizontal_ratio": eye_lm["binocular_horizontal_ratio"],
                    "binocular_vertical_ratio": eye_lm["binocular_vertical_ratio"],
                    "relative_gaze_direction": eye_lm["relative_gaze_direction"],
                    "head_pose": eye_lm["head_pose"],
                    "left_eye_summary": {
                        "eye_detected": (eye_lm.get("left_eye") or {}).get("eye_detected", False),
                        "iris_detected": (eye_lm.get("left_eye") or {}).get("iris_detected", False),
                        "iris_centre": (eye_lm.get("left_eye") or {}).get("iris_centre"),
                        "horizontal_ratio": (eye_lm.get("left_eye") or {}).get("horizontal_ratio"),
                        "vertical_ratio": (eye_lm.get("left_eye") or {}).get("vertical_ratio"),
                    },
                    "right_eye_summary": {
                        "eye_detected": (eye_lm.get("right_eye") or {}).get("eye_detected", False),
                        "iris_detected": (eye_lm.get("right_eye") or {}).get("iris_detected", False),
                        "iris_centre": (eye_lm.get("right_eye") or {}).get("iris_centre"),
                        "horizontal_ratio": (eye_lm.get("right_eye") or {}).get("horizontal_ratio"),
                        "vertical_ratio": (eye_lm.get("right_eye") or {}).get("vertical_ratio"),
                    },
                    "infrared_eye_tracking_equivalent": False,
                    "temporal_gaze_dynamics_available": False,
                    "disclaimer": "Static iris/eye geometry only; does not measure temporal fixations, attention, emotion, or autism.",
                },
                "joint_attention_observations": {
                    "task_context": task_context,
                    "shared_stimulus_context": obj_cnt > 0 or scene_context["structured_materials_present"],
                    "persons_detected_count": person_cnt,
                    "objects_detected_count": obj_cnt,
                    "object_categories": static_cv["object_detections"]["detected_categories"],
                    "latency_measurable": False,
                    "notes": "Static scene snapshot; temporal joint-attention shifts require multi-frame video recording.",
                },
                "repetitive_movements": {
                    "measurable_from_photo": False,
                    "stereotypy_frequency_hz": 0.0,
                    "periodic_burst_detected": False,
                    "rhythmicity_index": 0.0,
                    "notes": "Repetitive motor patterns and oscillation frequencies require temporal video sequences.",
                },
                "social_interaction_opportunities": {
                    "structured_context": task_context,
                    "persons_detected_count": person_cnt,
                    "objects_detected_count": obj_cnt,
                    "notes": "Social reciprocity cannot be measured from a single photograph.",
                },
                "image_quality_and_context": combined_context,
                "ethical_safeguards": cls._get_mandatory_ethical_safeguards(),
                "limitations_summary": " | ".join(limitations),
                "clinical_recommendation": (
                    "Direct in-person multidisciplinary clinical evaluation (e.g., ADOS-2, ADI-R) "
                    "by qualified licensed specialists is required. Photographs must never serve as "
                    "diagnostic or classification evidence."
                ),
            }
        except Exception as e:
            return {
                "status": "failed",
                "error": f"Image analysis encountered an error: {str(e)}",
                "data_quality_score": 0.0,
                "image_quality_and_context": {},
                "ethical_safeguards": cls._get_mandatory_ethical_safeguards(),
                "clinical_recommendation": (
                    "Direct in-person multidisciplinary clinical evaluation by qualified licensed specialists is required."
                ),
            }
