from datetime import datetime
import math
from typing import Any, Dict, List, Optional, Tuple
from fastapi import HTTPException, status
from sqlalchemy.orm import Session

from app.models.audit import AuditLog
from app.models.media import MediaUpload
from app.models.patient import Patient
from app.models.screening import ExplainabilityRecord, ModalityFeature, ScreeningSession
from app.models.user import User
from app.api.deps import enforce_patient_access
from app.schemas.combined_screening import (
    CombinedQuestionnaireResponse,
    CombinedQuestionnaireSubmission,
    CombinedScreeningReportResponse,
)
from app.services.ml_bridge import MLBridge
from app.services.pdf_report_service import PdfReportService
from ml_engine.models.toddler_questionnaire_model import QCHAT_10_DESCRIPTIONS
from ml_engine.registry.model_registry import ModelRegistry


class CombinedScreeningService:
    """
    Phase 5 Combined Developmental Screening-Support Orchestrator.

    Integrates:
      - OpenCV photo, video, and live-camera observation records (reusing existing CV analyses)
      - Q-CHAT-10 age-appropriate caregiver questionnaire scoring (0-10 score, >=4 cutoff rule)
      - Audited, genuinely trained questionnaire ML models ONLY (never synthetic/untrained models)
      - Separate 11-section screening-support report and PDF export

    STRICT SCIENTIFIC & ETHICAL CONSTRAINTS:
      - Visual CV features and questionnaire responses are NEVER combined into a joint autism probability.
      - Infants < 12 months remain strictly in OBSERVATION_ONLY_UNDER_12M mode (ML scoring suspended).
      - Children > 36 months remain outside the validated 12-36m toddler Q-CHAT model range.
      - Never uses fabricated/synthetic gaze or acoustic values.
    """

    ELIGIBLE_QUESTIONNAIRE_MODELS = {
        "toddler_qchat",
        "catboost",
        "random_forest",
        "lasso_logistic",
    }

    QCHAT_POSITIVE_CUTOFF = 4

    MANDATORY_DISCLAIMER = (
        "NeuroScreen AI is a developmental screening-support and experimental observation platform. "
        "It does not diagnose autism or replace a qualified professional assessment."
    )

    @staticmethod
    def _classify_age_eligibility(age_months: int) -> Dict[str, Any]:
        if age_months < 12:
            return {
                "age_months": age_months,
                "eligibility_status": "OBSERVATION_ONLY_UNDER_12M",
                "toddler_qchat_ml_eligible": False,
                "cv_observation_eligible": True,
                "policy_note": (
                    "Child is under 12 months. Visual CV observations may be recorded for descriptive tracking only. "
                    "Q-CHAT-10 questionnaire scoring and ML screening predictions are suspended."
                ),
            }
        if 12 <= age_months <= 36:
            return {
                "age_months": age_months,
                "eligibility_status": "ELIGIBLE_TODDLER_SCREENING_12_36M",
                "toddler_qchat_ml_eligible": True,
                "cv_observation_eligible": True,
                "policy_note": (
                    "Child is within the 12–36 month target population for Q-CHAT-10 questionnaire screening support "
                    "(non-diagnostic) and OpenCV developmental observation."
                ),
            }
        return {
            "age_months": age_months,
            "eligibility_status": "OUTSIDE_VALIDATED_AGE_RANGE_OVER_36M",
            "toddler_qchat_ml_eligible": False,
            "cv_observation_eligible": True,
            "policy_note": (
                "Child exceeds 36 months. Toddler Q-CHAT-10 ML models are validated strictly for ages 12–36 months; "
                "ML risk scoring is withheld."
            ),
        }

    @staticmethod
    def _is_live_camera_upload(media: MediaUpload) -> bool:
        fname = (media.original_filename or "").lower()
        ctx = (media.task_context or "").lower()
        return (
            fname.startswith("live_camera_")
            or fname.startswith("live_assessment")
            or ctx == "live_video_assessment"
        )

    @classmethod
    def get_ml_model_audit(cls) -> List[Dict[str, Any]]:
        return ModelRegistry.get_model_eligibility_audit()

    @classmethod
    def submit_questionnaire(
        cls,
        db: Session,
        payload: CombinedQuestionnaireSubmission,
        current_user: User,
    ) -> CombinedQuestionnaireResponse:
        patient = db.query(Patient).filter(Patient.id == payload.patient_id).first()
        if not patient:
            raise HTTPException(status_code=404, detail="Participant record not found.")
        enforce_patient_access(current_user, patient)

        if not patient.is_synthetic and patient.consent_status != "granted":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=(
                    f"Questionnaire submission blocked: guardian consent status is '{patient.consent_status}'. "
                    "Verified guardian consent is required."
                ),
            )

        preferred = (payload.preferred_model or "toddler_qchat").strip().lower()
        if preferred not in cls.ELIGIBLE_QUESTIONNAIRE_MODELS:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    f"Model '{payload.preferred_model}' is NOT eligible for Phase 5 screening support "
                    "(ineligible, synthetic-only, or missing weights). "
                    f"Eligible models: {', '.join(sorted(cls.ELIGIBLE_QUESTIONNAIRE_MODELS))}."
                ),
            )

        age_info = cls._classify_age_eligibility(patient.age_months)
        answers = {f"a{i}": int(getattr(payload, f"a{i}")) for i in range(1, 11)}
        qchat_total = sum(answers.values())

        # Determine scoring interpretation based strictly on age eligibility
        if patient.age_months < 12:
            qchat_exceeded = None
            scoring_interp = (
                "Under 12 months: OBSERVATION ONLY. Questionnaire answers were saved descriptively; "
                "Q-CHAT-10 screening cutoff and ML inference are withheld."
            )
        elif patient.age_months > 36:
            qchat_exceeded = None
            scoring_interp = (
                "Over 36 months: Outside 12–36 month Q-CHAT-10 validation window. "
                "Answers saved descriptively; toddler cutoff and ML inference withheld."
            )
        else:
            qchat_exceeded = qchat_total >= cls.QCHAT_POSITIVE_CUTOFF
            scoring_interp = (
                f"Q-CHAT-10 total score: {qchat_total}/10 "
                f"({'Threshold >= 4 met — further developmental discussion/evaluation suggested' if qchat_exceeded else 'Below Q-CHAT-10 screening threshold (< 4)'}). "
                "Questionnaire score is a screening indicator, NOT a diagnosis."
            )

        beh_raw = {
            **answers,
            "qchat_total_score": qchat_total,
            "ethnicity": payload.ethnicity,
            "jaundice": payload.jaundice,
            "family_mem_with_asd": payload.family_mem_with_asd,
            "who_completed_test": payload.who_completed_test,
            "clinical_notes": payload.clinical_notes or "",
            "questionnaire_source": "phase5_combined_screening",
        }

        toddler_dict = {
            **{f"A{i}": answers[f"a{i}"] for i in range(1, 11)},
            "Age_Mons": patient.age_months,
            "Sex": "m" if "m" in (patient.biological_sex or "m").lower() else "f",
            "Ethnicity": payload.ethnicity or "Others",
            "Jaundice": payload.jaundice or "no",
            "Family_mem_with_ASD": payload.family_mem_with_asd or "no",
            "Who completed the test": payload.who_completed_test or "family member",
        }

        # Run ONLY the audited eligible questionnaire ML model (ZERO synthetic visual/acoustic arrays!)
        import numpy as np
        dummy_zero_vec = np.full(24, np.nan, dtype=float)
        ml_eval = MLBridge.evaluate_screening(
            feature_vector=dummy_zero_vec,
            model_name=preferred,
            toddler_dict=toddler_dict,
            patient_age_months=patient.age_months,
        )
        pred = ml_eval["prediction"]
        shap_exp = ml_eval["shap_explanation"]
        lime_exp = ml_eval["lime_explanation"]

        prob_val = pred.predicted_probability
        prob_is_num = (
            prob_val is not None
            and isinstance(prob_val, (int, float))
            and not math.isnan(float(prob_val))
        )
        is_valid_pred = bool(pred.is_calibrated and prob_is_num and age_info["toddler_qchat_ml_eligible"])

        if patient.age_months < 12:
            proto_ver = "phase5-qchat-observation-only-under-12m"
            model_ver = f"{preferred}-suspended-under-12m"
        elif patient.age_months > 36:
            proto_ver = "phase5-qchat-outside-age-over-36m"
            model_ver = f"{preferred}-suspended-over-36m"
        else:
            proto_ver = f"phase5-qchat-{preferred}-calibrated"
            model_ver = f"{preferred}-calibrated-questionnaire-only"

        session = ScreeningSession(
            patient_id=patient.id,
            status="completed",
            protocol_version=proto_ver,
            composite_risk_score=float(prob_val) if is_valid_pred else None,
            risk_tier=pred.risk_tier,
            confidence_interval=pred.confidence_interval if is_valid_pred else None,
            model_version=model_ver,
            is_calibrated=bool(is_valid_pred),
            modalities_included=["behavioral"],
            completed_at=datetime.utcnow(),
        )
        db.add(session)
        db.flush()

        mod_feat = ModalityFeature(
            session_id=session.id,
            modality_type="behavioral",
            raw_metrics=beh_raw,
            extracted_features={f"a{i}": float(answers[f"a{i}"]) for i in range(1, 11)} | {"qchat_total_score": float(qchat_total)},
            quality_score=1.0,
            quality_status="valid",
            is_available=True,
            sensor_metadata={"instrument": "Q-CHAT-10", "non_diagnostic": True},
        )
        db.add(mod_feat)

        shap_rec = ExplainabilityRecord(
            session_id=session.id,
            method=shap_exp.get("method", "SHAP"),
            base_value=float(shap_exp.get("base_value") or 0.5),
            prediction_value=shap_exp.get("prediction_value"),
            feature_importances=shap_exp.get("feature_importances", []),
            summary_narrative=shap_exp.get("summary_narrative", ""),
        )
        db.add(shap_rec)

        lime_rec = ExplainabilityRecord(
            session_id=session.id,
            method="LIME",
            base_value=float(lime_exp.get("base_value") or 0.5),
            prediction_value=lime_exp.get("prediction_value"),
            feature_importances=lime_exp.get("feature_importances", []),
            summary_narrative=lime_exp.get("summary_narrative", ""),
        )
        db.add(lime_rec)

        audit = AuditLog(
            action="COMBINED_QUESTIONNAIRE_SUBMITTED",
            actor=f"{current_user.email} ({current_user.role})",
            details={
                "patient_id": patient.id,
                "session_id": session.id,
                "age_months": patient.age_months,
                "qchat_total_score": qchat_total,
                "model_used": preferred,
                "model_executed": is_valid_pred,
                "risk_tier": pred.risk_tier,
            },
        )
        db.add(audit)
        db.commit()

        return CombinedQuestionnaireResponse(
            session_id=session.id,
            patient_id=patient.id,
            age_months=patient.age_months,
            age_eligibility_status=age_info["eligibility_status"],
            qchat_total_score=qchat_total,
            qchat_positive_threshold=cls.QCHAT_POSITIVE_CUTOFF,
            qchat_threshold_exceeded=qchat_exceeded,
            scoring_interpretation=scoring_interp,
            model_used=preferred,
            model_eligible_and_run=is_valid_pred,
            predicted_probability=float(prob_val) if is_valid_pred else None,
            is_calibrated=bool(is_valid_pred),
            risk_tier=pred.risk_tier,
            confidence_interval=pred.confidence_interval if is_valid_pred else None,
            status_message=pred.status_message,
            explanation=shap_exp,
            mandatory_disclaimer=cls.MANDATORY_DISCLAIMER,
        )

    @classmethod
    def _summarize_photo_observations(cls, photos: List[MediaUpload]) -> Dict[str, Any]:
        analyzed = [m for m in photos if m.analysis]
        if not analyzed:
            return {
                "available": False,
                "count": len(photos),
                "analyzed_count": 0,
                "summary": "No analyzed photo observations recorded for this participant.",
                "records": [],
                "ethical_note": "Static photos NEVER classify autism or evaluate facial features/emotions.",
            }
        latest = analyzed[0]
        an = latest.analysis
        iq = an.image_quality_and_context or {}
        mpose = an.movement_and_pose or {}
        gest = an.gesture_and_actions or {}
        gaze = an.gaze_measurements or {}
        return {
            "available": True,
            "count": len(photos),
            "analyzed_count": len(analyzed),
            "latest_media_id": latest.id,
            "latest_filename": latest.original_filename,
            "recorded_at": latest.created_at.isoformat(),
            "quality_score": an.data_quality_score,
            "quality_status": latest.media_quality_status,
            "resolution": f"{iq.get('resolution_width')}x{iq.get('resolution_height')}" if iq.get("resolution_width") else None,
            "sharpness_laplacian_var": iq.get("laplacian_variance_sharpness"),
            "lighting_status": iq.get("lighting_status"),
            "pose_detected": mpose.get("pose_detected"),
            "pose_landmarks_count": mpose.get("landmarks_detected_count"),
            "hands_detected": gest.get("hands_detected"),
            "hand_count": gest.get("hand_count"),
            "face_detected": gaze.get("face_detected"),
            "iris_detected": gaze.get("iris_detected"),
            "relative_gaze_direction": gaze.get("relative_gaze_direction"),
            "missing_observations": iq.get("missing_observations", []),
            "non_extractable_temporal_metrics": iq.get("non_extractable_temporal_metrics", []),
            "ethical_note": "Static photo observations cover technical quality and static landmarks only; non-diagnostic.",
        }

    @classmethod
    def _summarize_video_group(cls, items: List[MediaUpload], modality_label: str) -> Dict[str, Any]:
        analyzed = [m for m in items if m.analysis]
        if not analyzed:
            return {
                "available": False,
                "count": len(items),
                "analyzed_count": 0,
                "summary": f"No analyzed {modality_label} observations recorded for this participant.",
            }
        latest = analyzed[0]
        an = latest.analysis
        iq = an.image_quality_and_context or {}
        mpose = an.movement_and_pose or {}
        gest = an.gesture_and_actions or {}
        gaze = an.gaze_measurements or {}
        joint = an.joint_attention_observations or {}
        ucv = iq.get("unified_cv_observations") or {}
        tf = iq.get("temporal_features") or {}
        return {
            "available": True,
            "count": len(items),
            "analyzed_count": len(analyzed),
            "latest_media_id": latest.id,
            "latest_filename": latest.original_filename,
            "task_context": latest.task_context,
            "recorded_at": latest.created_at.isoformat(),
            "quality_score": an.data_quality_score,
            "quality_status": latest.media_quality_status,
            "resolution": iq.get("resolution"),
            "fps": iq.get("fps") or latest.fps,
            "duration_seconds": iq.get("duration_seconds") or latest.duration_seconds,
            "readable_frame_count": iq.get("readable_frame_count"),
            "skipped_frame_count": iq.get("skipped_frame_count"),
            "corrupted_frame_count": iq.get("corrupted_frame_count"),
            "sharpness_laplacian_var": iq.get("mean_laplacian_sharpness"),
            "lighting_status": iq.get("lighting_status"),
            "pose_summary": ucv.get("pose_summary") or mpose.get("pose_summary"),
            "hand_summary": ucv.get("hand_summary") or gest.get("hand_summary"),
            "eye_gaze_summary": gaze.get("eye_gaze_summary"),
            "person_detections_summary": ucv.get("person_detections_summary") or joint.get("person_detections_summary"),
            "object_detections_summary": ucv.get("object_detections_summary") or joint.get("object_detections_summary"),
            "object_categories_detected": joint.get("object_categories_detected", []),
            "feature_validity": iq.get("feature_validity") or tf.get("feature_validity", {}),
            "missing_data_summary": iq.get("missing_data_summary") or tf.get("missing_data_summary", {}),
        }

    @classmethod
    def build_combined_report(
        cls,
        db: Session,
        patient_id: str,
        current_user: User,
        session_id: Optional[str] = None,
    ) -> CombinedScreeningReportResponse:
        patient = db.query(Patient).filter(Patient.id == patient_id).first()
        if not patient:
            raise HTTPException(status_code=404, detail="Participant record not found.")
        enforce_patient_access(current_user, patient)

        if (not patient.is_synthetic and patient.consent_status != "granted") or patient.consent_status == "withdrawn":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=(
                    f"Combined report access blocked: guardian consent status is '{patient.consent_status}'. "
                    "Verified guardian consent is required."
                ),
            )

        age_info = cls._classify_age_eligibility(patient.age_months)

        # Fetch all MediaUploads ordered newest first
        all_media = (
            db.query(MediaUpload)
            .filter(MediaUpload.patient_id == patient.id)
            .order_by(MediaUpload.created_at.desc())
            .all()
        )
        photos = [m for m in all_media if m.media_type == "image"]
        live_videos = [m for m in all_media if m.media_type == "video" and cls._is_live_camera_upload(m)]
        recorded_videos = [m for m in all_media if m.media_type == "video" and not cls._is_live_camera_upload(m)]

        photo_sec = cls._summarize_photo_observations(photos)
        video_sec = cls._summarize_video_group(recorded_videos, "uploaded video")
        live_sec = cls._summarize_video_group(live_videos, "live camera")

        # Choose latest analyzed video (either live camera or uploaded video) for detailed CV domains
        analyzed_videos = [m for m in all_media if m.media_type == "video" and m.analysis]
        latest_video = analyzed_videos[0] if analyzed_videos else None
        latest_photo = next((m for m in photos if m.analysis), None)

        # Section 5: Pose and Hand Measurements
        if latest_video and latest_video.analysis:
            van = latest_video.analysis
            vmp = van.movement_and_pose or {}
            vgest = van.gesture_and_actions or {}
            viq = van.image_quality_and_context or {}
            vucv = viq.get("unified_cv_observations") or {}
            pose_hand_sec = {
                "source": f"Video CV ({latest_video.original_filename})",
                "available": True,
                "pose_detected_frames": (vucv.get("pose_summary") or vmp.get("pose_summary") or {}).get("detected_frames"),
                "pose_coverage_percent": (vucv.get("pose_summary") or vmp.get("pose_summary") or {}).get("detection_coverage_percent"),
                "mean_pose_speed": vmp.get("mean_pose_speed"),
                "mean_pose_acceleration": vmp.get("mean_pose_acceleration"),
                "movement_variability_std": vmp.get("movement_variability_std"),
                "pose_active_movement_duration_sec": vmp.get("pose_active_movement_duration"),
                "hand_detected_frames": (vucv.get("hand_summary") or vgest.get("hand_summary") or {}).get("detected_frames"),
                "total_hands_detected": (vucv.get("hand_summary") or vgest.get("hand_summary") or {}).get("total_hands_detected"),
                "handedness": (vucv.get("hand_summary") or vgest.get("hand_summary") or {}).get("handedness"),
                "hand_active_movement_duration_sec": vgest.get("hand_active_movement_duration"),
                "hand_movement_episode_count": vgest.get("hand_movement_episode_count"),
                "hand_movement_frequency_hz": vgest.get("hand_movement_frequency_hz"),
            }
        elif latest_photo and latest_photo.analysis:
            pan = latest_photo.analysis
            pmp = pan.movement_and_pose or {}
            pgest = pan.gesture_and_actions or {}
            pose_hand_sec = {
                "source": f"Static Photo CV ({latest_photo.original_filename})",
                "available": True,
                "static_only": True,
                "pose_detected": pmp.get("pose_detected"),
                "pose_landmarks_detected_count": pmp.get("landmarks_detected_count"),
                "pose_mean_visibility": pmp.get("mean_visibility"),
                "hands_detected": pgest.get("hands_detected"),
                "hand_count": pgest.get("hand_count"),
                "handedness_summary": pgest.get("handedness_summary"),
                "note": "Temporal pose speed and hand frequency require video; only static landmarks are shown.",
            }
        else:
            pose_hand_sec = {"available": False, "source": None, "note": "No analyzed photo or video available."}

        # Section 6: Eye-Gaze and Head-Motion Measurements
        if latest_video and latest_video.analysis:
            vgaze = latest_video.analysis.gaze_measurements or {}
            vtf = (latest_video.analysis.image_quality_and_context or {}).get("temporal_features") or {}
            head_f = vgaze.get("head_motion_features") or vtf.get("head_motion_features") or {}
            eye_sum = vgaze.get("eye_gaze_summary") or {}
            gdyn = vgaze.get("temporal_gaze_dynamics") or {}
            gmiss = vgaze.get("missing_and_confidence") or {}
            gaze_head_sec = {
                "source": f"Video Face/Iris CV ({latest_video.original_filename})",
                "available": True,
                "face_detection_coverage_percent": eye_sum.get("face_detection_coverage_percent"),
                "eye_detection_coverage_percent": eye_sum.get("eye_detection_coverage_percent"),
                "iris_detection_coverage_percent": eye_sum.get("iris_detection_coverage_percent"),
                "mean_horizontal_gaze_ratio": eye_sum.get("mean_horizontal_ratio"),
                "mean_vertical_gaze_ratio": eye_sum.get("mean_vertical_ratio"),
                "mean_gaze_change": gdyn.get("mean_gaze_change"),
                "mean_gaze_velocity_per_sec": gdyn.get("mean_gaze_velocity_per_sec"),
                "fixation_like_periods_count": gdyn.get("fixation_like_periods_count"),
                "rapid_gaze_shifts_count": gdyn.get("rapid_gaze_shifts_count"),
                "missing_iris_frames": gmiss.get("missing_iris_frames"),
                "missing_iris_percentage": gmiss.get("missing_iris_percentage"),
                "mean_head_angular_speed_deg_per_sec": (head_f.get("mean_head_angular_speed_deg_per_sec") or {}).get("value"),
                "head_pose_summary": eye_sum.get("head_pose_summary"),
                "gaze_timeline": (vgaze.get("gaze_timeline") or [])[:60],
                "webcam_infrared_equivalent": False,
                "safeguard_note": "Webcam iris/gaze geometry NEVER diagnoses autism, emotion, attention, or social engagement.",
            }
        elif latest_photo and latest_photo.analysis:
            pgaze = latest_photo.analysis.gaze_measurements or {}
            gaze_head_sec = {
                "source": f"Static Photo Face/Iris CV ({latest_photo.original_filename})",
                "available": True,
                "static_only": True,
                "face_detected": pgaze.get("face_detected"),
                "iris_detected": pgaze.get("iris_detected"),
                "binocular_horizontal_ratio": pgaze.get("binocular_horizontal_ratio"),
                "binocular_vertical_ratio": pgaze.get("binocular_vertical_ratio"),
                "relative_gaze_direction": pgaze.get("relative_gaze_direction"),
                "head_pose": pgaze.get("head_pose"),
                "webcam_infrared_equivalent": False,
                "safeguard_note": "Static iris/head pose only; temporal gaze shifts unavailable from a photo.",
            }
        else:
            gaze_head_sec = {
                "available": False,
                "source": None,
                "webcam_infrared_equivalent": False,
                "note": "No analyzed photo or video available for eye/head measurements.",
            }

        # Section 7: Temporal Movement Features
        if latest_video and latest_video.analysis:
            viq = latest_video.analysis.image_quality_and_context or {}
            vtf = viq.get("temporal_features") or {}
            fv = viq.get("feature_validity") or vtf.get("feature_validity") or {}
            sq = vtf.get("sampling_quality") or {}
            obj_tf = (latest_video.analysis.joint_attention_observations or {}).get("object_tracking_features") or vtf.get("object_tracking_features") or {}
            temporal_sec = {
                "available": True,
                "source": f"{latest_video.original_filename}",
                "effective_sampling_fps": sq.get("effective_sampling_fps"),
                "sampling_quality_status": sq.get("sampling_quality_status"),
                "overall_feature_completeness_percent": fv.get("overall_feature_completeness_percent"),
                "pose_features_valid": fv.get("pose_features_valid"),
                "hand_features_valid": fv.get("hand_features_valid"),
                "head_motion_valid": fv.get("head_motion_valid"),
                "gaze_features_valid": fv.get("gaze_features_valid"),
                "object_tracking_valid": fv.get("object_tracking_valid"),
                "mean_object_track_continuity_ratio": (obj_tf.get("mean_track_continuity_ratio") or {}).get("value"),
                "insufficient_data_reasons": fv.get("insufficient_data_reasons", []),
            }
        else:
            temporal_sec = {
                "available": False,
                "reason": (
                    "Only static photo(s) uploaded — temporal features require multi-frame video."
                    if latest_photo
                    else "No analyzed video or live-camera recording available."
                ),
            }

        # Section 8 & 9: Latest (or specific) Questionnaire Session & Audited ML Output
        q = db.query(ScreeningSession).filter(ScreeningSession.patient_id == patient.id)
        if session_id:
            session = q.filter(ScreeningSession.id == session_id).first()
        else:
            session = q.order_by(ScreeningSession.created_at.desc()).first()

        questionnaire_sec: Dict[str, Any] = {"available": False, "note": "No developmental questionnaire submitted yet."}
        ml_sec: Dict[str, Any] = {
            "available": False,
            "model_eligibility_audit": cls.get_ml_model_audit(),
            "note": "No questionnaire screening model run yet.",
            "combined_with_visual_cv_features": False,
        }

        if session:
            beh_mod = (
                db.query(ModalityFeature)
                .filter(ModalityFeature.session_id == session.id, ModalityFeature.modality_type == "behavioral")
                .first()
            )
            raw_b = (beh_mod.raw_metrics if beh_mod else {}) or {}
            ext_b = (beh_mod.extracted_features if beh_mod else {}) or {}

            items = []
            qchat_sum = 0
            answered_count = 0
            for i in range(1, 11):
                key_l = f"a{i}"
                key_u = f"A{i}"
                val = raw_b.get(key_l, raw_b.get(key_u, ext_b.get(key_l)))
                if val is not None:
                    ival = int(val)
                    answered_count += 1
                    qchat_sum += ival
                else:
                    ival = None
                items.append({
                    "item": key_u,
                    "description": QCHAT_10_DESCRIPTIONS.get(key_u, key_u),
                    "score": ival,
                })

            is_complete_qchat = answered_count == 10
            qchat_score_val = qchat_sum if is_complete_qchat else None
            threshold_met = (
                (qchat_score_val >= cls.QCHAT_POSITIVE_CUTOFF)
                if (is_complete_qchat and patient.age_months >= 12 and patient.age_months <= 36)
                else None
            )

            questionnaire_sec = {
                "available": True,
                "session_id": session.id,
                "submitted_at": session.created_at.isoformat(),
                "instrument": "Q-CHAT-10 (Caregiver Screening Checklist)",
                "items_answered_count": answered_count,
                "is_complete": is_complete_qchat,
                "qchat_total_score": qchat_score_val,
                "qchat_max_score": 10,
                "qchat_positive_cutoff": cls.QCHAT_POSITIVE_CUTOFF,
                "qchat_threshold_exceeded": threshold_met,
                "respondent": raw_b.get("who_completed_test", "Caregiver"),
                "items": items,
                "is_clinical_diagnosis": False,
                "interpretation_note": (
                    "Under 12 months: Observation only (screening threshold not applied)."
                    if patient.age_months < 12
                    else "Over 36 months: Outside 12–36 month Q-CHAT-10 target range."
                    if patient.age_months > 36
                    else "Questionnaire scores summarize caregiver observations and do NOT diagnose autism."
                ),
            }

            shap_rec = (
                db.query(ExplainabilityRecord)
                .filter(ExplainabilityRecord.session_id == session.id, ExplainabilityRecord.method.ilike("%SHAP%") | ExplainabilityRecord.method.ilike("%LASSO%") | ExplainabilityRecord.method.ilike("%Random Forest%"))
                .first()
            )
            if not shap_rec:
                shap_rec = (
                    db.query(ExplainabilityRecord)
                    .filter(ExplainabilityRecord.session_id == session.id)
                    .first()
                )

            model_key_used = (session.model_version or "").split("-")[0]
            model_is_audited_eligible = model_key_used in cls.ELIGIBLE_QUESTIONNAIRE_MODELS
            ml_sec = {
                "available": True,
                "session_id": session.id,
                "model_version": session.model_version,
                "model_key": model_key_used,
                "model_eligible": model_is_audited_eligible,
                "age_eligible": age_info["toddler_qchat_ml_eligible"],
                "predicted_probability": session.composite_risk_score if (session.is_calibrated and age_info["toddler_qchat_ml_eligible"] and model_is_audited_eligible) else None,
                "is_calibrated": bool(session.is_calibrated and age_info["toddler_qchat_ml_eligible"] and model_is_audited_eligible),
                "risk_tier": session.risk_tier,
                "confidence_interval": session.confidence_interval if (session.is_calibrated and age_info["toddler_qchat_ml_eligible"] and model_is_audited_eligible) else None,
                "combined_with_visual_cv_features": False,
                "target_provenance_warning": (
                    "Eligible models predict Q-CHAT-10 screening threshold traits trained on questionnaire labels (sum >= 4), not independent clinical diagnosis."
                ),
                "explanation": {
                    "method": shap_rec.method if shap_rec else None,
                    "summary_narrative": shap_rec.summary_narrative if shap_rec else None,
                    "top_feature_importances": (shap_rec.feature_importances or [])[:8] if shap_rec else [],
                },
                "model_eligibility_audit": cls.get_ml_model_audit(),
            }

        # Section 10: Missing Data & Uncertainty
        missing_modalities: List[str] = []
        if not photo_sec["available"]:
            missing_modalities.append("Photo observation (OpenCV static landmarks)")
        if not video_sec["available"]:
            missing_modalities.append("Uploaded video observation (temporal CV)")
        if not live_sec["available"]:
            missing_modalities.append("Live camera observation (WebRTC + OpenCV)")
        if not questionnaire_sec["available"]:
            missing_modalities.append("Developmental questionnaire (Q-CHAT-10)")

        uncertainties: List[str] = [
            "No independently clinically validated joint CV + questionnaire dataset exists; visual observations and questionnaire predictions remain strictly separate.",
            "Webcam eye/iris geometry is an approximation and is not equivalent to infrared eye tracking.",
        ]
        if patient.age_months < 12:
            uncertainties.append("Child is under 12 months: toddler screening scoring and ML predictions are withheld (Observation Only).")
        elif patient.age_months > 36:
            uncertainties.append("Child exceeds 36 months: outside validated toddler Q-CHAT-10 model age window.")

        if temporal_sec.get("insufficient_data_reasons"):
            uncertainties.extend(temporal_sec["insufficient_data_reasons"])

        missing_sec = {
            "missing_modalities": missing_modalities,
            "video_missing_data_summary": (
                (latest_video.analysis.image_quality_and_context or {}).get("missing_data_summary")
                if latest_video and latest_video.analysis
                else None
            ),
            "photo_missing_observations": (
                (latest_photo.analysis.image_quality_and_context or {}).get("missing_observations")
                if latest_photo and latest_photo.analysis
                else None
            ),
            "uncertainties_and_limitations": uncertainties,
        }

        # Section 11: Professional Follow-up Information
        if patient.age_months < 12:
            follow_up_text = (
                "Because the child is under 12 months, continue routine well-baby developmental surveillance with a pediatrician "
                "and review descriptive OpenCV observations over time. Formal autism screening scales (such as Q-CHAT/M-CHAT-R) "
                "and diagnostic tools (ADOS-2, ADI-R) apply at appropriate developmental ages."
            )
        else:
            follow_up_text = (
                "Share these separate OpenCV visual observations and caregiver questionnaire notes with a licensed pediatrician, "
                "developmental-behavioral specialist, or multidisciplinary team. Confirmed diagnosis requires comprehensive in-person "
                "evaluation using validated clinical instruments (e.g., ADOS-2, ADI-R) rather than automated screening outputs."
            )

        follow_up_sec = {
            "guidance": follow_up_text,
            "recommended_clinical_standards": ["Pediatric developmental surveillance", "Multidisciplinary clinical evaluation (ADOS-2 / ADI-R)"],
            "mandatory_disclaimer": cls.MANDATORY_DISCLAIMER,
        }

        return CombinedScreeningReportResponse(
            report_generated_at=datetime.utcnow().isoformat() + "Z",
            combined_autism_probability_computed=False,
            diagnosis_issued=False,
            visual_and_questionnaire_kept_separate=True,
            mandatory_disclaimer=cls.MANDATORY_DISCLAIMER,
            child_profile_and_age_eligibility={
                "patient_id": patient.id,
                "anonymized_id": patient.anonymized_id,
                "biological_sex": patient.biological_sex,
                "consent_status": patient.consent_status,
                "is_synthetic": patient.is_synthetic,
                **age_info,
            },
            photo_observations=photo_sec,
            video_observations=video_sec,
            live_camera_observations=live_sec,
            pose_and_hand_measurements=pose_hand_sec,
            eye_gaze_and_head_motion_measurements=gaze_head_sec,
            temporal_movement_features=temporal_sec,
            developmental_questionnaire_results=questionnaire_sec,
            eligible_ml_model_output_and_explanation=ml_sec,
            missing_data_and_uncertainty=missing_sec,
            professional_follow_up_information=follow_up_sec,
        )

    @classmethod
    def export_combined_pdf(
        cls,
        db: Session,
        patient_id: str,
        current_user: User,
        session_id: Optional[str] = None,
    ) -> Tuple[bytes, str]:
        report = cls.build_combined_report(
            db=db,
            patient_id=patient_id,
            current_user=current_user,
            session_id=session_id,
        )
        pdf_bytes = PdfReportService.generate_combined_screening_pdf(report.model_dump())

        audit = AuditLog(
            action="COMBINED_SCREENING_PDF_EXPORTED",
            actor=f"{current_user.email} ({current_user.role})",
            details={"patient_id": patient_id, "session_id": session_id},
        )
        db.add(audit)
        db.commit()

        anon_id = report.child_profile_and_age_eligibility.get("anonymized_id", patient_id[:8])
        filename = f"neuroscreen_combined_screening_{anon_id}.pdf"
        return pdf_bytes, filename
