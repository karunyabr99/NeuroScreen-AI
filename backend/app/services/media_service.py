import os
import uuid
from pathlib import Path
from typing import Dict, Any, List, Optional
from datetime import datetime
from fastapi import UploadFile, HTTPException, status
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.models.patient import Patient
from app.models.screening import ScreeningSession
from app.models.research_assessment import ResearchAssessment
from app.models.media import MediaUpload, MediaAnalysis
from app.models.audit import AuditLog
from app.models.user import User
from app.api.deps import enforce_patient_access, enforce_patient_not_withdrawn
from app.schemas.media import MediaAnalysisTriggerRequest, MultimodalVideoScreeningResponse

from app.core.config import settings
from app.core.security import (
    build_content_disposition,
    ensure_restricted_dir,
    set_restricted_file_mode,
    validate_no_crlf,
)
from ml_engine.vision.video_analyzer import VideoBehavioralAnalyzer
from ml_engine.vision.image_analyzer import ImageQualityAndContextAnalyzer
from app.services.pdf_report_service import PdfReportService

# Base storage directory (configured dynamically via settings / PERSISTENT_DISK_DIR / MEDIA_STORAGE_DIR)
MEDIA_STORAGE_DIR = settings.resolved_media_storage_dir
MEDIA_STORAGE_DIR.mkdir(parents=True, exist_ok=True)

class MediaService:
    VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".webm", ".mkv"}
    IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
    MAX_VIDEO_SIZE = 100 * 1024 * 1024  # 100 MB
    MAX_IMAGE_SIZE = 15 * 1024 * 1024   # 15 MB

    @classmethod
    def upload_media(
        cls,
        db: Session,
        patient_id: str,
        file: UploadFile,
        media_type: str,
        task_context: str,
        media_training_authorized: bool,
        session_id: Optional[str],
        current_user: User
    ) -> MediaUpload:
        # 1. Validate patient existence & session isolation
        patient = db.query(Patient).filter(Patient.id == patient_id).first()
        if not patient:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Research participant intake record not found."
            )
        enforce_patient_access(current_user, patient)

        # 2. Enforce Module 1 & 2 Consent Requirements
        if patient.consent_status != "granted":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Media upload blocked: Research participant guardian consent is not verified (Status: '{patient.consent_status}'). Verified consent is legally required before research media intake."
            )

        # 3. Validate media type and extension
        raw_filename = file.filename or "uploaded_media"
        validate_no_crlf(raw_filename, field_name="filename")
        filename = Path(raw_filename).name or "uploaded_media"
        ext = Path(filename).suffix.lower()

        if media_type == "video":
            if ext not in cls.VIDEO_EXTENSIONS:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Invalid video file extension '{ext}'. Permitted formats: {', '.join(cls.VIDEO_EXTENSIONS)}"
                )
            max_size = cls.MAX_VIDEO_SIZE
        elif media_type == "image":
            if ext not in cls.IMAGE_EXTENSIONS:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Invalid image file extension '{ext}'. Permitted formats: {', '.join(cls.IMAGE_EXTENSIONS)}"
                )
            max_size = cls.MAX_IMAGE_SIZE
        else:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unsupported media_type '{media_type}'. Must be 'video' or 'image'."
            )

        # 4. Stream and write to disk with size verification
        storage_dir = ensure_restricted_dir(settings.resolved_media_storage_dir)
        unique_filename = f"{uuid.uuid4().hex}{ext}"
        destination_path = storage_dir / unique_filename

        total_bytes = 0
        try:
            with open(destination_path, "wb") as out_file:
                while chunk := file.file.read(1024 * 64):  # 64 KB chunks
                    total_bytes += len(chunk)
                    if total_bytes > max_size:
                        # Clean up partial write
                        out_file.close()
                        if destination_path.exists():
                            destination_path.unlink()
                        raise HTTPException(
                            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                            detail=f"File exceeds maximum permissible size of {max_size // (1024*1024)} MB."
                        )
                    out_file.write(chunk)
            set_restricted_file_mode(destination_path)
        except HTTPException:
            raise
        except Exception as e:
            if destination_path.exists():
                destination_path.unlink()
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to securely store media file: {str(e)}"
            )

        # 5. Extract initial media metadata
        duration_sec = None
        width = None
        height = None
        fps_val = None
        quality_status = "validated_adequate"

        if media_type == "image":
            valid, msg, meta = ImageQualityAndContextAnalyzer.validate_image_file(destination_path)
            if not valid:
                if destination_path.exists():
                    destination_path.unlink()
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=msg
                )
            width = meta.get("resolution_width")
            height = meta.get("resolution_height")
        elif media_type == "video":
            valid, msg, meta = VideoBehavioralAnalyzer.validate_video_file(destination_path)
            if not valid:
                if destination_path.exists():
                    destination_path.unlink()
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=msg
                )
            duration_sec = meta.get("duration_seconds")
            width = meta.get("width")
            height = meta.get("height")
            fps_val = meta.get("fps")
            quality_status = (meta.get("quality_metrics") or {}).get(
                "media_quality_status", "validated_adequate"
            )

        # 6. Create Database Record
        media_record = MediaUpload(
            id=str(uuid.uuid4()),
            patient_id=patient.id,
            session_id=session_id,
            media_type=media_type,
            original_filename=Path(filename).name,
            file_path=str(destination_path),
            file_size_bytes=total_bytes,
            mime_type=file.content_type or f"{media_type}/{ext.lstrip('.')}",
            duration_seconds=duration_sec,
            resolution_width=width,
            resolution_height=height,
            fps=fps_val,
            task_context=task_context,
            media_quality_status=quality_status,
            media_training_authorized=media_training_authorized,
            is_synthetic=patient.is_synthetic,
            uploader_id=str(current_user.id),
            uploader_role=current_user.role
        )
        db.add(media_record)

        # 7. Audit Log
        audit = AuditLog(
            action="MEDIA_UPLOADED",
            actor=f"{current_user.email} ({current_user.role})",
            details={
                "patient_id": patient.id,
                "user_id": str(current_user.id),
                "media_id": media_record.id,
                "media_type": media_type,
                "task_context": task_context,
                "media_training_authorized": media_training_authorized,
                "file_size_bytes": total_bytes
            }
        )
        db.add(audit)
        db.commit()
        db.refresh(media_record)
        return media_record

    @classmethod
    def get_patient_media(cls, db: Session, patient_id: str, current_user: Optional[Any] = None) -> List[MediaUpload]:
        patient = db.query(Patient).filter(Patient.id == patient_id).first()
        if not patient:
            raise HTTPException(status_code=404, detail="Participant record not found.")
        if current_user is not None:
            enforce_patient_access(current_user, patient)
        enforce_patient_not_withdrawn(patient)
        return db.query(MediaUpload).filter(MediaUpload.patient_id == patient_id).order_by(MediaUpload.created_at.desc()).all()

    @classmethod
    def get_media_by_id(
        cls,
        db: Session,
        media_id: str,
        current_user: Optional[Any] = None,
        allow_withdrawn: bool = False,
    ) -> MediaUpload:
        media = db.query(MediaUpload).filter(MediaUpload.id == media_id).first()
        if not media:
            raise HTTPException(status_code=404, detail="Media record not found.")
        if current_user is not None and media.patient is not None:
            enforce_patient_access(current_user, media.patient)
        if not allow_withdrawn and media.patient is not None:
            enforce_patient_not_withdrawn(media.patient)
        return media

    @classmethod
    def stream_media(cls, db: Session, media_id: str, current_user: User) -> FileResponse:
        media = cls.get_media_by_id(db, media_id, current_user=current_user, allow_withdrawn=True)
        # Check participant consent status has not been withdrawn
        if media.patient and media.patient.consent_status == "withdrawn":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Access blocked: Research participant guardian consent has been withdrawn. Media is quarantined."
            )
        if media.patient and not media.patient.is_synthetic and media.patient.consent_status != "granted":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Media stream blocked: Guardian consent status is '{media.patient.consent_status}'."
            )

        file_path = Path(media.file_path)
        if not file_path.exists():
            raise HTTPException(status_code=404, detail="Underlying media file not found in secure disk storage.")

        # Audit log of access
        audit = AuditLog(
            action="MEDIA_STREAM_ACCESSED",
            actor=f"{current_user.email} ({current_user.role})",
            details={
                "patient_id": media.patient_id,
                "user_id": str(current_user.id),
                "media_id": media.id,
                "mime_type": media.mime_type
            }
        )
        db.add(audit)
        db.commit()

        # Secure headers preventing caching and sniffing
        headers = {
            "X-Content-Type-Options": "nosniff",
            "Cache-Control": "private, no-cache, no-store, must-revalidate",
            "Content-Disposition": build_content_disposition("inline", media.original_filename or "media", fallback="media"),
        }
        return FileResponse(path=str(file_path), media_type=media.mime_type, headers=headers)

    @classmethod
    def analyze_media(
        cls,
        db: Session,
        media_id: str,
        trigger_req: MediaAnalysisTriggerRequest,
        current_user: User
    ) -> MediaAnalysis:
        media = cls.get_media_by_id(db, media_id, current_user=current_user, allow_withdrawn=True)

        if media.patient and media.patient.consent_status == "withdrawn":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Analysis blocked: Research participant consent has been withdrawn."
            )
        if media.patient and not media.patient.is_synthetic and media.patient.consent_status != "granted":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=(
                    f"Analysis blocked: guardian consent status is '{media.patient.consent_status}'. "
                    "Verified guardian consent is required."
                ),
            )

        file_path = Path(media.file_path)
        if not file_path.exists():
            raise HTTPException(status_code=404, detail="Underlying media file does not exist.")

        task_context = trigger_req.task_context or media.task_context

        if media.media_type == "video":
            raw_analysis = VideoBehavioralAnalyzer.analyze_video(
                file_path=file_path,
                task_context=task_context,
                duration_hint=media.duration_seconds
            )
            if raw_analysis.get("status") == "failed":
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=raw_analysis.get("error", "Video decoding or validation failed.")
                )
        elif media.media_type == "image":
            raw_analysis = ImageQualityAndContextAnalyzer.analyze_image(
                file_path=file_path,
                task_context=task_context
            )
            if raw_analysis.get("status") == "failed":
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=raw_analysis.get("error", "Image decoding or validation failed.")
                )
        else:
            raise HTTPException(status_code=400, detail=f"Unsupported media_type: {media.media_type}")

        # Update media upload quality status
        score = raw_analysis.get("data_quality_score", 0.85)
        raw_quality_status = raw_analysis.get("media_quality_status")
        if raw_quality_status:
            media.media_quality_status = raw_quality_status
        elif score >= 0.85:
            media.media_quality_status = "validated_high"
        elif score >= 0.60:
            media.media_quality_status = "validated_adequate"
        else:
            media.media_quality_status = "low_resolution"
        media.task_context = task_context

        # Check existing analysis record
        analysis_record = db.query(MediaAnalysis).filter(MediaAnalysis.media_id == media_id).first()
        if not analysis_record:
            analysis_record = MediaAnalysis(
                id=str(uuid.uuid4()),
                media_id=media.id
            )
            db.add(analysis_record)

        movement_payload = dict(raw_analysis.get("movement_and_pose", {}))
        gesture_payload = dict(raw_analysis.get("gesture_and_actions", {}))
        gaze_payload = dict(raw_analysis.get("gaze_measurements", {}))
        joint_payload = dict(raw_analysis.get("joint_attention_observations", {}))
        image_ctx_payload = dict(raw_analysis.get("image_quality_and_context", {}))

        temporal_features = raw_analysis.get("temporal_features")
        unified_cv_obs = raw_analysis.get("unified_cv_observations")

        if temporal_features:
            image_ctx_payload["temporal_features"] = temporal_features
            movement_payload["temporal_pose_features"] = temporal_features.get("pose_temporal_features", {})
            gesture_payload["temporal_hand_features"] = temporal_features.get("hand_temporal_features", {})
            gaze_payload["head_motion_features"] = temporal_features.get("head_motion_features", {})
            gaze_payload["gaze_temporal_features"] = temporal_features.get("gaze_temporal_features", {})
            image_ctx_payload["missing_data_summary"] = temporal_features.get("missing_data_summary", {})
            image_ctx_payload["feature_validity"] = temporal_features.get("feature_validity", {})

        if unified_cv_obs:
            image_ctx_payload["unified_cv_observations"] = unified_cv_obs
            movement_payload["pose_summary"] = unified_cv_obs.get("pose_summary", {})
            gesture_payload["hand_summary"] = unified_cv_obs.get("hand_summary", {})
            joint_payload["person_detections_summary"] = unified_cv_obs.get("person_detections_summary", {})
            joint_payload["object_detections_summary"] = unified_cv_obs.get("object_detections_summary", {})

        analysis_record.pipeline_version = "cv-behavioral-v1.0"
        analysis_record.analysis_status = raw_analysis.get("status", "completed")
        analysis_record.data_quality_score = score
        analysis_record.movement_and_pose = movement_payload
        analysis_record.gesture_and_actions = gesture_payload
        analysis_record.gaze_measurements = gaze_payload
        analysis_record.joint_attention_observations = joint_payload
        analysis_record.repetitive_movements = raw_analysis.get("repetitive_movements", {})
        analysis_record.social_interaction_opportunities = raw_analysis.get("social_interaction_opportunities", {})
        analysis_record.image_quality_and_context = image_ctx_payload
        analysis_record.ethical_safeguards = raw_analysis.get("ethical_safeguards", {})
        analysis_record.limitations_summary = raw_analysis.get("limitations_summary", "")
        analysis_record.clinical_recommendation = raw_analysis.get(
            "clinical_recommendation",
            "Direct in-person multidisciplinary clinical evaluation (e.g., ADOS-2, ADI-R) by qualified licensed specialists is required."
        )

        audit = AuditLog(
            action="MEDIA_ANALYZED",
            actor=f"{current_user.email} ({current_user.role})",
            details={
                "patient_id": media.patient_id,
                "user_id": str(current_user.id),
                "media_id": media.id,
                "pipeline": analysis_record.pipeline_version,
                "data_quality_score": score,
                "facial_autism_inference_attempted": False
            }
        )
        db.add(audit)
        db.commit()
        db.refresh(analysis_record)
        return analysis_record

    @classmethod
    def synthesize_multimodal_screening(
        cls,
        db: Session,
        media_id: str,
        current_user: User
    ) -> MultimodalVideoScreeningResponse:
        media = cls.get_media_by_id(db, media_id, current_user=current_user, allow_withdrawn=True)
        if media.patient and media.patient.consent_status == "withdrawn":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Multimodal synthesis blocked: Research participant consent has been withdrawn.",
            )
        if media.patient and not media.patient.is_synthetic and media.patient.consent_status != "granted":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Multimodal synthesis blocked: guardian consent status is '{media.patient.consent_status}'.",
            )

        if not media.analysis:
            req = MediaAnalysisTriggerRequest(task_context=media.task_context)
            cls.analyze_media(db, media_id, req, current_user)
            db.refresh(media)

        analysis = media.analysis
        patient = media.patient

        assessments = (
            db.query(ResearchAssessment)
            .filter(ResearchAssessment.patient_id == patient.id)
            .order_by(ResearchAssessment.assessment_date.asc())
            .all()
        )

        milestone_data = {}
        caregiver_data = {
            "source_type": "caregiver_assessment",
            "availability": "not_recorded",
            "is_confirmed_clinical_diagnosis": False
        }
        teacher_data = {
            "source_type": "teacher_assessment",
            "availability": "not_recorded"
        }
        clinical_data = {
            "source_type": "professional_assessment",
            "availability": "not_recorded"
        }

        for item in assessments:
            form_type = (item.form_type or "").strip().lower()
            record = {
                "assessment_id": item.id,
                "assessor_id": item.assessor_id,
                "assessment_date": item.assessment_date,
                "is_synthetic": item.is_synthetic,
                "developmental_history": item.developmental_history or {},
                "communication_milestones": item.communication_milestones or {},
                "social_interaction_observations": item.social_interaction_observations or {},
                "behavioral_characteristics": item.behavioral_characteristics or {},
                "repetitive_behaviors": item.repetitive_behaviors or {},
                "caregiver_concerns": item.caregiver_concerns or {},
                "multimodal_measurements": item.multimodal_measurements or {},
                "notes": item.notes
            }

            milestone_data.setdefault(form_type or "unspecified", []).append({
                "assessment_id": item.id,
                "developmental_history": item.developmental_history or {},
                "communication_milestones": item.communication_milestones or {}
            })

            if form_type in ("caregiver", "parent"):
                caregiver_data["availability"] = "recorded"
                caregiver_data.setdefault("recorded_assessments", []).append(record)
            elif form_type in ("teacher", "educator"):
                teacher_data["availability"] = "recorded"
                teacher_data.setdefault("recorded_assessments", []).append(record)
            elif form_type in ("professional", "clinician", "clinical"):
                clinical_data["availability"] = "recorded"
                clinical_data.setdefault("recorded_assessments", []).append(record)

        video_features = {
            "movement_and_pose": analysis.movement_and_pose or {},
            "gesture_and_actions": analysis.gesture_and_actions or {},
            "gaze_measurements": analysis.gaze_measurements or {},
            "joint_attention_observations": analysis.joint_attention_observations or {},
            "repetitive_movements": analysis.repetitive_movements or {},
            "social_interaction_opportunities": analysis.social_interaction_opportunities or {}
        }

        limitations = [
            "This report is a research observation aid, not an autism diagnosis or validated clinical screening result.",
            "No developmental milestones or caregiver, teacher, or professional findings are inferred when they have not been recorded.",
            "Ordinary webcam recordings are not equivalent to validated infrared eye-tracking equipment.",
            "Video-derived observations may be affected by lighting, camera position, occlusion, recording quality, and task context.",
            "No clinically validated confidence interval or autism probability is produced by this synthesis.",
            "A qualified clinician must independently interpret observations and decide whether further assessment is appropriate."
        ]

        disclaimer = (
            "This report presents recorded research observations only. It does not diagnose "
            "Autism Spectrum Disorder, calculate an autism probability, or infer neurodevelopmental "
            "conditions from facial appearance. It must not replace an in-person assessment by "
            "qualified healthcare professionals using appropriate validated methods."
        )

        recommendation = (
            "Have a qualified developmental healthcare professional review the recorded "
            "observations in context. Do not use this report alone to make clinical or care decisions."
        )

        audit = AuditLog(
            action="MULTIMODAL_SCREENING_SYNTHESIZED",
            actor=f"{current_user.email} ({current_user.role})",
            details={
                "patient_id": patient.id,
                "user_id": str(current_user.id),
                "media_id": media.id,
                "recorded_assessment_count": len(assessments),
                "confidence_interval_generated": False
            }
        )
        db.add(audit)
        db.commit()

        return MultimodalVideoScreeningResponse(
            patient_id=patient.id,
            anonymized_id=patient.anonymized_id,
            age_months=patient.age_months,
            screening_session_id=media.session_id,
            media_id=media.id,
            video_observable_features=video_features,
            developmental_milestones=milestone_data,
            caregiver_observations=caregiver_data,
            teacher_observations=teacher_data,
            professional_clinical_findings=clinical_data,
            data_quality_status=media.media_quality_status,
            screening_support_category="Recorded observations available for qualified clinician review; no automated risk category assigned",
            model_availability="observational_cv_pipeline",
            confidence_interval=None,
            limitations=limitations,
            mandatory_safeguard_disclaimer=disclaimer,
            clinical_recommendation=recommendation
        )

    @classmethod
    def generate_observation_pdf(
        cls,
        db: Session,
        media_id: str,
        current_user: User,
    ) -> tuple[bytes, str]:
        media = cls.get_media_by_id(db, media_id, current_user=current_user)
        patient = media.patient

        if not patient.is_synthetic and patient.consent_status != "granted":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"PDF export blocked: Guardian consent status is '{patient.consent_status}'.",
            )

        if not media.analysis:
            req = MediaAnalysisTriggerRequest(task_context=media.task_context)
            cls.analyze_media(db, media_id, req, current_user)
            db.refresh(media)

        analysis = media.analysis
        media_dict = {
            "id": media.id,
            "media_type": media.media_type,
            "original_filename": media.original_filename,
            "file_size_bytes": media.file_size_bytes,
            "mime_type": media.mime_type,
            "duration_seconds": media.duration_seconds,
            "resolution_width": media.resolution_width,
            "resolution_height": media.resolution_height,
            "fps": media.fps,
            "task_context": media.task_context,
            "media_quality_status": media.media_quality_status,
            "created_at": media.created_at.isoformat() if media.created_at else None,
        }
        analysis_dict = {
            "id": analysis.id,
            "pipeline_version": analysis.pipeline_version,
            "analysis_status": analysis.analysis_status,
            "data_quality_score": analysis.data_quality_score,
            "movement_and_pose": analysis.movement_and_pose or {},
            "gesture_and_actions": analysis.gesture_and_actions or {},
            "gaze_measurements": analysis.gaze_measurements or {},
            "joint_attention_observations": analysis.joint_attention_observations or {},
            "repetitive_movements": analysis.repetitive_movements or {},
            "social_interaction_opportunities": analysis.social_interaction_opportunities or {},
            "image_quality_and_context": analysis.image_quality_and_context or {},
            "ethical_safeguards": analysis.ethical_safeguards or {},
            "limitations_summary": analysis.limitations_summary or "",
            "clinical_recommendation": analysis.clinical_recommendation or "",
            "created_at": analysis.created_at.isoformat() if analysis.created_at else None,
        }
        patient_dict = {
            "id": patient.id,
            "anonymized_id": patient.anonymized_id,
            "age_months": patient.age_months,
            "biological_sex": patient.biological_sex,
            "consent_status": patient.consent_status,
            "is_synthetic": patient.is_synthetic,
        }

        pdf_bytes = PdfReportService.generate_media_observation_pdf(
            media_data=media_dict,
            analysis_data=analysis_dict,
            patient_data=patient_dict,
        )

        audit = AuditLog(
            action="MEDIA_PDF_EXPORTED",
            actor=f"{current_user.email} ({current_user.role})",
            details={
                "patient_id": patient.id,
                "user_id": str(current_user.id),
                "media_id": media.id,
                "media_type": media.media_type,
            },
        )
        db.add(audit)
        db.commit()

        filename = f"neuroscreen_{media.media_type}_observation_{media.id[:8]}.pdf"
        return pdf_bytes, filename

    @classmethod
    def probe_live_frame(
        cls,
        db: Session,
        patient_id: str,
        file: UploadFile,
        task_context: str,
        current_user: User,
    ) -> Dict[str, Any]:
        """
        Transiently inspects a single live-camera snapshot frame using OpenCV + static
        MediaPipe Pose, Hand, and Face/Iris landmarkers without persisting media on disk.
        Requires granted guardian consent.
        """
        import tempfile

        patient = db.query(Patient).filter(Patient.id == patient_id).first()
        if not patient:
            raise HTTPException(status_code=404, detail="Participant record not found.")
        enforce_patient_access(current_user, patient)
        if not patient.is_synthetic and patient.consent_status != "granted":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Live visual probe blocked: guardian consent is '{patient.consent_status}'.",
            )

        raw_bytes = file.file.read(cls.MAX_IMAGE_SIZE + 1)
        if len(raw_bytes) > cls.MAX_IMAGE_SIZE:
            raise HTTPException(status_code=413, detail="Live frame payload exceeds 15 MB.")
        if len(raw_bytes) < 128:
            raise HTTPException(status_code=400, detail="Empty or corrupted live camera frame.")

        ext = Path(file.filename or "live_frame.jpg").suffix.lower()
        if ext not in cls.IMAGE_EXTENSIONS:
            ext = ".jpg"

        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tf:
            tf.write(raw_bytes)
            temp_path = Path(tf.name)

        try:
            analysis = ImageQualityAndContextAnalyzer.analyze_image(
                file_path=temp_path,
                task_context=task_context,
            )
            if analysis.get("status") != "completed":
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=analysis.get("error", "OpenCV could not decode live frame."),
                )
            iq = analysis.get("image_quality_and_context", {})
            return {
                "status": "completed",
                "data_quality_score": analysis.get("data_quality_score", 0.0),
                "quality_metrics": {
                    "laplacian_variance_sharpness": iq.get("laplacian_variance_sharpness"),
                    "sharpness_rating": iq.get("sharpness_rating"),
                    "mean_luminance": iq.get("mean_luminance"),
                    "lighting_status": iq.get("lighting_status"),
                    "resolution_width": iq.get("resolution_width"),
                    "resolution_height": iq.get("resolution_height"),
                },
                "movement_and_pose": analysis.get("movement_and_pose", {}),
                "gesture_and_actions": analysis.get("gesture_and_actions", {}),
                "gaze_measurements": analysis.get("gaze_measurements", {}),
                "landmark_overlays": iq.get("landmark_overlays", {}),
                "missing_observations": iq.get("missing_observations", []),
                "ethical_safeguards": analysis.get("ethical_safeguards", {}),
            }
        finally:
            if temp_path.exists():
                temp_path.unlink()

    @classmethod
    def delete_media(cls, db: Session, media_id: str, current_user: User) -> bool:
        media = cls.get_media_by_id(db, media_id, current_user=current_user, allow_withdrawn=True)
        if media.patient and getattr(media.patient, "legal_hold", False):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Media deletion blocked: participant record is under an institutional legal or audit hold.",
            )

        file_path = Path(media.file_path)
        resolved_storage = settings.resolved_media_storage_dir
        patient_anon_id = media.patient.anonymized_id if media.patient else None
        was_synthetic = bool(media.is_synthetic)

        try:
            db.delete(media)
            db.flush()

            file_removed = False
            resolved_file = file_path.resolve()
            if resolved_storage in resolved_file.parents and resolved_file.exists():
                resolved_file.unlink()
                file_removed = True

            audit = AuditLog(
                action="MEDIA_DELETED",
                actor=f"{current_user.email} ({current_user.role})",
                details={
                    "participant_anon_id": patient_anon_id,
                    "user_id": str(current_user.id),
                    "media_id": media_id,
                    "is_synthetic": was_synthetic,
                    "file_removed": file_removed,
                }
            )
            db.add(audit)
            db.commit()
        except HTTPException:
            db.rollback()
            raise
        except Exception:
            db.rollback()
            raise
        return True
