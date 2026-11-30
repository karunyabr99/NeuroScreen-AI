from typing import Any, List, Optional
from fastapi import APIRouter, Depends, HTTPException, status, UploadFile, File, Form
from fastapi.responses import FileResponse, Response
from sqlalchemy.orm import Session

from app.api.deps import get_db, require_roles, PUBLIC_SESSION_ROLE
from app.models.user import User
from app.schemas.media import (
    MediaUploadResponse,
    MediaAnalysisResponse,
    MediaAnalysisTriggerRequest,
    MultimodalVideoScreeningResponse
)
from app.services.media_service import MediaService

router = APIRouter()

@router.post(
    "/upload",
    response_model=MediaUploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload Child Video or Photograph (Authorized Staff or Private Session)"
)
async def upload_child_media(
    patient_id: str = Form(..., description="De-identified participant UUID"),
    media_type: str = Form(..., description="'video' or 'image'"),
    task_context: str = Form(default="structured_joint_attention", description="Clinical activity context"),
    media_training_authorized: bool = Form(default=False, description="Separate explicit authorization for model development usage"),
    session_id: Optional[str] = Form(default=None, description="Screening session UUID"),
    file: UploadFile = File(..., description="Binary video or image file"),
    db: Session = Depends(get_db),
    current_user: Any = Depends(require_roles(["Administrator", "Assessor", PUBLIC_SESSION_ROLE]))
):
    """
    Secure intake endpoint for research participant video and image media.
    Requires verified guardian consent. Storage is private and non-public.
    """
    return MediaService.upload_media(
        db=db,
        patient_id=patient_id,
        file=file,
        media_type=media_type,
        task_context=task_context,
        media_training_authorized=media_training_authorized,
        session_id=session_id,
        current_user=current_user
    )


@router.get(
    "/patient/{patient_id}",
    response_model=List[MediaUploadResponse],
    summary="List Media for Participant (Authorized Roles or Session Owner)"
)
def list_patient_media(
    patient_id: str,
    db: Session = Depends(get_db),
    current_user: Any = Depends(require_roles(["Administrator", "Assessor", "Researcher", PUBLIC_SESSION_ROLE]))
):
    """Retrieves all media uploads associated with the specified participant."""
    return MediaService.get_patient_media(db=db, patient_id=patient_id, current_user=current_user)


@router.get(
    "/{media_id}",
    response_model=MediaUploadResponse,
    summary="Get Media Metadata & Analysis (Authorized Roles or Session Owner)"
)
def get_media_details(
    media_id: str,
    db: Session = Depends(get_db),
    current_user: Any = Depends(require_roles(["Administrator", "Assessor", "Researcher", PUBLIC_SESSION_ROLE]))
):
    """Retrieves metadata and current behavioral analysis results for a specific media upload."""
    return MediaService.get_media_by_id(db=db, media_id=media_id, current_user=current_user)


@router.get(
    "/{media_id}/stream",
    summary="Secure Authenticated Media Stream (Authorized Roles or Session Owner)"
)
def stream_media(
    media_id: str,
    db: Session = Depends(get_db),
    current_user: Any = Depends(require_roles(["Administrator", "Assessor", "Researcher", PUBLIC_SESSION_ROLE]))
):
    """
    Streams media content directly through an authenticated gateway.
    Verifies caller credentials, RBAC permissions, and checks that participant
    guardian consent has not been withdrawn. Media is never exposed via static URLs.
    """
    return MediaService.stream_media(db=db, media_id=media_id, current_user=current_user)


@router.post(
    "/{media_id}/analyze",
    response_model=MediaAnalysisResponse,
    summary="Execute CV Behavioral Analysis (Authorized Roles or Session Owner)"
)
def analyze_media(
    media_id: str,
    payload: MediaAnalysisTriggerRequest,
    db: Session = Depends(get_db),
    current_user: Any = Depends(require_roles(["Administrator", "Assessor", "Researcher", PUBLIC_SESSION_ROLE]))
):
    """
    Executes task-specific behavioral computer vision analysis on video or photo.
    Extracts movement dynamics, rhythmicity, coarse gaze orientation, joint-attention latency,
    and enforces strict negative ethical constraints against facial autism diagnosis.
    """
    return MediaService.analyze_media(
        db=db,
        media_id=media_id,
        trigger_req=payload,
        current_user=current_user
    )


@router.get(
    "/{media_id}/screening-synthesis",
    response_model=MultimodalVideoScreeningResponse,
    summary="Synthesize Multimodal Video Screening (Authorized Roles or Session Owner)"
)
def get_multimodal_screening_synthesis(
    media_id: str,
    db: Session = Depends(get_db),
    current_user: Any = Depends(require_roles(["Administrator", "Assessor", "Researcher", PUBLIC_SESSION_ROLE]))
):
    """
    Synthesizes objective video-derived behavioral features with developmental milestones,
    structured caregiver observations, and qualified clinical ratings into a clinical triage summary.
    """
    return MediaService.synthesize_multimodal_screening(
        db=db,
        media_id=media_id,
        current_user=current_user
    )


@router.get(
    "/{media_id}/pdf",
    summary="Download OpenCV Observation PDF Report (Authorized Roles or Session Owner)"
)
def download_media_observation_pdf(
    media_id: str,
    db: Session = Depends(get_db),
    current_user: Any = Depends(require_roles(["Administrator", "Assessor", "Researcher", PUBLIC_SESSION_ROLE]))
):
    """
    Generates and streams a real PDF observation report derived strictly from stored
    OpenCV / MediaPipe / YOLO visual measurements, missing data notes, and ethical disclaimers.
    """
    pdf_bytes, filename = MediaService.generate_observation_pdf(
        db=db,
        media_id=media_id,
        current_user=current_user,
    )
    from app.core.security import build_content_disposition
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": build_content_disposition("attachment", filename, fallback="observation_report.pdf"),
            "X-Content-Type-Options": "nosniff",
        },
    )


@router.post(
    "/live-probe",
    summary="Live Camera Visual Tracking Landmark Probe (Authorized Roles or Session Owner)"
)
async def probe_live_camera_frame(
    patient_id: str = Form(..., description="De-identified participant UUID"),
    task_context: str = Form(default="live_video_assessment"),
    file: UploadFile = File(..., description="Single JPEG/PNG webcam snapshot"),
    db: Session = Depends(get_db),
    current_user: Any = Depends(require_roles(["Administrator", "Assessor", "Researcher", PUBLIC_SESSION_ROLE])),
):
    """
    Runs transient OpenCV quality check + MediaPipe Pose, Hand, Face/Iris, and YOLO11n
    detections on a webcam snapshot for real-time overlay display without saving images on disk.
    """
    return MediaService.probe_live_frame(
        db=db,
        patient_id=patient_id,
        file=file,
        task_context=task_context,
        current_user=current_user,
    )


@router.delete(
    "/{media_id}",
    status_code=status.HTTP_200_OK,
    summary="Delete Media Record & File (Administrator & Assessor Only)"
)
def delete_media(
    media_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_roles(["Administrator", "Assessor"]))
):
    """
    Securely removes research media file from disk, deletes database records,
    and logs the deletion event to the immutable audit trail.
    """
    MediaService.delete_media(db=db, media_id=media_id, current_user=current_user)
    return {"status": "success", "message": "Media upload and associated analyses securely deleted."}

