from typing import Any, Optional

from fastapi import APIRouter, Depends, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.api.deps import PUBLIC_SESSION_ROLE, get_db, require_roles
from app.schemas.patient import PatientResponse
from app.services.dev_testing_service import DevTestingService

router = APIRouter()

SESSION_OR_STAFF = Depends(
    require_roles(["Administrator", "Assessor", "Researcher", PUBLIC_SESSION_ROLE])
)


class SyntheticParticipantRequest(BaseModel):
    age_months: int = Field(default=24, ge=0, le=120)
    biological_sex: str = Field(default="male")
    label: Optional[str] = Field(default="Developer Synthetic Test Case")


@router.get("/assets", summary="List Non-Clinical Sample Media Assets & Artificial Questionnaire Cases")
def list_dev_testing_assets(_user: Any = SESSION_OR_STAFF):
    """Returns sample synthetic photo/video metadata and artificial questionnaire test cases for developer testing."""
    return DevTestingService.get_assets_and_cases()


@router.get("/sample-media/{asset_key}", summary="Download Non-Clinical Synthetic Sample Photo or Video")
def download_sample_dev_media(asset_key: str, _user: Any = SESSION_OR_STAFF):
    """Streams a clearly labelled non-clinical synthetic PNG or MP4 for local pipeline testing."""
    info = DevTestingService.resolve_sample_media(asset_key)
    return FileResponse(
        path=str(info["path"]),
        media_type=info["mime_type"],
        filename=info["filename"],
    )


@router.post(
    "/synthetic-participant",
    response_model=PatientResponse,
    status_code=201,
    summary="Create Isolated Synthetic Test Profile (SYN-TEST-*)",
)
def create_synthetic_test_participant(
    payload: Optional[SyntheticParticipantRequest] = None,
    age_months: Optional[int] = Query(default=None, ge=0, le=120),
    db: Session = Depends(get_db),
    current_user: Any = SESSION_OR_STAFF,
):
    """
    Creates a strictly segregated synthetic participant (is_synthetic=True, SYN-TEST-*)
    so developers can test all 6 modules without mixing synthetic test rows into real research cohorts.
    """
    req = payload or SyntheticParticipantRequest()
    eff_age = age_months if age_months is not None else req.age_months
    return DevTestingService.create_synthetic_test_participant(
        db=db,
        current_user=current_user,
        age_months=eff_age,
        biological_sex=req.biological_sex,
        label=req.label,
    )
