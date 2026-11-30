"""
NeuroScreen AI — Non-Clinical Sample Test Media & Artificial Screening Cases
Provides clearly labelled, self-generated synthetic sample images, videos, and artificial
questionnaire test cases strictly for DEVELOPMENT-ONLY pipeline testing.
Zero real child media, zero copyrighted external portraits, zero fabricated diagnoses.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np


ROOT_DIR = Path(__file__).resolve().parents[2]
SAMPLE_MEDIA_DIR = Path(
    os.environ.get("SAMPLE_MEDIA_DIR") or (ROOT_DIR / "storage" / "sample_test_media")
)

SAMPLE_LICENSE = "CC0-1.0 / Self-Generated OpenCV Non-Clinical Developer Test Asset"

SYNTHETIC_QUESTIONNAIRE_TEST_CASES: List[Dict[str, Any]] = [
    {
        "case_id": "SYN-TEST-INFANT-08M",
        "label": "SYNTHETIC TEST DATA — Infant 8 Months (Observation-Only Gate)",
        "age_months": 8,
        "biological_sex": "female",
        "qchat_items": {"a1": 1, "a2": 1, "a3": 1, "a4": 1, "a5": 0, "a6": 0, "a7": 0, "a8": 0, "a9": 0, "a10": 0},
        "expected_policy": "OBSERVATION_ONLY_UNDER_12M (ML probability withheld)",
        "clinical_diagnosis_assigned": False,
        "note": "Artificial test case verifying <12m observation-only policy.",
    },
    {
        "case_id": "SYN-TEST-TODDLER-24M-LOW",
        "label": "SYNTHETIC TEST DATA — Toddler 24 Months (Low-Indicator Pattern, Score 1/10)",
        "age_months": 24,
        "biological_sex": "male",
        "qchat_items": {"a1": 0, "a2": 0, "a3": 0, "a4": 0, "a5": 0, "a6": 0, "a7": 0, "a8": 0, "a9": 0, "a10": 1},
        "expected_policy": "ELIGIBLE_TODDLER_SCREENING_12_36M (Below cutoff <4; calibrated model runs)",
        "clinical_diagnosis_assigned": False,
        "note": "Artificial low-indicator test pattern (not a real clinical participant).",
    },
    {
        "case_id": "SYN-TEST-TODDLER-30M-HIGH",
        "label": "SYNTHETIC TEST DATA — Toddler 30 Months (High-Indicator Pattern, Score 8/10)",
        "age_months": 30,
        "biological_sex": "male",
        "qchat_items": {"a1": 1, "a2": 1, "a3": 1, "a4": 1, "a5": 1, "a6": 1, "a7": 1, "a8": 1, "a9": 0, "a10": 0},
        "expected_policy": "ELIGIBLE_TODDLER_SCREENING_12_36M (Cutoff >=4 met; calibrated model runs)",
        "clinical_diagnosis_assigned": False,
        "note": "Artificial elevated-indicator test pattern (not a confirmed ASD diagnosis).",
    },
    {
        "case_id": "SYN-TEST-CHILD-42M-OUTSIDE",
        "label": "SYNTHETIC TEST DATA — Child 42 Months (Outside 12-36m Toddler Window)",
        "age_months": 42,
        "biological_sex": "female",
        "qchat_items": {"a1": 1, "a2": 1, "a3": 0, "a4": 1, "a5": 0, "a6": 1, "a7": 0, "a8": 1, "a9": 0, "a10": 0},
        "expected_policy": "OUTSIDE_VALIDATED_AGE_RANGE_OVER_36M (Toddler ML & synthetic stacking withheld)",
        "clinical_diagnosis_assigned": False,
        "note": "Artificial test case verifying age > 36m toddler cutoff.",
    },
]


def _draw_synthetic_reference_frame(
    width: int = 640,
    height: int = 480,
    phase: float = 0.0,
    mode: str = "figure",
) -> np.ndarray:
    """Render a high-contrast, watermarked non-clinical OpenCV synthetic test frame."""
    frame = np.full((height, width, 3), 232, dtype=np.uint8)

    # Subtle textured background for measurable sharpness/contrast
    for y in range(40, height - 40, 24):
        cv2.line(frame, (24, y), (width - 24, y), (218, 224, 232), 1)
    for x in range(24, width - 24, 24):
        cv2.line(frame, (x, 40), (x, height - 40), (222, 226, 234), 1)

    if mode == "no_landmarks":
        # Smooth blurred geometric calibration card without face/pose/hand structures
        cv2.rectangle(frame, (80, 90), (width - 80, height - 90), (170, 180, 195), -1)
        frame = cv2.GaussianBlur(frame, (21, 21), 5.0)
        cv2.putText(
            frame,
            "SYNTHETIC TEST CARD (NO LANDMARKS)",
            (72, height // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (45, 55, 72),
            2,
            cv2.LINE_AA,
        )
    else:
        cx = int(width * 0.5 + np.sin(phase) * 28)
        cy = int(height * 0.55)
        head_x = int(cx + np.sin(phase * 1.5) * 10)
        head_y = int(cy - 105)

        # Torso & shoulders (articulated non-clinical figure)
        cv2.rectangle(frame, (cx - 48, cy - 45), (cx + 48, cy + 95), (62, 92, 128), -1)
        cv2.rectangle(frame, (cx - 48, cy - 45), (cx + 48, cy + 95), (30, 41, 59), 2)

        # Left & right arms/hands (moving wrists across time for temporal extraction)
        lh_x = int(cx - 105 - np.cos(phase * 2.0) * 22)
        lh_y = int(cy - 5 + np.sin(phase * 2.0) * 38)
        rh_x = int(cx + 105 + np.cos(phase * 2.0) * 22)
        rh_y = int(cy - 15 - np.sin(phase * 2.0) * 38)
        cv2.line(frame, (cx - 48, cy - 35), (lh_x, lh_y), (51, 65, 85), 10)
        cv2.line(frame, (cx + 48, cy - 35), (rh_x, rh_y), (51, 65, 85), 10)
        cv2.circle(frame, (lh_x, lh_y), 14, (210, 175, 148), -1)
        cv2.circle(frame, (rh_x, rh_y), 14, (210, 175, 148), -1)

        # Head + symmetric eyes/iris + tabletop reference object
        cv2.circle(frame, (head_x, head_y), 46, (218, 186, 160), -1)
        cv2.circle(frame, (head_x, head_y), 46, (71, 85, 105), 2)
        gaze_dx = int(np.sin(phase * 2.0) * 4)
        for ex in (head_x - 16, head_x + 16):
            cv2.ellipse(frame, (ex, head_y - 6), (9, 5), 0, 0, 360, (255, 255, 255), -1)
            cv2.circle(frame, (ex + gaze_dx, head_y - 6), 4, (30, 64, 175), -1)
        cv2.ellipse(frame, (head_x, head_y + 18), (12, 5), 0, 0, 180, (120, 72, 72), 2)

        # Reference toy-like block beside figure
        bx = int(width * 0.78 + np.sin(phase) * 18)
        cv2.rectangle(frame, (bx, height - 135), (bx + 54, height - 81), (14, 165, 233), -1)
        cv2.rectangle(frame, (bx, height - 135), (bx + 54, height - 81), (15, 23, 42), 2)

    # Prominent non-clinical developer watermark banner
    cv2.rectangle(frame, (0, 0), (width, 34), (88, 28, 135), -1)
    cv2.putText(
        frame,
        "SYNTHETIC TEST MEDIA - NOT A REAL CHILD / NON-CLINICAL",
        (16, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.rectangle(frame, (0, height - 28), (width, height), (15, 23, 42), -1)
    cv2.putText(
        frame,
        "NeuroScreen AI Dev Testing Mode • OpenCV Quality & Pipeline Verification",
        (16, height - 9),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (226, 232, 240),
        1,
        cv2.LINE_AA,
    )
    return frame


def ensure_sample_test_media(force: bool = False) -> Dict[str, Path]:
    """Ensure sample non-clinical test PNG and MP4 assets exist on disk."""
    SAMPLE_MEDIA_DIR.mkdir(parents=True, exist_ok=True)
    portrait_path = SAMPLE_MEDIA_DIR / "dev_sample_portrait.png"
    blank_path = SAMPLE_MEDIA_DIR / "dev_sample_no_landmarks.png"
    video_path = SAMPLE_MEDIA_DIR / "dev_sample_movement.mp4"

    if force or not portrait_path.exists():
        img = _draw_synthetic_reference_frame(640, 480, phase=0.4, mode="figure")
        cv2.imwrite(str(portrait_path), img)

    if force or not blank_path.exists():
        img_blank = _draw_synthetic_reference_frame(480, 360, phase=0.0, mode="no_landmarks")
        cv2.imwrite(str(blank_path), img_blank)

    if force or not video_path.exists():
        fps = 15.0
        n_frames = 60  # 4.0 seconds (within 3-600s OpenCV validation bounds)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(video_path), fourcc, fps, (640, 480))
        if not writer.isOpened():
            raise RuntimeError("Failed to initialize OpenCV VideoWriter for dev_sample_movement.mp4")
        try:
            for idx in range(n_frames):
                phase = (2.0 * np.pi * idx) / 30.0
                frame = _draw_synthetic_reference_frame(640, 480, phase=phase, mode="figure")
                writer.write(frame)
        finally:
            writer.release()

    return {
        "photo": portrait_path,
        "photo_no_landmarks": blank_path,
        "video": video_path,
    }


def get_sample_media_catalog() -> Dict[str, Any]:
    """Return sample non-clinical media asset descriptors & artificial Q-CHAT test cases."""
    paths = ensure_sample_test_media()
    return {
        "mode": "DEVELOPMENT_SYNTHETIC_TESTING_ONLY",
        "clinical_use_prohibited": True,
        "sample_assets": [
            {
                "key": "photo",
                "filename": paths["photo"].name,
                "media_type": "image",
                "mime_type": "image/png",
                "size_bytes": paths["photo"].stat().st_size,
                "license": SAMPLE_LICENSE,
                "description": "High-contrast synthetic non-clinical reference figure for OpenCV brightness, sharpness, contrast, and static landmark inspection.",
            },
            {
                "key": "photo_no_landmarks",
                "filename": paths["photo_no_landmarks"].name,
                "media_type": "image",
                "mime_type": "image/png",
                "size_bytes": paths["photo_no_landmarks"].stat().st_size,
                "license": SAMPLE_LICENSE,
                "description": "Blurred calibration card intentionally containing no face/hand/pose landmarks to verify explicit missing-landmark messaging.",
            },
            {
                "key": "video",
                "filename": paths["video"].name,
                "media_type": "video",
                "mime_type": "video/mp4",
                "size_bytes": paths["video"].stat().st_size,
                "duration_seconds": 4.0,
                "fps": 15.0,
                "license": SAMPLE_LICENSE,
                "description": "4.0-second synthetic OpenCV movement sequence (15 fps) for Phase 1-3 video validation, temporal pipeline, and tracking coverage checks.",
            },
        ],
        "questionnaire_test_cases": SYNTHETIC_QUESTIONNAIRE_TEST_CASES,
    }
