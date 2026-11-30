"""
NeuroScreen AI — Phase 6: Real-World ML Validation, Data Collection Protocol,
Dataset Quarantine, and Child-Level Validation Framework.

Strict Scientific & Clinical Safety Guarantees:
1. Prevents synthetic datasets and synthetic model checkpoints from generating real-world clinical predictions.
2. Quarantines corrupted or age-mismatched public benchmark files (e.g. Autism_Screening_Data_Combined.csv).
3. Defines the 0-36 month separated multimodal data dictionary (Questionnaire, Photo, Video, Live Camera, Eye-Gaze).
4. Enforces independent child-level train/validation/test partitioning and forbids merging visual CV features
   with questionnaire models until an appropriately labelled joint clinical dataset is verified.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold


PHASE6_PROTOCOL_VERSION = "NS-PHASE6-COLL-v1.0"

# Datasets explicitly blocked from real-world toddler clinical ML training
QUARANTINED_CLINICAL_TRAINING_DATASETS = {
    "Autism_Screening_Data_Combined.csv": (
        "QUARANTINED_CORRUPTED_LABELS: Contains 1,054 toddler rows (Age <= 3) matching "
        "toddler_autism_dataset_july_2018.csv whose positive labels (728 rows) were all flipped to 'NO', "
        "collapses months to years, mixes Q-CHAT-10 and AQ-10 instruments, and has 847 excess duplicate rows."
    ),
    "uploaded_Autism_Screening_Data_Combined.csv": (
        "QUARANTINED_CORRUPTED_LABELS: Byte-identical copy of Autism_Screening_Data_Combined.csv with corrupted toddler labels."
    ),
    "Autism-Adult-Data.csv": (
        "EXCLUDED_ADULT_COHORT: Covers adults (17-383 outlier years) scored via AQ-10-Adult (cutoff >= 7), "
        "not children aged 0-36 months."
    ),
    "Autism-Adult-Data.arff": (
        "EXCLUDED_ADULT_COHORT: WEKA ARFF duplicate of Autism-Adult-Data.csv; adult cohort only."
    ),
}

EXTERNAL_VALIDATION_ONLY_DATASETS = {
    "polish_toddler_qchat.sav": (
        "EXTERNAL_VALIDATION_ONLY: Polish Toddler Clinical Cohort (N=252, ages 18-24m, community-based clinical ASD labels). "
        "Must remain strictly held out from training, imputation, and threshold tuning."
    ),
    "QCHAT_dataset2_mendeley.sav": (
        "EXTERNAL_VALIDATION_ONLY: Byte-identical source copy of polish_toddler_qchat.sav; strictly held out."
    ),
}

SEPARATED_OBSERVATION_MODALITIES = (
    "questionnaire",
    "photo",
    "video",
    "live_camera",
    "eye_gaze",
)


def compute_ece(y_true: Sequence[int], y_prob: Sequence[float], n_bins: int = 10) -> float:
    """Compute 10-bin Expected Calibration Error (ECE)."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_prob, dtype=float)
    if len(yt) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for idx in range(n_bins):
        mask = (yp >= bins[idx]) & (yp <= bins[idx + 1] if idx == n_bins - 1 else yp < bins[idx + 1])
        if np.any(mask):
            ece += (float(np.sum(mask)) / float(len(yt))) * abs(float(np.mean(yt[mask])) - float(np.mean(yp[mask])))
    return round(float(ece), 4)


def assert_clinical_dataset_allowed(dataset_filename: str, purpose: str = "training") -> None:
    """
    Block quarantined, adult-mismatched, or external-only datasets from inappropriate clinical ML training.
    Raises ValueError if dataset usage violates Phase 6 governance policy.
    """
    clean_name = Path(dataset_filename).name
    if clean_name in QUARANTINED_CLINICAL_TRAINING_DATASETS:
        raise ValueError(QUARANTINED_CLINICAL_TRAINING_DATASETS[clean_name])
    if purpose == "training" and clean_name in EXTERNAL_VALIDATION_ONLY_DATASETS:
        raise ValueError(EXTERNAL_VALIDATION_ONLY_DATASETS[clean_name])
    if "synthetic" in clean_name.lower() or clean_name.startswith("SYN"):
        raise ValueError("SYNTHETIC_DATASET_PROHIBITED: Synthetic datasets cannot be used for clinical ML training or predictions.")


def is_synthetic_identifier_or_source(
    participant_id: Optional[str] = None,
    source_name: Optional[str] = None,
    is_synthetic_flag: Optional[bool] = None,
) -> bool:
    """Identify synthetic datasets, cohorts, or participant identifiers."""
    if is_synthetic_flag:
        return True
    for text in (participant_id or "", source_name or ""):
        low = text.strip().lower()
        if low.startswith("syn") or low.startswith("sim-") or "synthetic" in low or "benchmark_generated" in low:
            return True
    return False


def audit_workspace_datasets(datasets_dir: Optional[Path] = None) -> Dict[str, Any]:
    """
    Read-only Phase 6 inventory of all dataset files in ml_engine/datasets/ plus known synthetic benchmark sources.
    """
    from ml_engine.config import get_datasets_dir
    base = datasets_dir or get_datasets_dir()
    entries: List[Dict[str, Any]] = []

    if base.exists():
        for path in sorted(base.iterdir()):
            if not path.is_file() or path.suffix.lower() not in {".csv", ".sav", ".arff"}:
                continue
            sha = hashlib.sha256(path.read_bytes()).hexdigest()
            name = path.name
            quarantined_reason = QUARANTINED_CLINICAL_TRAINING_DATASETS.get(name)
            ext_only_reason = EXTERNAL_VALIDATION_ONLY_DATASETS.get(name)
            entries.append({
                "filename": name,
                "size_bytes": path.stat().st_size,
                "sha256": sha,
                "format": path.suffix.lower().lstrip("."),
                "quarantined_for_clinical_training": bool(quarantined_reason),
                "external_validation_only": bool(ext_only_reason),
                "governance_note": quarantined_reason or ext_only_reason or (
                    "QUESTIONNAIRE_RULE_BENCHMARK_ONLY: Questionnaire-derived label (sum(A1..A10)>=4); "
                    "not an independent clinical diagnosis. Requires Case_No & Qchat-10-Score exclusion and group splitting."
                ),
            })

    synthetic_sources = [
        {
            "source_id": "train_stacking_ensemble.generate_standardized_training_dataset",
            "records": 160,
            "weights_affected": ["stacking_ensemble.joblib", "rf_multimodal.joblib", "stacking_preprocessor.joblib"],
            "clinical_eligibility": "BLOCKED_FROM_REAL_PARTICIPANTS",
            "reason": "Synthetically generated Gaussian distributions around literature heuristics.",
        },
        {
            "source_id": "DatasetService.generate_benchmark_development_cohort",
            "records": "variable (is_synthetic=True, SYN-NS-*)",
            "clinical_eligibility": "BLOCKED_FROM_REAL_PARTICIPANTS",
            "reason": "Synthetic software testing records stored with is_synthetic=True segregation.",
        },
        {
            "source_id": "research.run_training_pipeline(train_on_benchmark=True)",
            "records": 60,
            "clinical_eligibility": "BLOCKED_FROM_PRODUCTION_WEIGHTS",
            "reason": "Synthetic np.random.randn dev smoke test.",
        },
    ]

    return {
        "datasets_directory": str(base),
        "dataset_files": entries,
        "synthetic_sources_identified": synthetic_sources,
        "paired_cv_questionnaire_clinical_dataset_available": False,
    }


def get_phase6_protocol() -> Dict[str, Any]:
    """Structured real-world clinical data collection protocol for Phase 6 (ages 0-36 months)."""
    return {
        "protocol_version": PHASE6_PROTOCOL_VERSION,
        "title": "NeuroScreen AI Prospective Real-World Clinical Validation & Multi-Stream Collection Protocol (0-36 Months)",
        "target_age_range_months": {"min": 0, "max": 36},
        "age_band_policies": {
            "0_to_11_months": {
                "classification": "OBSERVATION_ONLY_UNDER_12M",
                "ml_risk_scoring_allowed": False,
                "allowed_streams": ["photo", "video", "live_camera", "eye_gaze", "descriptive_milestones"],
                "note": "Q-CHAT-10 scores and autism risk probabilities are suspended under 12 months.",
            },
            "12_to_36_months": {
                "classification": "ELIGIBLE_TODDLER_SCREENING_12_36M",
                "ml_risk_scoring_allowed": True,
                "ml_scope": "Questionnaire triage support ONLY; visual CV features remain strictly decoupled.",
                "allowed_streams": list(SEPARATED_OBSERVATION_MODALITIES),
            },
        },
        "mandatory_governance_prerequisites": [
            "Approved Institutional Ethics / IRB protocol reference recorded before real child enrollment.",
            "Signed, dated parent or legal guardian informed consent verified prior to capturing any media or clinical data.",
            "Private authenticated/encrypted storage only; no identifiable child media may be collected without verified consent, IRB approval, and private storage controls.",
            "One immutable participant key (child_id / anonymized_id) assigned at enrollment to bind longitudinal sessions without storing direct PII.",
            "Immediate withdrawal and quarantine support: withdrawing consent halts capture and excludes all child records from future training cohorts.",
        ],
        "stream_separation_policy": (
            "Questionnaire, Photo, Video, Live Camera, Eye-Gaze, and Clinician-Reviewed Reference Outcomes MUST be stored "
            "as separate typed data streams linked by immutable child_id and session timestamp. Visual CV features must NEVER "
            "be merged with questionnaire ML until a single prospectively collected, clinician-labeled joint cohort is validated."
        ),
    }


def get_guardian_consent_workflow() -> Dict[str, Any]:
    """Step-by-step parent/legal guardian consent workflow before data capture or clinical labeling."""
    return {
        "workflow_version": PHASE6_PROTOCOL_VERSION,
        "child_assent_policy": "Under 36 months (<7 years): child assent is marked 'not_applicable'; parent/legal guardian proxy consent is mandatory.",
        "steps": [
            {
                "step": 1,
                "code": "ETHICS_AND_SITE_VERIFICATION",
                "title": "Verify Institutional Ethics / IRB Approval",
                "required_fields": ["ethics_approval_ref", "protocol_version", "site_id"],
                "blocking_rule": "Real-child enrollment cannot open without a verified IRB / Ethics reference.",
            },
            {
                "step": 2,
                "code": "PLAIN_LANGUAGE_DISCLOSURE",
                "title": "Present Non-Diagnostic & Privacy Disclosures",
                "disclosures": [
                    "NeuroScreen AI is a screening-support and developmental observation research platform, not a medical diagnosis.",
                    "Standard webcam eye-gaze estimation provides coarse exploratory measurements and is not clinical infrared eye tracking.",
                    "Private video/photo media remain isolated in private storage and are never shared publicly.",
                ],
            },
            {
                "step": 3,
                "code": "GUARDIAN_AUTHORITY_AND_SIGNATURE",
                "title": "Record Guardian Identity Role & Informed Consent",
                "required_fields": ["guardian_relationship", "consent_status", "consent_date"],
                "allowed_guardian_relationships": ["Parent", "Legal Guardian", "Authorized Caregiver"],
                "blocking_rule": "Guardian relationship and explicit consent_status='granted' are enforced server-side before media, questionnaire, or reference outcome intake.",
            },
            {
                "step": 4,
                "code": "GRANULAR_OPT_IN_PERMISSIONS",
                "title": "Separate Media & Research Model Training Authorizations",
                "permissions": [
                    "allow_questionnaire_collection",
                    "allow_photo_video_capture",
                    "allow_eye_gaze_recording",
                    "media_training_authorized (default False — separate explicit opt-in required)",
                ],
            },
            {
                "step": 5,
                "code": "WITHDRAWAL_RIGHT_ACKNOWLEDGMENT",
                "title": "Enable One-Action Consent Withdrawal & Media Quarantine",
                "endpoint": "POST /api/v1/research/consent/{patient_id}/withdraw",
                "effect": "Marks consent_status='withdrawn', stamps consent_withdrawn_at, blocks future capture, quarantines media streaming, and excludes participant from training exports.",
            },
        ],
    }


def get_0_36m_data_dictionary() -> Dict[str, Any]:
    """Structured Phase 6 data dictionary for children aged 0-36 months with separated modalities and clinician reference outcomes."""
    return {
        "schema_version": PHASE6_PROTOCOL_VERSION,
        "target_age_months": {"min": 0, "max": 36},
        "streams": {
            "participant_and_consent": [
                {"field": "child_id", "type": "string (anonymized UUID/NS-ID)", "required": True, "notes": "Immutable grouping key across all sessions; zero direct PII."},
                {"field": "age_months", "type": "integer", "range": "0-36", "required": True, "notes": "Completed months at assessment date."},
                {"field": "biological_sex", "type": "enum", "allowed": ["male", "female", "other"], "required": True},
                {"field": "consent_status", "type": "enum", "allowed": ["pending", "granted", "withdrawn", "declined"], "required": True},
                {"field": "guardian_relationship", "type": "string", "required": True, "notes": "Required when consent_status='granted'."},
                {"field": "ethics_approval_ref", "type": "string", "required_for_real_research": True},
                {"field": "assessment_date", "type": "ISO-8601 datetime", "required": True},
                {"field": "is_synthetic", "type": "boolean", "required": True, "notes": "Strictly False for all real participants."},
            ],
            "questionnaire": [
                {"field": "qchat_a1..qchat_a10", "type": "integer (0 or 1)", "age_applicable": "12-36m (descriptive only <12m)", "required": True},
                {"field": "qchat_10_total_score", "type": "integer (0-10)", "notes": "Derived as sum(A1..A10); NEVER included as an ML training feature (target leakage)."},
                {"field": "respondent_role", "type": "enum", "allowed": ["parent", "guardian", "educator", "clinician"]},
                {"field": "jaundice_history", "type": "enum", "allowed": ["yes", "no", "unknown"]},
                {"field": "family_asd_history", "type": "enum", "allowed": ["yes", "no", "unknown"]},
            ],
            "photo": [
                {"field": "media_id", "type": "uuid", "required": True},
                {"field": "capture_timestamp", "type": "ISO-8601 datetime", "required": True},
                {"field": "task_context", "type": "enum", "allowed": ["free_play", "structured_tabletop", "caregiver_interaction", "classroom"]},
                {"field": "resolution_width_px", "type": "integer", "min": 224},
                {"field": "resolution_height_px", "type": "integer", "min": 224},
                {"field": "mean_brightness", "type": "float (0-255)"},
                {"field": "laplacian_sharpness", "type": "float"},
                {"field": "pose_landmarks_detected_ratio", "type": "float (0.0-1.0)"},
                {"field": "hand_landmarks_detected_count", "type": "integer (0-2)"},
                {"field": "face_landmarks_detected", "type": "boolean"},
            ],
            "video": [
                {"field": "media_id", "type": "uuid", "required": True},
                {"field": "duration_seconds", "type": "float", "range": "3.0-600.0"},
                {"field": "fps", "type": "float"},
                {"field": "readable_frame_count", "type": "integer"},
                {"field": "dropped_corrupted_frame_count", "type": "integer"},
                {"field": "pose_valid_frame_ratio", "type": "float (0.0-1.0)"},
                {"field": "hand_presence_ratio", "type": "float (0.0-1.0)"},
                {"field": "person_detection_coverage", "type": "float (0.0-1.0)"},
                {"field": "temporal_pose_speed_mean", "type": "float (nullable when coverage insufficient)"},
                {"field": "temporal_wrist_speed_mean", "type": "float (nullable)"},
                {"field": "pointing_like_events_count", "type": "integer (nullable)"},
                {"field": "repetitive_oscillation_episodes", "type": "integer (nullable)"},
            ],
            "live_camera": [
                {"field": "media_id", "type": "uuid", "required": True},
                {"field": "session_consent_verified", "type": "boolean", "required": True},
                {"field": "sensor_type", "type": "string", "fixed_default": "standard_rgb_webcam"},
                {"field": "duration_seconds", "type": "float", "range": "3.0-600.0"},
                {"field": "achieved_fps", "type": "float"},
                {"field": "tracking_coverage_percent", "type": "float (0.0-100.0)"},
            ],
            "eye_gaze": [
                {"field": "sensor_architecture", "type": "enum", "allowed": ["webcam_exploratory", "infrared_pupil_corneal"], "required": True},
                {"field": "calibrated_for_screen_gaze", "type": "boolean", "required": True},
                {"field": "face_detection_coverage_ratio", "type": "float (0.0-1.0)"},
                {"field": "iris_landmarks_coverage_ratio", "type": "float (0.0-1.0)"},
                {"field": "left_iris_center_norm", "type": "tuple(x, y) nullable"},
                {"field": "right_iris_center_norm", "type": "tuple(x, y) nullable"},
                {"field": "relative_horizontal_gaze_offset", "type": "float (-1.0 to 1.0, nullable)"},
                {"field": "relative_vertical_gaze_offset", "type": "float (-1.0 to 1.0, nullable)"},
                {"field": "head_pose_yaw_pitch_roll", "type": "dict nullable"},
                {"field": "rapid_gaze_shift_count", "type": "integer nullable (computed only when sampling quality permits)"},
                {"field": "fixation_like_period_count", "type": "integer nullable (computed only when sampling quality permits)"},
                {"field": "missing_landmark_reason", "type": "string nullable"},
            ],
            "clinician_reference_outcome": [
                {"field": "outcome_id", "type": "uuid", "required": True},
                {"field": "child_id", "type": "string (anonymized UUID/NS-ID)", "required": True},
                {"field": "assessment_date", "type": "ISO-8601 datetime", "required": True},
                {"field": "clinician_reviewer_role", "type": "enum", "allowed": ["Developmental Pediatrician", "Child Psychiatrist", "Clinical Psychologist", "Multidisciplinary Diagnostic Team"], "required": True},
                {"field": "diagnostic_standard", "type": "enum", "allowed": ["ADOS-2 + ADI-R + DSM-5", "ADOS-2 + Clinical Consensus", "DSM-5 Multidisciplinary Assessment", "Community Clinical Diagnosis", "Structured Developmental Follow-up Pending"], "required": True},
                {"field": "reference_outcome_category", "type": "enum", "allowed": ["ASD_CONFIRMED", "NON_ASD_TYPICAL", "NON_ASD_OTHER_DELAY", "INCONCLUSIVE_FOLLOWUP_REQUIRED"], "required": True},
                {"field": "binary_reference_label", "type": "integer (0 or 1, nullable for inconclusive)", "notes": "1=ASD_CONFIRMED, 0=NON_ASD_TYPICAL/NON_ASD_OTHER_DELAY. Derived strictly from clinician review, NEVER from questionnaire cutoff or prior ML predictions."},
                {"field": "ethics_approval_ref", "type": "string", "required": True},
            ],
        },
    }


class ChildLevelValidationPlanner:
    """
    Phase 6 independent child-level train / validation / holdout test partitioner and readiness gate.
    Ensures zero child or repeated-session overlap across splits and keeps visual modalities strictly separate
    from questionnaire models until an audited paired clinical cohort exists.
    """

    @staticmethod
    def build_disjoint_child_splits(
        child_ids: Sequence[str],
        y_labels: Sequence[int],
        test_fraction: float = 0.20,
        n_inner_cv_folds: int = 5,
        random_state: int = 42,
    ) -> Dict[str, Any]:
        if len(child_ids) != len(y_labels):
            raise ValueError("child_ids and y_labels must have identical length.")
        n_rows = len(child_ids)
        groups = np.asarray([str(cid) for cid in child_ids])
        y = np.asarray(y_labels, dtype=int)
        unique_children = np.unique(groups)

        if len(unique_children) < 5:
            raise ValueError(
                f"At least 5 unique children are required for independent holdout + CV splitting (got {len(unique_children)})."
            )

        # Outer child-level holdout split
        outer_splits = max(2, int(round(1.0 / max(0.1, min(0.4, test_fraction)))))
        X_dummy = np.zeros((n_rows, 1))
        try:
            outer_cv = StratifiedGroupKFold(n_splits=outer_splits, shuffle=True, random_state=random_state)
            dev_idx, test_idx = next(outer_cv.split(X_dummy, y, groups=groups))
        except Exception:
            outer_cv = GroupKFold(n_splits=outer_splits)
            dev_idx, test_idx = next(outer_cv.split(X_dummy, y, groups=groups))

        dev_children = set(groups[dev_idx])
        test_children = set(groups[test_idx])
        if not dev_children.isdisjoint(test_children):
            raise AssertionError("Leakage detected: child_id appeared in both dev and holdout test splits.")

        # Inner CV on development slice ONLY
        dev_y = y[dev_idx]
        dev_groups = groups[dev_idx]
        dev_unique = np.unique(dev_groups)
        effective_folds = min(n_inner_cv_folds, len(dev_unique))
        if effective_folds < 2:
            raise ValueError("Insufficient unique children in development partition for inner cross-validation.")

        try:
            inner_cv = StratifiedGroupKFold(n_splits=effective_folds, shuffle=True, random_state=random_state)
            inner_raw = list(inner_cv.split(np.zeros((len(dev_idx), 1)), dev_y, groups=dev_groups))
        except Exception:
            inner_cv = GroupKFold(n_splits=effective_folds)
            inner_raw = list(inner_cv.split(np.zeros((len(dev_idx), 1)), dev_y, groups=dev_groups))

        inner_folds: List[Tuple[np.ndarray, np.ndarray]] = []
        for tr_rel, val_rel in inner_raw:
            tr_abs = dev_idx[tr_rel]
            val_abs = dev_idx[val_rel]
            tr_c = set(groups[tr_abs])
            val_c = set(groups[val_abs])
            if not tr_c.isdisjoint(val_c) or not val_c.isdisjoint(test_children):
                raise AssertionError("Leakage detected across inner CV or outer test child_ids.")
            inner_folds.append((tr_abs, val_abs))

        return {
            "total_records": n_rows,
            "unique_children_total": len(unique_children),
            "dev_indices": dev_idx,
            "test_indices": test_idx,
            "inner_folds": inner_folds,
            "dev_unique_children": len(dev_children),
            "test_unique_children": len(test_children),
            "zero_child_overlap_verified": True,
        }

    @staticmethod
    def verify_modality_isolation(requested_modalities: Sequence[str], paired_joint_dataset_verified: bool = False) -> Dict[str, Any]:
        """
        Enforces separation between visual observation streams and questionnaire ML
        until an appropriately clinician-labeled paired joint dataset is validated.
        """
        mods = {m.strip().lower() for m in requested_modalities}
        has_questionnaire = "questionnaire" in mods
        visual_mods = mods.intersection({"photo", "video", "live_camera", "eye_gaze", "visual_cv"})
        if has_questionnaire and visual_mods and not paired_joint_dataset_verified:
            return {
                "allowed": False,
                "status": "MODALITY_SEPARATION_ENFORCED",
                "reason": (
                    "Visual observation models (photo, video, live_camera, eye_gaze) must remain separate "
                    "from questionnaire ML models until a prospectively labeled joint dataset is available and audited."
                ),
                "visual_modalities": sorted(visual_mods),
            }
        return {
            "allowed": True,
            "status": "MODALITY_SCOPE_VALID",
            "modalities": sorted(mods),
        }

    @staticmethod
    def evaluate_clinical_accuracy_claim_gate(
        unique_children_external: int,
        external_cohort_is_clinical_diagnosis: bool,
        external_cohort_is_synthetic: bool,
        child_disjointness_verified: bool,
        roc_auc: Optional[float] = None,
        ece: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Determine whether independent clinical accuracy claims are permitted.
        Blocks claims on synthetic data, questionnaire-rule targets, ungrouped splits, or N < 100 children.
        """
        reasons: List[str] = []
        if external_cohort_is_synthetic:
            reasons.append("Cohort is synthetic; clinical accuracy claims are strictly prohibited.")
        if not external_cohort_is_clinical_diagnosis:
            reasons.append("Target outcomes are not independent clinician-reviewed diagnostic references.")
        if not child_disjointness_verified:
            reasons.append("Child-level disjoint partitioning has not been cryptographically/programmatically verified.")
        if unique_children_external < 100:
            reasons.append(f"Independent validation cohort size (N={unique_children_external}) is below recommended clinical validation threshold (>= 100 unique children).")
        if roc_auc is None or ece is None:
            reasons.append("Missing external discrimination (ROC-AUC) or probability calibration (ECE) metrics.")

        return {
            "clinical_diagnostic_claim_permitted": False,  # NeuroScreen AI is strictly screening-support, never diagnostic
            "clinical_screening_validation_claim_permitted": len(reasons) == 0,
            "blocking_reasons": reasons,
        }
