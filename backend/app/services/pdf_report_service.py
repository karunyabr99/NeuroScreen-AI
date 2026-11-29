import os
import io
import textwrap
from datetime import datetime
from typing import Dict, Any, Optional, List

# Set non-interactive backend for matplotlib
os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib"
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.patches as patches

class PdfReportService:
    @staticmethod
    def generate_research_summary_pdf(
        session_data: Dict[str, Any],
        patient_data: Dict[str, Any]
    ) -> bytes:
        """
        Generates a publication-grade vector PDF titled:
        'De-identified Research Screening Summary'
        Complies strictly with Module 7 (Non-diagnostic, research limitations, de-identified).
        """
        buf = io.BytesIO()

        with PdfPages(buf) as pdf:
            fig = plt.figure(figsize=(8.5, 11), dpi=150)
            fig.patch.set_facecolor("#ffffff")
            ax = fig.add_axes([0, 0, 1, 1])
            ax.set_xlim(0, 8.5)
            ax.set_ylim(0, 11)
            ax.axis("off")

            # 1. Header Bar
            is_synthetic = bool(patient_data.get("is_synthetic", False))
            model_ver = str(session_data.get("model_version") or "ensemble-v1.0-uncalibrated")
            mv_lower = model_ver.lower()
            is_quarantined_legacy = (not is_synthetic) and (
                mv_lower.startswith("stacking_ensemble")
                or mv_lower.startswith("rf_multimodal")
                or "unverified" in mv_lower
            )
            protocol_display = str(
                session_data.get("protocol_version")
                or patient_data.get("protocol_version")
                or "NS-DATA-COLL-v1.0"
            )

            header_color = "#7e22ce" if is_synthetic else ("#b45309" if is_quarantined_legacy else "#0284c7")
            header_rect = patches.Rectangle((0.5, 9.8), 7.5, 0.75, facecolor=header_color, edgecolor="none")
            ax.add_patch(header_rect)
            ax.text(0.7, 10.25, "NEUROSCREEN AI", fontsize=15, fontweight="bold", color="#ffffff")
            ax.text(0.7, 9.95, "De-identified Research Screening Summary", fontsize=12, fontweight="medium", color="#e0f2fe")
            ax.text(6.0, 10.15, "SYNTHETIC TEST DATA" if is_synthetic else "RESEARCH PROTOCOL", fontsize=8, fontweight="bold", color="#bae6fd")
            ax.text(6.0, 9.95, protocol_display[:28], fontsize=8, color="#ffffff", fontfamily="monospace")

            # 2. Metadata Grid
            ax.text(0.5, 9.45, "1. PARTICIPANT, CONSENT & PROVENANCE METADATA", fontsize=10, fontweight="bold", color="#0f172a")
            ax.plot([0.5, 8.0], [9.38, 9.38], color="#cbd5e1", linewidth=0.8)

            anonymized_id = patient_data.get("anonymized_id", "NS-UNKNOWN")
            age_months = patient_data.get("age_months")
            try:
                age_val = int(float(age_months))
                age_str = f"{age_val} months ({age_val // 12}y {age_val % 12}m)"
            except (ValueError, TypeError):
                age_val = None
                age_str = f"{age_months} months" if age_months is not None else "N/A"

            bio_sex = str(patient_data.get("biological_sex") or "Not recorded").capitalize()
            referral = patient_data.get("referral_source") or "Not recorded"
            raw_ethics = (patient_data.get("ethics_approval_ref") or "").strip()
            raw_consent = str(patient_data.get("consent_status") or "pending").strip().lower()
            consent_ver = patient_data.get("consent_version") or "Not recorded"
            consent_date_str = str(patient_data.get("consent_date") or "")[:10] or "N/A"

            if is_synthetic:
                ethics_ref = raw_ethics or "Not applicable — synthetic test profile"
                consent_status_str = f"{raw_consent.upper()} (SYNTHETIC NON-CLINICAL TEST)"
                provenance_label = "Synthetic / Developer Software Testing Cohort (Non-Clinical)"
            elif is_quarantined_legacy:
                ethics_ref = raw_ethics or "Unverified"
                consent_status_str = f"{raw_consent.upper()} (LEGACY QUARANTINED RECORD)"
                provenance_label = "Quarantined Legacy Synthetic-Model Session (Unverified)"
            else:
                ethics_ref = raw_ethics or "Unverified / missing IRB reference"
                consent_status_str = f"{raw_consent.upper()} (Ver: {consent_ver}, Date: {consent_date_str})"
                provenance_label = "Real Research Participant Cohort (Screening Support Only)"

            created_at = session_data.get("created_at") or datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")
            site_label = patient_data.get("data_collection_site") or ("Synthetic demonstration" if is_synthetic else "Not recorded")

            meta_text_left = (
                f"• Participant Identifier: {anonymized_id}\n"
                f"• Age in Months: {age_str}\n"
                f"• Biological Sex: {bio_sex}\n"
                f"• Provenance: {provenance_label[:54]}"
            )
            meta_text_right = (
                f"• Ethics / IRB Ref: {ethics_ref}\n"
                f"• Guardian Consent: {consent_status_str}\n"
                f"• Assessment Date: {str(created_at)[:10]} | Referral: {str(referral)[:22]}\n"
                f"• Data Collection Site: {site_label}"
            )
            ax.text(0.55, 8.60, meta_text_left, fontsize=8.5, color="#334155", linespacing=1.45)
            ax.text(4.35, 8.60, meta_text_right, fontsize=8.5, color="#334155", linespacing=1.45)

            # 3. Completed Modules & Modality Quality
            ax.text(0.5, 8.20, "2. COMPLETED ASSESSMENT MODULES & SENSOR QUALITY", fontsize=10, fontweight="bold", color="#0f172a")
            ax.plot([0.5, 8.0], [8.13, 8.13], color="#cbd5e1", linewidth=0.8)

            modalities = session_data.get("modalities_included") or []
            mod_text = (
                f"• Behavioral / Questionnaire Intake: {'Recorded' if 'behavioral' in modalities else 'Not recorded'}\n"
                f"• Visual / Ocular Observations: {'Recorded (webcam exploratory — non-IR)' if 'visual_gaze' in modalities else 'Not recorded'}\n"
                f"• Acoustic Prosody: {'Recorded' if 'acoustic_prosody' in modalities else 'Not recorded'}\n"
                "• Visual & Questionnaire Modality Rule: Strictly separated (never combined into an autism score)\n"
                "• Clinical Diagnostic Certification: None (screening-support research summary only)"
            )
            ax.text(0.6, 7.22, mod_text, fontsize=8.5, color="#334155", linespacing=1.38)

            # 4. Model Availability & Screening Output
            ax.text(0.5, 6.88, "3. MODEL AVAILABILITY & RESEARCH SCREENING RESULT", fontsize=10, fontweight="bold", color="#0f172a")
            ax.plot([0.5, 8.0], [6.81, 6.81], color="#cbd5e1", linewidth=0.8)

            raw_calibrated = bool(session_data.get("is_calibrated", False))
            raw_risk_tier = str(session_data.get("risk_tier") or "INCONCLUSIVE_MODEL_UNCALIBRATED")
            score = session_data.get("composite_risk_score")

            effective_calibrated = raw_calibrated and not is_quarantined_legacy
            if is_quarantined_legacy:
                risk_tier = "QUARANTINED_LEGACY_UNVERIFIED_MODEL"
            elif age_val is not None and age_val < 12:
                risk_tier = "OBSERVATION_ONLY_UNDER_12M"
                effective_calibrated = False
            else:
                risk_tier = raw_risk_tier

            model_box = patches.FancyBboxPatch(
                (0.5, 5.70), 7.5, 1.0,
                boxstyle="round,pad=0.1",
                facecolor="#f8fafc",
                edgecolor="#cbd5e1"
            )
            ax.add_patch(model_box)

            if risk_tier == "OBSERVATION_ONLY_UNDER_12M":
                result_text = (
                    f"Selected Architecture: {model_ver}\n"
                    f"Protocol: Infant Observation-Only Mode (<12 Months)\n"
                    f"Screening Result Status: OBSERVATION_ONLY_UNDER_12M (ML risk scoring withheld under 12m)\n"
                    f"Composite Quantitative Score: Withheld (descriptive observations only)"
                )
            elif is_quarantined_legacy:
                result_text = (
                    f"Selected Architecture: {model_ver} [QUARANTINED LEGACY]\n"
                    f"Model Operational State: Quarantined — synthetic/unverified pre-Phase 6 model record\n"
                    f"Screening Result Status: {risk_tier}\n"
                    f"Quantitative Score: Suppressed (excluded from real clinical evaluation & training)"
                )
            elif not effective_calibrated or score is None:
                result_text = (
                    f"Selected Architecture: {model_ver}\n"
                    f"Model Operational State: Uncalibrated / Suspended for Quantitative Scoring\n"
                    f"Screening Result Status: {risk_tier}\n"
                    f"Quantitative Score: Withheld / Unavailable"
                )
            else:
                result_text = (
                    f"Selected Architecture: {model_ver} ({'SYNTHETIC TEST RUN' if is_synthetic else 'Audited Questionnaire Model'})\n"
                    f"Model Operational State: Questionnaire Screening Support ({age_str}; not diagnostic)\n"
                    f"Screening Support Tier: {risk_tier}\n"
                    f"Quantitative Questionnaire Score Output: {round(float(score), 4)} (Q-CHAT-10 target indicator only)"
                )
            ax.text(0.7, 5.95, result_text, fontsize=8.8, color="#1e293b", linespacing=1.38)

            # 5. Explainability Status
            ax.text(0.5, 5.36, "4. EXPLAINABILITY & ATTRIBUTION STATUS (SHAP & LIME)", fontsize=10, fontweight="bold", color="#0f172a")
            ax.plot([0.5, 8.0], [5.29, 5.29], color="#cbd5e1", linewidth=0.8)

            if effective_calibrated:
                exp_text = (
                    "• Model Explainability: Computed on selected questionnaire screening session features.\n"
                    "• Attribution Scope: Reflects relative feature influence on questionnaire cutoff alignment, not autism etiology.\n"
                    "• Modality Guardrail: Visual CV measurements are never blended into questionnaire ML attribution scores.\n"
                    "• Clinical Caution: In-person multidisciplinary specialist evaluation (e.g., ADOS-2, ADI-R) is mandatory."
                )
            else:
                exp_text = (
                    "• SHAP (Shapley Additive exPlanations): EXPLAINABILITY_SUSPENDED\n"
                    "• LIME (Local Interpretable Surrogate): EXPLAINABILITY_SUSPENDED\n"
                    "• Attributions Notice: Suspended while model output is observation-only (<12m), uncalibrated,\n"
                    "  outside validated age range (>36m), or quarantined legacy provenance."
                )
            ax.text(0.6, 4.62, exp_text, fontsize=8.8, color="#334155", linespacing=1.35)

            # 6. Research Limitations
            ax.text(0.5, 4.22, "5. VERIFIED SCIENTIFIC & METHODOLOGICAL LIMITATIONS", fontsize=10, fontweight="bold", color="#0f172a")
            ax.plot([0.5, 8.0], [4.15, 4.15], color="#cbd5e1", linewidth=0.8)

            limitations_text = (
                "1. Target Label Provenance: Toddler Q-CHAT-10 models were trained on questionnaire threshold traits\n"
                "   (sum >= 4), not independent clinical ASD diagnoses; external clinical validation has NOT been completed.\n"
                "2. Sensor Equivalence Caveat: Standard RGB webcams provide exploratory coarse estimates only and are\n"
                "   NOT equivalent to dedicated high-speed infrared pupil-corneal reflection eye tracking.\n"
                "3. No Multimodal Autism Fusion: Visual observations and questionnaire scores remain strictly independent.\n"
                "4. Age Boundaries: ML scoring is suspended <12m (observation-only) and >36m (outside toddler validation window)."
            )
            ax.text(0.6, 3.12, limitations_text, fontsize=8.3, color="#475569", linespacing=1.35)

            # 7. Non-Diagnostic Clinical & Governance Disclaimer Box
            disc_rect = patches.FancyBboxPatch(
                (0.5, 0.8), 7.5, 2.05,
                boxstyle="round,pad=0.15",
                facecolor="#fffbeb" if not is_synthetic else "#faf5ff",
                edgecolor="#fde68a" if not is_synthetic else "#d8b4fe",
                linewidth=1.2
            )
            ax.add_patch(disc_rect)

            if is_synthetic:
                banner_title = "SYNTHETIC DEMONSTRATION DATA — NOT A REAL CLINICAL ASSESSMENT"
                disclaimer_body = (
                    "This record is flagged is_synthetic=True for software development and testing ONLY.\n"
                    "It must NOT be included in real research cohorts, clinical validation metrics, or healthcare decisions.\n\n"
                    "NeuroScreen AI is not an authorized diagnostic instrument and does not diagnose autism.\n"
                    "Real participant research requires institutional ethics/IRB approval and verified guardian consent."
                )
            else:
                banner_title = "MANDATORY NON-DIAGNOSTIC CLINICAL & GOVERNANCE NOTICE"
                disclaimer_body = (
                    f"Participant Provenance: Real Research Cohort | Ethics/IRB Ref: {ethics_ref} | Consent: {raw_consent.upper()}\n"
                    "Clinical Validation Status: NOT clinically validated or regulatory-cleared for diagnostic use.\n\n"
                    "No output from this system establishes, excludes, or diagnoses Autism Spectrum Disorder.\n"
                    "Qualified clinicians must conduct independent in-person evaluation (e.g., ADOS-2 / ADI-R) for any care decisions."
                )
            ax.text(0.7, 2.65, banner_title, fontsize=9.2, fontweight="bold", color="#92400e" if not is_synthetic else "#6b21a8")
            ax.text(0.7, 1.25, disclaimer_body, fontsize=8, color="#78350f" if not is_synthetic else "#581c87", linespacing=1.35)

            # Footer
            ax.text(0.5, 0.45, f"NeuroScreen AI Research Engine • Report Generated: {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')} • De-Identified Research Summary", fontsize=7.5, color="#94a3b8")

            pdf.savefig(fig)
            plt.close(fig)

        buf.seek(0)
        return buf.read()

    @staticmethod
    def _fmt(val: Any, unit: str = "") -> str:
        if val is None or val == "":
            return "Unavailable / not detected"
        if isinstance(val, bool):
            return "Yes" if val else "No"
        if isinstance(val, float):
            text = f"{val:.4f}".rstrip("0").rstrip(".")
        else:
            text = str(val)
        return f"{text} {unit}".strip() if unit else text

    @staticmethod
    def generate_media_observation_pdf(
        media_data: Dict[str, Any],
        analysis_data: Dict[str, Any],
        patient_data: Dict[str, Any],
    ) -> bytes:
        """
        Generates an OpenCV & MediaPipe computer-vision observation summary PDF
        directly from saved visual measurements, explicitly marking unavailable fields
        and including the mandatory non-diagnostic disclaimer.
        """
        buf = io.BytesIO()
        iq = analysis_data.get("image_quality_and_context") or {}
        mpose = analysis_data.get("movement_and_pose") or {}
        gesture = analysis_data.get("gesture_and_actions") or {}
        gaze = analysis_data.get("gaze_measurements") or {}
        joint = analysis_data.get("joint_attention_observations") or {}
        tf = iq.get("temporal_features") or {}
        ucv = iq.get("unified_cv_observations") or {}

        is_video = media_data.get("media_type") == "video"
        age_months = int(patient_data.get("age_months", 0) or 0)
        is_synth = bool(patient_data.get("is_synthetic", False) or media_data.get("is_synthetic", False))
        fmt = PdfReportService._fmt

        with PdfPages(buf) as pdf:
            # ------------------------------------------------------------------
            # PAGE 1: Header, Participant Metadata, Quality, Pose, Hands, Gaze
            # ------------------------------------------------------------------
            fig = plt.figure(figsize=(8.5, 11), dpi=150)
            fig.patch.set_facecolor("#ffffff")
            ax = fig.add_axes([0, 0, 1, 1])
            ax.set_xlim(0, 8.5)
            ax.set_ylim(0, 11)
            ax.axis("off")

            header_rect = patches.Rectangle((0, 9.85), 8.5, 1.15, facecolor="#581c87" if is_synth else "#0f172a")
            ax.add_patch(header_rect)
            ax.text(
                0.5, 10.52,
                "NeuroScreen AI — OpenCV Visual Observation Report" + (" [TEST DATA]" if is_synth else ""),
                fontsize=15.0, fontweight="bold", color="#ffffff",
            )
            ax.text(
                0.5, 10.20,
                f"Modality: {'Video Analysis (Temporal CV)' if is_video else 'Static Photo Analysis (Quality & Landmarks Only)'}  |  Pipeline: {analysis_data.get('pipeline_version', 'cv-behavioral-v1.0')}",
                fontsize=9.5, color="#cbd5e1",
            )
            ax.text(
                0.5, 9.96,
                "SYNTHETIC TEST DATA — NOT A REAL CLINICAL ASSESSMENT" if is_synth else "De-Identified Observation Summary • Non-Diagnostic Computer Vision Output",
                fontsize=8.8, fontweight="bold" if is_synth else "normal", color="#fde047" if is_synth else "#93c5fd",
            )

            # Participant & Media Info Box
            box1 = patches.FancyBboxPatch(
                (0.5, 8.45), 7.5, 1.15, boxstyle="round,pad=0.1",
                facecolor="#f8fafc", edgecolor="#cbd5e1", linewidth=1.0,
            )
            ax.add_patch(box1)
            ax.text(0.65, 9.42, "1. PARTICIPANT & RECORDING METADATA", fontsize=9.5, fontweight="bold", color="#0f172a")
            under_12m_tag = " | OBSERVATION ONLY (< 12 MONTHS)" if age_months < 12 else ""
            meta_left = (
                f"Participant ID: {patient_data.get('anonymized_id', 'N/A')}\n"
                f"Age: {age_months} months{under_12m_tag}\n"
                f"Guardian Consent: {str(patient_data.get('consent_status', 'unknown')).upper()}"
            )
            meta_right = (
                f"File: {str(media_data.get('original_filename', 'N/A'))[:42]}\n"
                f"Protocol Context: {media_data.get('task_context', 'N/A')}\n"
                f"Recorded/Uploaded: {str(media_data.get('created_at', ''))[:19]}"
            )
            ax.text(0.65, 8.70, meta_left, fontsize=8.5, color="#334155", linespacing=1.45)
            ax.text(4.25, 8.70, meta_right, fontsize=8.5, color="#334155", linespacing=1.45)

            # Technical Image / Video Quality
            y = 8.15
            ax.text(0.5, y, "2. IMAGE / VIDEO TECHNICAL QUALITY (OPENCV)", fontsize=9.5, fontweight="bold", color="#0f172a")
            res_str = (
                f"{media_data.get('resolution_width') or iq.get('resolution_width')}x"
                f"{media_data.get('resolution_height') or iq.get('resolution_height')}"
                if (media_data.get("resolution_width") or iq.get("resolution_width"))
                else fmt(iq.get("resolution"))
            )
            qual_lines = [
                f"Quality Score: {fmt(analysis_data.get('data_quality_score'))} ({media_data.get('media_quality_status', 'N/A')})   |   Resolution: {res_str}",
                f"Lighting Status: {fmt(iq.get('lighting_status'))}   |   Brightness: {fmt(iq.get('mean_luminance') or iq.get('mean_brightness'))}   |   Contrast (RMS): {fmt(iq.get('rms_contrast'))}",
                f"Sharpness (Laplacian Var): {fmt(iq.get('mean_laplacian_sharpness') or iq.get('laplacian_variance_sharpness'))}",
            ]
            if is_video:
                qual_lines.append(
                    f"Duration: {fmt(iq.get('duration_seconds'), 's')}   |   FPS: {fmt(iq.get('fps'))}   |   Readable Frames: {fmt(iq.get('readable_frame_count'))} (Skipped: {fmt(iq.get('skipped_frame_count', 0))}, Corrupted: {fmt(iq.get('corrupted_frame_count', 0))})"
                )
            ax.text(0.55, y - 0.18, "\n".join(qual_lines), fontsize=8.3, color="#334155", va="top", linespacing=1.4)

            # Pose Landmarks
            y = 6.95
            ax.text(0.5, y, "3. BODY POSE LANDMARKS & MOVEMENT OBSERVATIONS", fontsize=9.5, fontweight="bold", color="#0f172a")
            pose_sum = ucv.get("pose_summary") or mpose.get("pose_summary") or {}
            if is_video:
                pose_lines = [
                    f"Pose Detected Frames: {fmt(pose_sum.get('detected_frames') or mpose.get('pose_detected_frames'))}   |   Coverage: {fmt(pose_sum.get('detection_coverage_percent') or mpose.get('pose_coverage_percent'), '%')}",
                    f"Mean Pose Speed: {fmt(mpose.get('mean_pose_speed'), 'norm/s')}   |   Mean Acceleration: {fmt(mpose.get('mean_pose_acceleration'), 'norm/s^2')}",
                    f"Active Pose Movement Duration: {fmt(mpose.get('pose_active_movement_duration'), 's')}   |   Speed StdDev: {fmt(mpose.get('movement_variability_std'), 'norm/s')}",
                ]
            else:
                pose_lines = [
                    f"Pose Detected: {fmt(mpose.get('pose_detected'))}   |   Landmarks Count: {fmt(mpose.get('landmarks_detected_count'))} / 33",
                    f"Mean Visibility: {fmt(mpose.get('mean_visibility'))}   |   Mean Presence Confidence: {fmt(mpose.get('mean_presence'))}",
                    "Temporal Movement Metrics: Not extractable from a single static photograph.",
                ]
            ax.text(0.55, y - 0.18, "\n".join(pose_lines), fontsize=8.3, color="#334155", va="top", linespacing=1.4)

            # Hand Landmarks
            y = 5.85
            ax.text(0.5, y, "4. HAND LANDMARKS & MOVEMENT TRAJECTORIES", fontsize=9.5, fontweight="bold", color="#0f172a")
            hand_sum = ucv.get("hand_summary") or gesture.get("hand_summary") or {}
            if is_video:
                hand_lines = [
                    f"Hands Detected Frames: {fmt(hand_sum.get('detected_frames'))}   |   Total Hand Instances: {fmt(hand_sum.get('total_hands_detected'))}",
                    f"Hand Active Movement Duration: {fmt(gesture.get('hand_active_movement_duration'), 's')}   |   Episodes: {fmt(gesture.get('hand_movement_episode_count'))}",
                    f"Observed Hand Movement Frequency: {fmt(gesture.get('hand_movement_frequency_hz'), 'Hz')}",
                ]
            else:
                hand_lines = [
                    f"Hands Detected: {fmt(gesture.get('hands_detected'))}   |   Hand Count: {fmt(gesture.get('hand_count'))}",
                    f"Detected Handedness: {fmt(', '.join(gesture.get('handedness_summary') or []) or None)}",
                    "Temporal Hand Frequency & Duration: Not extractable from a single static photograph.",
                ]
            ax.text(0.55, y - 0.18, "\n".join(hand_lines), fontsize=8.3, color="#334155", va="top", linespacing=1.4)

            # Eye & Iris + Gaze + Head Movement
            y = 4.75
            ax.text(0.5, y, "5. EYE / IRIS, RELATIVE GAZE & HEAD MOVEMENT (NON-DIAGNOSTIC)", fontsize=9.5, fontweight="bold", color="#0f172a")
            if is_video:
                eg_sum = gaze.get("eye_gaze_summary") or {}
                g_dyn = gaze.get("temporal_gaze_dynamics") or {}
                head_f = tf.get("head_motion_features") or gaze.get("head_motion_features") or {}
                gaze_lines = [
                    f"Face Coverage: {fmt(eg_sum.get('face_detection_coverage_percent'), '%')}   |   Iris Coverage: {fmt(eg_sum.get('iris_detection_coverage_percent'), '%')}",
                    f"Mean Gaze Ratios (H / V): {fmt(eg_sum.get('mean_horizontal_ratio'))} / {fmt(eg_sum.get('mean_vertical_ratio'))}   |   Mean Gaze Velocity: {fmt(g_dyn.get('mean_gaze_velocity_per_sec'), 'norm/s')}",
                    f"Fixation-like Windows: {fmt(g_dyn.get('fixation_like_periods_count'))}   |   Rapid Gaze Shifts: {fmt(g_dyn.get('rapid_gaze_shifts_count'))}   |   Head Angular Speed: {fmt((head_f.get('mean_head_angular_speed_deg_per_sec') or {}).get('value'), 'deg/s')}",
                    "Note: Webcam eye/iris geometry is NOT clinical infrared eye tracking and NEVER infers autism or emotion.",
                ]
            else:
                hp = gaze.get("head_pose") or {}
                gaze_lines = [
                    f"Face Detected: {fmt(gaze.get('face_detected'))}   |   Iris Landmarks Detected: {fmt(gaze.get('iris_detected'))}",
                    f"Relative Gaze Direction: {fmt(gaze.get('relative_gaze_direction'))}   |   Ratios (H / V): {fmt(gaze.get('binocular_horizontal_ratio'))} / {fmt(gaze.get('binocular_vertical_ratio'))}",
                    f"Head Pose (Yaw/Pitch/Roll deg): {fmt(hp.get('yaw_deg'))} / {fmt(hp.get('pitch_deg'))} / {fmt(hp.get('roll_deg'))}",
                    "Note: Static eye/iris coordinates only; no emotion, attention, or autism classification performed.",
                ]
            ax.text(0.55, y - 0.18, "\n".join(gaze_lines), fontsize=8.3, color="#334155", va="top", linespacing=1.4)

            # Person & Object Tracking
            y = 3.35
            ax.text(0.5, y, "6. PERSON & OBJECT DETECTION / TRACKING (YOLO11N)", fontsize=9.5, fontweight="bold", color="#0f172a")
            if is_video:
                p_sum = ucv.get("person_detections_summary") or {}
                o_sum = ucv.get("object_detections_summary") or {}
                obj_tf = joint.get("object_tracking_features") or tf.get("object_tracking_features") or {}
                po_lines = [
                    f"Unique Person Tracks: {fmt(p_sum.get('unique_track_count') or joint.get('persons_detected_count'))}   |   Person Coverage: {fmt(p_sum.get('detection_coverage_percent'), '%')}",
                    f"Unique Object Tracks: {fmt(o_sum.get('unique_track_count') or joint.get('unique_object_tracks'))}   |   Categories: {fmt(', '.join(joint.get('object_categories_detected') or []) or 'None detected')}",
                    f"Mean Object Track Continuity: {fmt((obj_tf.get('mean_track_continuity_ratio') or {}).get('value'))}",
                ]
            else:
                p_det = iq.get("person_detections") or {}
                o_det = iq.get("object_detections") or {}
                cats = list((o_det.get("detected_categories") or {}).keys())
                po_lines = [
                    f"Persons Localized: {fmt(p_det.get('count', 0))}   |   Non-Person Objects Localized: {fmt(o_det.get('count', 0))}",
                    f"Object Categories: {fmt(', '.join(cats) if cats else 'None detected')}",
                    "General YOLO11n categories provide spatial scene context only and have zero diagnostic meaning.",
                ]
            ax.text(0.55, y - 0.18, "\n".join(po_lines), fontsize=8.3, color="#334155", va="top", linespacing=1.4)

            # Mandatory Disclaimer Footer Box on Page 1
            disc_rect = patches.FancyBboxPatch(
                (0.5, 0.72), 7.5, 1.55, boxstyle="round,pad=0.1",
                facecolor="#fffbeb", edgecolor="#f59e0b", linewidth=1.2,
            )
            ax.add_patch(disc_rect)
            ax.text(0.65, 2.08, "MANDATORY NON-DIAGNOSTIC DISCLAIMER", fontsize=9.2, fontweight="bold", color="#92400e")
            mandatory_msg = (
                "NeuroScreen AI provides experimental computer-vision observations and developmental screening support. "
                "It does not diagnose autism. Its visual measurements are not independently clinically validated and "
                "must not replace professional assessment."
            )
            wrapped_disc = textwrap.fill(mandatory_msg, width=96)
            wrapped_rec = textwrap.fill(str(analysis_data.get("clinical_recommendation", "")), width=96)
            ax.text(0.65, 1.88, f"{wrapped_disc}\n\nRecommendation: {wrapped_rec}", fontsize=7.9, color="#78350f", va="top", linespacing=1.3)

            ax.text(
                0.5, 0.42,
                f"NeuroScreen AI • Media ID: {media_data.get('id', '')[:12]} • Generated: {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')} • Page 1/2",
                fontsize=7.5, color="#94a3b8",
            )
            pdf.savefig(fig)
            plt.close(fig)

            # ------------------------------------------------------------------
            # PAGE 2: Missing Observations, Temporal Completeness, Limitations
            # ------------------------------------------------------------------
            fig2 = plt.figure(figsize=(8.5, 11), dpi=150)
            fig2.patch.set_facecolor("#ffffff")
            ax2 = fig2.add_axes([0, 0, 1, 1])
            ax2.set_xlim(0, 8.5)
            ax2.set_ylim(0, 11)
            ax2.axis("off")

            ax2.text(0.5, 10.4, "NeuroScreen AI — Missing Data, Validity & Safeguards", fontsize=13.5, fontweight="bold", color="#0f172a")
            ax2.plot([0.5, 8.0], [10.22, 10.22], color="#cbd5e1", linewidth=1.0)

            y2 = 9.95
            ax2.text(0.5, y2, "7. MISSING OBSERVATIONS & FEATURE VALIDITY", fontsize=9.5, fontweight="bold", color="#0f172a")
            miss_lines: List[str] = []
            if is_video:
                fv = iq.get("feature_validity") or tf.get("feature_validity") or {}
                mds = iq.get("missing_data_summary") or tf.get("missing_data_summary") or {}
                sq = tf.get("sampling_quality") or {}
                miss_lines.append(f"Overall Feature Completeness: {fmt(fv.get('overall_feature_completeness_percent'), '%')}   |   Sampling Status: {fmt(sq.get('sampling_quality_status'))}")
                miss_lines.append(
                    f"Missing Pose Frames: {fmt(mds.get('missing_pose_frames'))}   |   Missing Hand Frames: {fmt(mds.get('missing_hand_frames'))}   |   Missing Iris Frames: {fmt(mds.get('missing_iris_frames'))}"
                )
                for reason in fv.get("insufficient_data_reasons") or []:
                    miss_lines.append(f"• {reason}")
            else:
                for m_item in iq.get("missing_observations") or ["All primary static detectors checked."]:
                    miss_lines.append(f"• {m_item}")
                miss_lines.append("Non-Extractable From Static Photo:")
                for item in iq.get("non_extractable_temporal_metrics") or []:
                    miss_lines.append(f"  - {item}")

            wrapped_miss = "\n".join(textwrap.fill(line, width=96) for line in miss_lines)
            ax2.text(0.55, y2 - 0.22, wrapped_miss, fontsize=8.3, color="#334155", va="top", linespacing=1.4)

            y2 = 6.2
            ax2.text(0.5, y2, "8. MEASUREMENT LIMITATIONS", fontsize=9.5, fontweight="bold", color="#0f172a")
            lim_text = textwrap.fill(str(analysis_data.get("limitations_summary") or "No additional limitations recorded."), width=96)
            ax2.text(0.55, y2 - 0.22, lim_text, fontsize=8.3, color="#334155", va="top", linespacing=1.45)

            y2 = 4.4
            ax2.text(0.5, y2, "9. ETHICAL & SCIENTIFIC SAFEGUARD VERIFICATION", fontsize=9.5, fontweight="bold", color="#0f172a")
            es = analysis_data.get("ethical_safeguards") or {}
            safe_lines = [
                f"Facial Autism Inference Attempted: {fmt(es.get('facial_autism_inference_attempted', False))}",
                f"Facial Emotion Recognition Used: {fmt(es.get('facial_emotion_recognition_used', False))}",
                f"Autism Risk / Severity Score Generated from Vision: {fmt(es.get('autism_severity_percentage_generated', es.get('diagnostic_severity_score_generated', False)))}",
                f"Webcam Infrared Eye-Tracking Equivalence Claimed: {fmt(es.get('webcam_infrared_equivalence_claimed', False))}",
                f"Biometric Identity Recognition Performed: {fmt(es.get('biometric_identity_recognition_performed', False))}",
            ]
            ax2.text(0.55, y2 - 0.22, "\n".join(safe_lines), fontsize=8.3, color="#065f46", va="top", linespacing=1.45)

            ax2.text(
                0.5, 0.42,
                f"NeuroScreen AI • Media ID: {media_data.get('id', '')[:12]} • Page 2/2",
                fontsize=7.5, color="#94a3b8",
            )
            pdf.savefig(fig2)
            plt.close(fig2)

        buf.seek(0)
        return buf.read()

    @staticmethod
    def generate_combined_screening_pdf(report: Dict[str, Any]) -> bytes:
        """
        Generates a structured 3-page PDF containing all 11 explicitly separated
        Combined Screening-Support sections (Sections 1–11), keeping visual CV observations
        strictly separate from questionnaire screening & ML results.
        """
        buf = io.BytesIO()
        fmt = PdfReportService._fmt

        s1 = report.get("child_profile_and_age_eligibility") or {}
        s2 = report.get("photo_observations") or {}
        s3 = report.get("video_observations") or {}
        s4 = report.get("live_camera_observations") or {}
        s5 = report.get("pose_and_hand_measurements") or {}
        s6 = report.get("eye_gaze_and_head_motion_measurements") or {}
        s7 = report.get("temporal_movement_features") or {}
        s8 = report.get("developmental_questionnaire_results") or {}
        s9 = report.get("eligible_ml_model_output_and_explanation") or {}
        s10 = report.get("missing_data_and_uncertainty") or {}
        s11 = report.get("professional_follow_up_information") or {}
        disclaimer = report.get(
            "mandatory_disclaimer",
            "NeuroScreen AI is a developmental screening-support and experimental observation platform. It does not diagnose autism or replace a qualified professional assessment.",
        )

        is_synth = bool(s1.get("is_synthetic", False))
        with PdfPages(buf) as pdf:
            # ------------------------------------------------------------------
            # PAGE 1: Header + Sections 1 to 4 (Child, Photo, Video, Live Camera)
            # ------------------------------------------------------------------
            fig1 = plt.figure(figsize=(8.5, 11), dpi=150)
            fig1.patch.set_facecolor("#ffffff")
            ax1 = fig1.add_axes([0, 0, 1, 1])
            ax1.set_xlim(0, 8.5)
            ax1.set_ylim(0, 11)
            ax1.axis("off")

            ax1.add_patch(patches.Rectangle((0, 9.85), 8.5, 1.15, facecolor="#581c87" if is_synth else "#0f172a"))
            ax1.text(0.5, 10.52, "NeuroScreen AI — Combined Developmental Screening-Support Report" + (" [TEST DATA]" if is_synth else ""), fontsize=13.5 if is_synth else 14.5, fontweight="bold", color="#ffffff")
            ax1.text(0.5, 10.18, "OpenCV Observations (Photo / Video / Live Camera) + Separate Questionnaire & Eligible ML Audit", fontsize=9.0, color="#cbd5e1")
            ax1.text(
                0.5,
                9.95,
                "TEST DATA — NOT A REAL CLINICAL ASSESSMENT" if is_synth else f"Generated: {str(report.get('report_generated_at', ''))[:19]} UTC • Visual & Questionnaire Scores Kept Separate",
                fontsize=8.8 if is_synth else 8.2,
                fontweight="bold" if is_synth else "normal",
                color="#fde047" if is_synth else "#93c5fd",
            )

            ax1.text(0.5, 9.52, "1. CHILD PROFILE & AGE ELIGIBILITY", fontsize=9.5, fontweight="bold", color="#0f172a")
            sec1_txt = (
                f"Participant ID: {s1.get('anonymized_id', 'N/A')}   |   Age: {s1.get('age_months', 'N/A')} months   |   Sex: {s1.get('biological_sex', 'N/A')}\n"
                f"Guardian Consent: {str(s1.get('consent_status', 'unknown')).upper()}   |   Eligibility: {s1.get('eligibility_status', 'N/A')}\n"
                f"Policy: {textwrap.fill(str(s1.get('policy_note', '')), width=95)}"
            )
            ax1.text(0.55, 9.32, sec1_txt, fontsize=8.1, color="#334155", va="top", linespacing=1.4)

            ax1.text(0.5, 8.05, "2. PHOTO OBSERVATIONS (STATIC QUALITY & LANDMARKS ONLY)", fontsize=9.5, fontweight="bold", color="#0f172a")
            if s2.get("available"):
                sec2_txt = (
                    f"Latest Photo: {s2.get('latest_filename')} ({s2.get('analyzed_count')} analyzed / {s2.get('count')} total)\n"
                    f"Quality Score: {fmt(s2.get('quality_score'))} ({s2.get('quality_status')})   |   Resolution: {fmt(s2.get('resolution'))}   |   Lighting: {fmt(s2.get('lighting_status'))}\n"
                    f"Pose Detected: {fmt(s2.get('pose_detected'))} ({fmt(s2.get('pose_landmarks_count'))} pts)   |   Hands Detected: {fmt(s2.get('hand_count', 0))}   |   Iris Detected: {fmt(s2.get('iris_detected'))}"
                )
            else:
                sec2_txt = str(s2.get("summary", "No photo observations recorded."))
            ax1.text(0.55, 7.85, sec2_txt, fontsize=8.1, color="#334155", va="top", linespacing=1.4)

            ax1.text(0.5, 6.65, "3. UPLOADED VIDEO OBSERVATIONS", fontsize=9.5, fontweight="bold", color="#0f172a")
            if s3.get("available"):
                sec3_txt = (
                    f"Latest Video: {s3.get('latest_filename')} ({s3.get('analyzed_count')} analyzed / {s3.get('count')} total)\n"
                    f"Duration: {fmt(s3.get('duration_seconds'), 's')}   |   FPS: {fmt(s3.get('fps'))}   |   Quality Score: {fmt(s3.get('quality_score'))}   |   Completeness: {fmt((s3.get('feature_validity') or {}).get('overall_feature_completeness_percent'), '%')}\n"
                    f"Readable/Skipped/Corrupted Frames: {fmt(s3.get('readable_frame_count'))} / {fmt(s3.get('skipped_frame_count', 0))} / {fmt(s3.get('corrupted_frame_count', 0))}"
                )
            else:
                sec3_txt = str(s3.get("summary", "No uploaded video observations recorded."))
            ax1.text(0.55, 6.45, sec3_txt, fontsize=8.1, color="#334155", va="top", linespacing=1.4)

            ax1.text(0.5, 5.25, "4. LIVE CAMERA OBSERVATIONS", fontsize=9.5, fontweight="bold", color="#0f172a")
            if s4.get("available"):
                sec4_txt = (
                    f"Latest Live Capture: {s4.get('latest_filename')} ({s4.get('analyzed_count')} analyzed / {s4.get('count')} total)\n"
                    f"Duration: {fmt(s4.get('duration_seconds'), 's')}   |   Quality Score: {fmt(s4.get('quality_score'))}   |   Completeness: {fmt((s4.get('feature_validity') or {}).get('overall_feature_completeness_percent'), '%')}"
                )
            else:
                sec4_txt = str(s4.get("summary", "No live-camera observations recorded."))
            ax1.text(0.55, 5.05, sec4_txt, fontsize=8.1, color="#334155", va="top", linespacing=1.4)

            disc_rect1 = patches.FancyBboxPatch((0.5, 0.72), 7.5, 1.15, boxstyle="round,pad=0.1", facecolor="#fffbeb", edgecolor="#f59e0b", linewidth=1.2)
            ax1.add_patch(disc_rect1)
            ax1.text(0.65, 1.68, "MANDATORY NON-DIAGNOSTIC DISCLAIMER", fontsize=9.0, fontweight="bold", color="#92400e")
            ax1.text(0.65, 1.45, textwrap.fill(disclaimer, width=95), fontsize=8.0, color="#78350f", va="top", linespacing=1.35)
            ax1.text(0.5, 0.42, f"NeuroScreen AI • Combined Screening-Support Report • Participant {s1.get('anonymized_id', '')} • Page 1/3", fontsize=7.5, color="#94a3b8")
            pdf.savefig(fig1)
            plt.close(fig1)

            # ------------------------------------------------------------------
            # PAGE 2: Sections 5 to 8 (Pose/Hand, Eye/Head, Temporal, Questionnaire)
            # ------------------------------------------------------------------
            fig2 = plt.figure(figsize=(8.5, 11), dpi=150)
            fig2.patch.set_facecolor("#ffffff")
            ax2 = fig2.add_axes([0, 0, 1, 1])
            ax2.set_xlim(0, 8.5)
            ax2.set_ylim(0, 11)
            ax2.axis("off")

            ax2.text(0.5, 10.45, "5. POSE & HAND MEASUREMENTS", fontsize=9.5, fontweight="bold", color="#0f172a")
            if s5.get("available"):
                sec5_txt = (
                    f"Source: {s5.get('source')}\n"
                    f"Pose Coverage: {fmt(s5.get('pose_coverage_percent'), '%')}   |   Mean Pose Speed: {fmt(s5.get('mean_pose_speed'), 'norm/s')}   |   Active Pose Duration: {fmt(s5.get('pose_active_movement_duration_sec'), 's')}\n"
                    f"Hands Detected: {fmt(s5.get('total_hands_detected') or s5.get('hand_count'))}   |   Hand Active Duration: {fmt(s5.get('hand_active_movement_duration_sec'), 's')}   |   Hand Frequency: {fmt(s5.get('hand_movement_frequency_hz'), 'Hz')}"
                )
            else:
                sec5_txt = str(s5.get("note", "Unavailable."))
            ax2.text(0.55, 10.25, sec5_txt, fontsize=8.1, color="#334155", va="top", linespacing=1.4)

            ax2.text(0.5, 9.0, "6. EYE-GAZE & HEAD-MOTION MEASUREMENTS (NON-DIAGNOSTIC)", fontsize=9.5, fontweight="bold", color="#0f172a")
            if s6.get("available"):
                sec6_txt = (
                    f"Source: {s6.get('source')}\n"
                    f"Face / Iris Coverage: {fmt(s6.get('face_detection_coverage_percent'), '%')} / {fmt(s6.get('iris_detection_coverage_percent'), '%')}   |   Gaze Ratio (H/V): {fmt(s6.get('mean_horizontal_gaze_ratio') or s6.get('binocular_horizontal_ratio'))} / {fmt(s6.get('mean_vertical_gaze_ratio') or s6.get('binocular_vertical_ratio'))}\n"
                    f"Gaze Velocity: {fmt(s6.get('mean_gaze_velocity_per_sec'), 'norm/s')}   |   Head Angular Speed: {fmt(s6.get('mean_head_angular_speed_deg_per_sec'), 'deg/s')}   |   Infrared Equivalent: No"
                )
            else:
                sec6_txt = str(s6.get("note", "Unavailable."))
            ax2.text(0.55, 8.8, sec6_txt, fontsize=8.1, color="#334155", va="top", linespacing=1.4)

            ax2.text(0.5, 7.55, "7. TEMPORAL MOVEMENT FEATURES", fontsize=9.5, fontweight="bold", color="#0f172a")
            if s7.get("available"):
                sec7_txt = (
                    f"Source: {s7.get('source')}   |   Sampling FPS: {fmt(s7.get('effective_sampling_fps'))} ({s7.get('sampling_quality_status')})\n"
                    f"Feature Completeness: {fmt(s7.get('overall_feature_completeness_percent'), '%')}   |   Domain Validity -> Pose: {fmt(s7.get('pose_features_valid'))}, Hand: {fmt(s7.get('hand_features_valid'))}, Head: {fmt(s7.get('head_motion_valid'))}, Gaze: {fmt(s7.get('gaze_features_valid'))}, Object: {fmt(s7.get('object_tracking_valid'))}"
                )
            else:
                sec7_txt = str(s7.get("reason", "Unavailable."))
            ax2.text(0.55, 7.35, sec7_txt, fontsize=8.1, color="#334155", va="top", linespacing=1.4)

            ax2.text(0.5, 6.25, "8. DEVELOPMENTAL QUESTIONNAIRE RESULTS (Q-CHAT-10)", fontsize=9.5, fontweight="bold", color="#0f172a")
            if s8.get("available"):
                item_summary = ", ".join(f"{it['item']}={it['score']}" for it in (s8.get("items") or []))
                sec8_txt = (
                    f"Instrument: {s8.get('instrument')}   |   Respondent: {s8.get('respondent')}\n"
                    f"Total Q-CHAT-10 Score: {fmt(s8.get('qchat_total_score'))} / 10   |   Threshold >= 4 Exceeded: {fmt(s8.get('qchat_threshold_exceeded'))}\n"
                    f"Items: {textwrap.fill(item_summary, width=95)}\n"
                    f"Note: {s8.get('interpretation_note')}"
                )
            else:
                sec8_txt = str(s8.get("note", "No developmental questionnaire submitted."))
            ax2.text(0.55, 6.05, sec8_txt, fontsize=8.1, color="#334155", va="top", linespacing=1.4)

            ax2.text(0.5, 0.42, f"NeuroScreen AI • Combined Screening-Support Report • Participant {s1.get('anonymized_id', '')} • Page 2/3", fontsize=7.5, color="#94a3b8")
            pdf.savefig(fig2)
            plt.close(fig2)

            # ------------------------------------------------------------------
            # PAGE 3: Sections 9 to 11 (Eligible ML, Missing/Uncertainty, Follow-Up)
            # ------------------------------------------------------------------
            fig3 = plt.figure(figsize=(8.5, 11), dpi=150)
            fig3.patch.set_facecolor("#ffffff")
            ax3 = fig3.add_axes([0, 0, 1, 1])
            ax3.set_xlim(0, 8.5)
            ax3.set_ylim(0, 11)
            ax3.axis("off")

            ax3.text(0.5, 10.45, "9. ELIGIBLE ML MODEL OUTPUT & EXPLANATION (SEPARATE FROM CV)", fontsize=9.5, fontweight="bold", color="#0f172a")
            if s9.get("available"):
                exp = s9.get("explanation") or {}
                top_f = ", ".join(f"{x.get('feature')} ({x.get('contribution', x.get('abs_contribution'))})" for x in (exp.get("top_feature_importances") or [])[:5])
                sec9_txt = (
                    f"Model Used: {s9.get('model_version')}   |   Age Eligible: {fmt(s9.get('age_eligible'))}   |   Calibrated: {fmt(s9.get('is_calibrated'))}\n"
                    f"Questionnaire-Derived Score/Tier: {fmt(s9.get('predicted_probability'))} ({s9.get('risk_tier')})   |   Visual CV Merged: No\n"
                    f"Explanation ({exp.get('method', 'N/A')}): {textwrap.fill(str(exp.get('summary_narrative') or 'N/A'), width=95)}\n"
                    f"Top Factors: {textwrap.fill(top_f or 'Suspended / None', width=95)}\n"
                    f"Disclosure: {textwrap.fill(str(s9.get('target_provenance_warning', '')), width=95)}"
                )
            else:
                sec9_txt = str(s9.get("note", "No ML screening output generated."))
            ax3.text(0.55, 10.25, sec9_txt, fontsize=8.1, color="#334155", va="top", linespacing=1.4)

            ax3.text(0.5, 7.6, "10. MISSING DATA & UNCERTAINTY", fontsize=9.5, fontweight="bold", color="#0f172a")
            miss_mods = s10.get("missing_modalities") or []
            uncs = s10.get("uncertainties_and_limitations") or []
            sec10_lines = [f"Missing Modalities: {', '.join(miss_mods) if miss_mods else 'All primary modalities present'}"]
            for u in uncs[:6]:
                sec10_lines.append(f"• {textwrap.fill(str(u), width=92)}")
            ax3.text(0.55, 7.4, "\n".join(sec10_lines), fontsize=8.0, color="#334155", va="top", linespacing=1.35)

            ax3.text(0.5, 4.45, "11. PROFESSIONAL FOLLOW-UP INFORMATION", fontsize=9.5, fontweight="bold", color="#0f172a")
            ax3.text(0.55, 4.25, textwrap.fill(str(s11.get("guidance", "")), width=95), fontsize=8.2, color="#334155", va="top", linespacing=1.45)

            disc_rect3 = patches.FancyBboxPatch((0.5, 0.72), 7.5, 1.35, boxstyle="round,pad=0.1", facecolor="#fffbeb", edgecolor="#f59e0b", linewidth=1.2)
            ax3.add_patch(disc_rect3)
            ax3.text(0.65, 1.88, "MANDATORY NON-DIAGNOSTIC DISCLAIMER", fontsize=9.2, fontweight="bold", color="#92400e")
            ax3.text(0.65, 1.62, textwrap.fill(disclaimer, width=95), fontsize=8.2, color="#78350f", va="top", linespacing=1.4)
            ax3.text(0.5, 0.42, f"NeuroScreen AI • Combined Screening-Support Report • Participant {s1.get('anonymized_id', '')} • Page 3/3", fontsize=7.5, color="#94a3b8")
            pdf.savefig(fig3)
            plt.close(fig3)

        buf.seek(0)
        return buf.read()
