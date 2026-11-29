import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from ml_engine.vision.eye_gaze_analyzer import EyeGazeObservationAnalyzer
from ml_engine.vision.unified_cv_engine import UnifiedCVEngine


class TemporalFeatureExtractor:
    """
    Phase 3: Independent Temporal Feature Extraction Module.

    Converts existing Phase 1 (video metadata/timestamps) and Phase 2 (UnifiedCVEngine
    pose/hand/person/object observations + EyeGazeObservationAnalyzer observations)
    into structured, measurable temporal features.

    Strictly observational:
      - Describes measurable movement and tracking kinematics only.
      - Never invents measurements when observations are missing or corrupted.
      - Never treats missing observations as zero movement.
      - Never computes velocity or acceleration across long tracking gaps.
      - Never diagnoses autism, infers emotion/attention/intelligence/ability,
        or treats general object detection as a clinical finding.
    """

    PIPELINE_VERSION = "temporal-features-v3.0"
    DEFAULT_MAX_GAP_SEC = 0.75
    MIN_SAMPLING_FPS_FOR_FREQUENCY = 3.0
    MIN_SAMPLES_FOR_FREQUENCY = 6
    STATIONARY_SPEED_THRESHOLD = 0.015  # normalized units / sec
    HAND_ACTIVE_SPEED_THRESHOLD = 0.02  # normalized units / sec

    # Representative pose landmark indices for body kinematics (MediaPipe 33-point Pose)
    BODY_KEYPOINT_INDICES = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
    WRIST_INDEX = 0
    FINGERTIP_INDICES = [4, 8, 12, 16, 20]

    @staticmethod
    def _metric(
        value: Optional[float],
        unit: str,
        valid_count: int,
        status: Optional[str] = None,
    ) -> Dict[str, Any]:
        if status is None:
            status = "valid" if value is not None else "insufficient_data"
        return {
            "value": round(float(value), 5) if value is not None else None,
            "unit": unit,
            "valid_observation_count": int(valid_count),
            "status": status,
        }

    @classmethod
    def get_ethical_status(cls) -> Dict[str, Any]:
        return {
            "experimental_observational_only": True,
            "clinical_finding": False,
            "autism_inference_attempted": False,
            "autism_probability_generated": False,
            "diagnostic_classification_generated": False,
            "emotion_or_intelligence_inferred": False,
            "attention_or_developmental_ability_inferred": False,
            "object_detection_treated_as_clinical": False,
            "statement": (
                "All temporal features are experimental observational measurements of recorded "
                "motion and tracking coverage only. They are not clinical findings and do not "
                "diagnose autism or assess developmental ability."
            ),
        }

    @classmethod
    def _compute_kinematics_from_points(
        cls,
        observations: List[Tuple[int, float, Optional[np.ndarray]]],
        max_gap_sec: float,
        active_speed_threshold: float,
    ) -> Dict[str, Any]:
        """
        Compute displacement, speed, acceleration, variability, active duration, and
        tracking gaps for a sequence of (frame_index, timestamp_sec, point_vector_or_None).

        Missing observations (None) break contiguity and are NEVER treated as zero movement.
        Long gaps (dt > max_gap_sec) are excluded from velocity/acceleration calculations.
        """
        displacements: List[float] = []
        speeds: List[float] = []
        accelerations: List[float] = []
        gaps: List[float] = []
        active_duration_sec = 0.0
        active_episodes = 0
        in_active_episode = False
        valid_timestamps: List[float] = []
        timestamp_errors: List[Dict[str, Any]] = []

        # Track (ts, vector) and (ts, dt, speed) for contiguous acceleration computation
        last_valid: Optional[Tuple[int, float, np.ndarray]] = None
        prev_vel_step: Optional[Tuple[int, float, float, float]] = None  # (frame_idx, ts_end, dt, speed)

        for frame_idx, ts_sec, vec in observations:
            if vec is None:
                # Missing observation breaks contiguous velocity/acceleration chain
                prev_vel_step = None
                continue

            valid_timestamps.append(ts_sec)

            if last_valid is not None:
                prev_idx, prev_ts, prev_vec = last_valid
                dt = ts_sec - prev_ts

                if dt <= 0.0:
                    timestamp_errors.append({
                        "stage": "temporal_kinematics",
                        "frame_index": frame_idx,
                        "message": f"Non-increasing timestamp detected ({prev_ts} -> {ts_sec}); transition skipped.",
                    })
                    prev_vel_step = None
                    last_valid = (frame_idx, ts_sec, vec)
                    continue

                if dt > max_gap_sec or (frame_idx - prev_idx) > 1 and dt > max_gap_sec:
                    gaps.append(dt)
                    prev_vel_step = None
                    in_active_episode = False
                elif (frame_idx - prev_idx) > 1:
                    # Missing intermediate frame(s), even if dt <= max_gap_sec: record as gap & do NOT invent motion across missing frames
                    gaps.append(dt)
                    prev_vel_step = None
                    in_active_episode = False
                else:
                    disp = float(np.linalg.norm(vec - prev_vec))
                    spd = disp / dt
                    displacements.append(disp)
                    speeds.append(spd)

                    if spd > active_speed_threshold:
                        active_duration_sec += dt
                        if not in_active_episode:
                            active_episodes += 1
                            in_active_episode = True
                    else:
                        in_active_episode = False

                    if prev_vel_step is not None:
                        p_idx, p_ts, p_dt, p_spd = prev_vel_step
                        if p_idx == prev_idx:
                            avg_dt = 0.5 * (p_dt + dt)
                            if avg_dt > 1e-6:
                                accelerations.append(abs(spd - p_spd) / avg_dt)

                    prev_vel_step = (frame_idx, ts_sec, dt, spd)

            last_valid = (frame_idx, ts_sec, vec)

        active_span = (
            max(0.0, valid_timestamps[-1] - valid_timestamps[0])
            if len(valid_timestamps) >= 2 else 0.0
        )

        return {
            "valid_frames_count": len(valid_timestamps),
            "valid_observation_span_sec": active_span,
            "displacements": displacements,
            "speeds": speeds,
            "accelerations": accelerations,
            "gaps": gaps,
            "active_duration_sec": active_duration_sec,
            "active_episodes": active_episodes,
            "timestamp_errors": timestamp_errors,
        }

    @classmethod
    def _estimate_dominant_frequency_hz(
        cls,
        series: List[float],
        effective_sampling_fps: float,
    ) -> Tuple[Optional[float], str]:
        """
        Estimate dominant periodic frequency (Hz) from a speed/displacement sequence
        using real FFT when sampling rate and sample count meet minimum quality thresholds.
        """
        if effective_sampling_fps < cls.MIN_SAMPLING_FPS_FOR_FREQUENCY:
            return None, "insufficient_sampling_rate"
        if len(series) < cls.MIN_SAMPLES_FOR_FREQUENCY:
            return None, "insufficient_data"

        arr = np.asarray(series, dtype=float)
        if np.allclose(arr, arr[0], atol=1e-6):
            return 0.0, "valid"

        centered = arr - np.mean(arr)
        if np.std(centered) < 1e-6:
            return 0.0, "valid"

        freqs = np.fft.rfftfreq(len(centered), d=1.0 / effective_sampling_fps)
        mags = np.abs(np.fft.rfft(centered))
        # Exclude DC component (index 0)
        if len(freqs) <= 1:
            return None, "insufficient_data"
        peak_idx = int(np.argmax(mags[1:]) + 1)
        return float(freqs[peak_idx]), "valid"

    @classmethod
    def _compute_presence_gaps(
        cls,
        presence_flags: List[bool],
        timestamps_sec: List[float],
    ) -> Tuple[int, float]:
        """Count missing intervals and longest gap duration across boolean frame presence flags."""
        gaps: List[float] = []
        gap_start_ts: Optional[float] = None
        for idx, present in enumerate(presence_flags):
            ts = float(timestamps_sec[idx]) if idx < len(timestamps_sec) else float(idx)
            if not present:
                if gap_start_ts is None:
                    gap_start_ts = timestamps_sec[idx - 1] if idx > 0 else ts
            else:
                if gap_start_ts is not None:
                    gaps.append(max(0.0, ts - float(gap_start_ts)))
                    gap_start_ts = None
        if gap_start_ts is not None and timestamps_sec:
            gaps.append(max(0.0, float(timestamps_sec[-1]) - float(gap_start_ts)))

        return len(gaps), (max(gaps) if gaps else 0.0)

    @classmethod
    def _extract_pose_vector(cls, pose_frame: Dict[str, Any]) -> Optional[np.ndarray]:
        if not pose_frame.get("detected"):
            return None
        lms = pose_frame.get("landmarks", [])
        if not lms:
            return None
        by_idx = {int(lm["index"]): lm for lm in lms if "index" in lm}
        coords: List[float] = []
        for k_idx in cls.BODY_KEYPOINT_INDICES:
            lm = by_idx.get(k_idx)
            if lm is None:
                return None
            # Require positive visibility if visibility is provided (> 0)
            vis = lm.get("visibility")
            if vis is not None and float(vis) < 0.2:
                return None
            coords.extend([float(lm["x"]), float(lm["y"])])
        return np.asarray(coords, dtype=float) / math.sqrt(len(cls.BODY_KEYPOINT_INDICES))

    @classmethod
    def _extract_hand_kinematics(
        cls,
        hand_per_frame: List[Dict[str, Any]],
        max_gap_sec: float,
        effective_sampling_fps: float,
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        # Build separate time-aligned tracks per handedness key ("Left", "Right", "Unknown")
        all_labels = set()
        for rec in hand_per_frame:
            for h_idx, h in enumerate(rec.get("hands", [])):
                lbl = str(h.get("handedness", "Unknown") or "Unknown")
                key = lbl if lbl in ("Left", "Right") else f"Unknown_{h_idx}"
                all_labels.add(key)

        wrist_disps: List[float] = []
        wrist_speeds: List[float] = []
        wrist_accels: List[float] = []
        tip_speeds: List[float] = []
        all_gaps: List[float] = []
        total_active_dur = 0.0
        total_episodes = 0
        valid_hand_frames = 0
        ts_errors: List[Dict[str, Any]] = []
        longest_speed_series: List[float] = []

        for rec in hand_per_frame:
            if rec.get("detected_hands_count", 0) > 0:
                valid_hand_frames += 1

        for key in sorted(all_labels):
            wrist_obs: List[Tuple[int, float, Optional[np.ndarray]]] = []
            tip_obs: List[Tuple[int, float, Optional[np.ndarray]]] = []

            for rec in hand_per_frame:
                f_idx = int(rec.get("frame_index", 0))
                ts_sec = float(rec.get("timestamp_sec", 0.0))
                matched_hand = None
                for h_idx, h in enumerate(rec.get("hands", [])):
                    lbl = str(h.get("handedness", "Unknown") or "Unknown")
                    h_key = lbl if lbl in ("Left", "Right") else f"Unknown_{h_idx}"
                    if h_key == key:
                        matched_hand = h
                        break

                if matched_hand is None or len(matched_hand.get("landmarks", [])) < 21:
                    wrist_obs.append((f_idx, ts_sec, None))
                    tip_obs.append((f_idx, ts_sec, None))
                else:
                    lms = matched_hand["landmarks"]
                    w_pt = np.array([float(lms[cls.WRIST_INDEX]["x"]), float(lms[cls.WRIST_INDEX]["y"])], dtype=float)
                    t_pts = np.mean(
                        [[float(lms[ti]["x"]), float(lms[ti]["y"])] for ti in cls.FINGERTIP_INDICES],
                        axis=0,
                    )
                    wrist_obs.append((f_idx, ts_sec, w_pt))
                    tip_obs.append((f_idx, ts_sec, t_pts))

            wk = cls._compute_kinematics_from_points(
                wrist_obs,
                max_gap_sec=max_gap_sec,
                active_speed_threshold=cls.HAND_ACTIVE_SPEED_THRESHOLD,
            )
            tk = cls._compute_kinematics_from_points(
                tip_obs,
                max_gap_sec=max_gap_sec,
                active_speed_threshold=cls.HAND_ACTIVE_SPEED_THRESHOLD,
            )

            wrist_disps.extend(wk["displacements"])
            wrist_speeds.extend(wk["speeds"])
            wrist_accels.extend(wk["accelerations"])
            tip_speeds.extend(tk["speeds"])
            all_gaps.extend(wk["gaps"])
            total_active_dur += wk["active_duration_sec"]
            total_episodes += wk["active_episodes"]
            ts_errors.extend(wk["timestamp_errors"])
            if len(wk["speeds"]) > len(longest_speed_series):
                longest_speed_series = wk["speeds"]

        freq_hz, freq_status = cls._estimate_dominant_frequency_hz(
            longest_speed_series,
            effective_sampling_fps=effective_sampling_fps,
        )

        n_disp = len(wrist_disps)
        n_spd = len(wrist_speeds)
        n_acc = len(wrist_accels)

        features = {
            "valid_hand_frames": valid_hand_frames,
            "mean_wrist_displacement": cls._metric(
                float(np.mean(wrist_disps)) if n_disp >= 1 else None,
                "normalized_units",
                n_disp,
            ),
            "mean_wrist_speed": cls._metric(
                float(np.mean(wrist_speeds)) if n_spd >= 1 else None,
                "normalized_units/sec",
                n_spd,
            ),
            "max_wrist_speed": cls._metric(
                float(np.max(wrist_speeds)) if n_spd >= 1 else None,
                "normalized_units/sec",
                n_spd,
            ),
            "mean_wrist_acceleration": cls._metric(
                float(np.mean(wrist_accels)) if n_acc >= 1 else None,
                "normalized_units/sec^2",
                n_acc,
            ),
            "wrist_movement_variability_std": cls._metric(
                float(np.std(wrist_speeds)) if n_spd >= 2 else None,
                "normalized_units/sec",
                n_spd,
            ),
            "mean_fingertip_speed": cls._metric(
                float(np.mean(tip_speeds)) if len(tip_speeds) >= 1 else None,
                "normalized_units/sec",
                len(tip_speeds),
            ),
            "hand_active_movement_duration": cls._metric(
                total_active_dur if n_spd >= 1 else None,
                "seconds",
                n_spd,
            ),
            "hand_movement_episode_count": cls._metric(
                float(total_episodes) if n_spd >= 1 else None,
                "episodes",
                n_spd,
            ),
            "hand_movement_frequency_hz": cls._metric(
                freq_hz,
                "Hz",
                len(longest_speed_series),
                status=freq_status,
            ),
            "hand_tracking_gaps_count": cls._metric(
                float(len(all_gaps)),
                "count",
                len(hand_per_frame),
                status="valid" if hand_per_frame else "insufficient_data",
            ),
            "longest_hand_gap": cls._metric(
                float(max(all_gaps)) if all_gaps else (0.0 if hand_per_frame else None),
                "seconds",
                len(hand_per_frame),
                status="valid" if hand_per_frame else "insufficient_data",
            ),
        }
        return features, ts_errors

    @classmethod
    def extract_from_observations(
        cls,
        cv_output: Dict[str, Any],
        eye_gaze_output: Optional[Dict[str, Any]] = None,
        max_gap_sec: float = DEFAULT_MAX_GAP_SEC,
    ) -> Dict[str, Any]:
        """
        Compute structured temporal features strictly from Phase 2 CV and Eye-Gaze outputs.
        Does NOT duplicate landmark detection or gaze extraction.
        """
        errors: List[Dict[str, Any]] = list(cv_output.get("processing_errors", []))
        if eye_gaze_output:
            errors.extend(eye_gaze_output.get("processing_errors", []))

        cv_status = cv_output.get("status", "failed")
        frame_info = cv_output.get("frame_information", {})
        video_meta = frame_info.get("video_metadata", {})
        file_info = frame_info.get("file_info", {})
        quality_metrics = frame_info.get("quality_metrics") or {}
        frame_tracking = frame_info.get("frame_tracking", {})

        timestamps_sec: List[float] = list(frame_info.get("timestamps_sec", []))
        n_frames = len(timestamps_sec)
        duration_sec = float(video_meta.get("duration_seconds") or 0.0)

        # Compute actual timestamp intervals and check strict monotonicity
        dts: List[float] = []
        non_monotonic = False
        for i in range(1, n_frames):
            dt = float(timestamps_sec[i]) - float(timestamps_sec[i - 1])
            if dt <= 0.0:
                non_monotonic = True
                errors.append({
                    "stage": "timestamp_validation",
                    "frame_index": i,
                    "message": f"Non-increasing timestamp in observation sequence: {timestamps_sec[i - 1]} -> {timestamps_sec[i]}",
                })
            else:
                dts.append(dt)

        obs_span_sec = (
            max(0.0, float(timestamps_sec[-1]) - float(timestamps_sec[0]))
            if n_frames >= 2 and not non_monotonic
            else (
                max(0.0, max(timestamps_sec) - min(timestamps_sec)) if n_frames >= 2 else 0.0
            )
        )
        effective_sampling_fps = (
            (n_frames / duration_sec)
            if duration_sec > 0
            else ((n_frames / obs_span_sec) if obs_span_sec > 0 else 0.0)
        )
        is_irregular = bool(dts and (float(np.std(dts)) > (0.15 * float(np.mean(dts)))))

        if cv_status != "completed" or n_frames == 0:
            sampling_status = "no_observations"
        elif effective_sampling_fps < cls.MIN_SAMPLING_FPS_FOR_FREQUENCY:
            sampling_status = "insufficient_sampling_rate"
        else:
            sampling_status = "adequate"

        sampling_quality = {
            "frames_analyzed": n_frames,
            "readable_frame_count": frame_tracking.get("readable_frame_count", n_frames),
            "skipped_frame_count": frame_tracking.get("skipped_frame_count", 0),
            "corrupted_frame_count": frame_tracking.get("corrupted_frame_count", 0),
            "requested_sampling_fps": frame_info.get("sampling_fps_requested"),
            "effective_sampling_fps": round(effective_sampling_fps, 3),
            "timestamps_strictly_increasing": (not non_monotonic) and (n_frames > 0),
            "mean_dt_sec": round(float(np.mean(dts)), 4) if dts else None,
            "std_dt_sec": round(float(np.std(dts)), 4) if dts else None,
            "min_dt_sec": round(float(min(dts)), 4) if dts else None,
            "max_dt_sec": round(float(max(dts)), 4) if dts else None,
            "is_irregular_sampling": is_irregular,
            "max_allowed_gap_sec": max_gap_sec,
            "sampling_quality_status": sampling_status,
        }

        # ------------------------------------------------------------------
        # 1. Pose Temporal Features
        # ------------------------------------------------------------------
        pose_per_frame = cv_output.get("pose_landmarks", {}).get("per_frame", [])
        pose_obs: List[Tuple[int, float, Optional[np.ndarray]]] = [
            (
                int(rec.get("frame_index", idx)),
                float(rec.get("timestamp_sec", timestamps_sec[idx] if idx < n_frames else 0.0)),
                cls._extract_pose_vector(rec),
            )
            for idx, rec in enumerate(pose_per_frame)
        ]
        pk = cls._compute_kinematics_from_points(
            pose_obs,
            max_gap_sec=max_gap_sec,
            active_speed_threshold=cls.STATIONARY_SPEED_THRESHOLD,
        )
        errors.extend(pk["timestamp_errors"])

        p_disp, p_spd, p_acc = pk["displacements"], pk["speeds"], pk["accelerations"]
        pose_temporal_features = {
            "valid_pose_frames": pk["valid_frames_count"],
            "mean_pose_displacement": cls._metric(
                float(np.mean(p_disp)) if len(p_disp) >= 1 else None,
                "normalized_units",
                len(p_disp),
            ),
            "total_pose_path_length": cls._metric(
                float(np.sum(p_disp)) if len(p_disp) >= 1 else None,
                "normalized_units",
                len(p_disp),
            ),
            "mean_pose_speed": cls._metric(
                float(np.mean(p_spd)) if len(p_spd) >= 1 else None,
                "normalized_units/sec",
                len(p_spd),
            ),
            "max_pose_speed": cls._metric(
                float(np.max(p_spd)) if len(p_spd) >= 1 else None,
                "normalized_units/sec",
                len(p_spd),
            ),
            "mean_pose_acceleration": cls._metric(
                float(np.mean(p_acc)) if len(p_acc) >= 1 else None,
                "normalized_units/sec^2",
                len(p_acc),
            ),
            "movement_variability_std": cls._metric(
                float(np.std(p_spd)) if len(p_spd) >= 2 else None,
                "normalized_units/sec",
                len(p_spd),
            ),
            "pose_active_movement_duration": cls._metric(
                pk["active_duration_sec"] if len(p_spd) >= 1 else None,
                "seconds",
                len(p_spd),
            ),
            "pose_tracking_gaps_count": cls._metric(
                float(len(pk["gaps"])),
                "count",
                len(pose_per_frame),
                status="valid" if pose_per_frame else "insufficient_data",
            ),
            "longest_pose_gap": cls._metric(
                float(max(pk["gaps"])) if pk["gaps"] else (0.0 if pose_per_frame else None),
                "seconds",
                len(pose_per_frame),
                status="valid" if pose_per_frame else "insufficient_data",
            ),
        }

        # ------------------------------------------------------------------
        # 2. Hand Temporal Features
        # ------------------------------------------------------------------
        hand_per_frame = cv_output.get("hand_landmarks", {}).get("per_frame", [])
        hand_temporal_features, hand_ts_errs = cls._extract_hand_kinematics(
            hand_per_frame,
            max_gap_sec=max_gap_sec,
            effective_sampling_fps=effective_sampling_fps,
        )
        errors.extend(hand_ts_errs)

        # ------------------------------------------------------------------
        # 3. Head Motion & Gaze Temporal Features (from EyeGazeObservationAnalyzer)
        # ------------------------------------------------------------------
        gaze_per_frame = (eye_gaze_output or {}).get("per_frame", [])
        head_obs: List[Tuple[int, float, Optional[np.ndarray]]] = []
        gaze_obs: List[Tuple[int, float, Optional[np.ndarray]]] = []
        yaws, pitches, rolls = [], [], []
        h_ratios, v_ratios = [], []

        for idx, rec in enumerate(gaze_per_frame):
            f_idx = int(rec.get("frame_index", idx))
            ts_sec = float(rec.get("timestamp_sec", 0.0))

            hp = rec.get("head_pose")
            if hp and hp.get("yaw_deg") is not None and hp.get("pitch_deg") is not None:
                y_val = float(hp["yaw_deg"])
                p_val = float(hp["pitch_deg"])
                r_val = float(hp.get("roll_deg", 0.0) or 0.0)
                yaws.append(y_val)
                pitches.append(p_val)
                rolls.append(r_val)
                head_obs.append((f_idx, ts_sec, np.array([y_val, p_val, r_val], dtype=float)))
            else:
                head_obs.append((f_idx, ts_sec, None))

            hr = rec.get("binocular_horizontal_ratio")
            vr = rec.get("binocular_vertical_ratio")
            if hr is not None and vr is not None:
                h_ratios.append(float(hr))
                v_ratios.append(float(vr))
                gaze_obs.append((f_idx, ts_sec, np.array([float(hr), float(vr)], dtype=float)))
            else:
                gaze_obs.append((f_idx, ts_sec, None))

        hk = cls._compute_kinematics_from_points(head_obs, max_gap_sec=max_gap_sec, active_speed_threshold=2.0)
        gk = cls._compute_kinematics_from_points(gaze_obs, max_gap_sec=max_gap_sec, active_speed_threshold=0.05)
        errors.extend(hk["timestamp_errors"])
        errors.extend(gk["timestamp_errors"])

        h_disp, h_spd, h_acc = hk["displacements"], hk["speeds"], hk["accelerations"]
        head_motion_features = {
            "valid_head_pose_frames": hk["valid_frames_count"],
            "mean_head_angular_displacement": cls._metric(
                float(np.mean(h_disp)) if len(h_disp) >= 1 else None,
                "degrees",
                len(h_disp),
            ),
            "mean_head_angular_speed": cls._metric(
                float(np.mean(h_spd)) if len(h_spd) >= 1 else None,
                "deg/sec",
                len(h_spd),
            ),
            "max_head_angular_speed": cls._metric(
                float(np.max(h_spd)) if len(h_spd) >= 1 else None,
                "deg/sec",
                len(h_spd),
            ),
            "mean_head_angular_acceleration": cls._metric(
                float(np.mean(h_acc)) if len(h_acc) >= 1 else None,
                "deg/sec^2",
                len(h_acc),
            ),
            "head_motion_variability_std": cls._metric(
                float(np.std(h_spd)) if len(h_spd) >= 2 else None,
                "deg/sec",
                len(h_spd),
            ),
            "yaw_range": cls._metric(
                float(max(yaws) - min(yaws)) if len(yaws) >= 2 else None,
                "degrees",
                len(yaws),
            ),
            "pitch_range": cls._metric(
                float(max(pitches) - min(pitches)) if len(pitches) >= 2 else None,
                "degrees",
                len(pitches),
            ),
            "roll_range": cls._metric(
                float(max(rolls) - min(rolls)) if len(rolls) >= 2 else None,
                "degrees",
                len(rolls),
            ),
            "head_tracking_gaps_count": cls._metric(
                float(len(hk["gaps"])),
                "count",
                len(gaze_per_frame),
                status="valid" if gaze_per_frame else "insufficient_data",
            ),
        }

        g_disp, g_spd = gk["displacements"], gk["speeds"]
        n_gaze_frames = len(gaze_per_frame)
        gaze_cov_pct = (len(h_ratios) / n_gaze_frames * 100.0) if n_gaze_frames > 0 else None
        gaze_miss_pct = (100.0 - gaze_cov_pct) if gaze_cov_pct is not None else 100.0
        gaze_dyn = (eye_gaze_output or {}).get("temporal_gaze_dynamics", {})
        gaze_dyn_permitted = bool(gaze_dyn.get("quality_permits_estimation", False))

        gaze_temporal_features = {
            "valid_gaze_frames": len(h_ratios),
            "gaze_measurement_coverage_percent": cls._metric(
                gaze_cov_pct,
                "percent",
                n_gaze_frames,
                status="valid" if n_gaze_frames > 0 else "insufficient_data",
            ),
            "missing_gaze_percentage": cls._metric(
                gaze_miss_pct if n_gaze_frames > 0 else 100.0,
                "percent",
                n_gaze_frames,
                status="valid" if n_gaze_frames > 0 else "insufficient_data",
            ),
            "mean_relative_gaze_displacement": cls._metric(
                float(np.mean(g_disp)) if len(g_disp) >= 1 else None,
                "normalized_eye_units",
                len(g_disp),
            ),
            "mean_relative_gaze_speed": cls._metric(
                float(np.mean(g_spd)) if len(g_spd) >= 1 else None,
                "normalized_eye_units/sec",
                len(g_spd),
            ),
            "gaze_change_variability_std": cls._metric(
                float(np.std(g_spd)) if len(g_spd) >= 2 else None,
                "normalized_eye_units/sec",
                len(g_spd),
            ),
            "horizontal_gaze_dispersion": cls._metric(
                float(np.std(h_ratios)) if len(h_ratios) >= 2 else None,
                "normalized_eye_units",
                len(h_ratios),
            ),
            "vertical_gaze_dispersion": cls._metric(
                float(np.std(v_ratios)) if len(v_ratios) >= 2 else None,
                "normalized_eye_units",
                len(v_ratios),
            ),
            "fixation_like_periods_count": cls._metric(
                float(len(gaze_dyn.get("fixation_like_periods", []))) if gaze_dyn_permitted else None,
                "count",
                len(g_spd),
                status="valid" if gaze_dyn_permitted else "insufficient_data",
            ),
            "rapid_gaze_shifts_count": cls._metric(
                float(len(gaze_dyn.get("rapid_gaze_shifts", []))) if gaze_dyn_permitted else None,
                "count",
                len(g_spd),
                status="valid" if gaze_dyn_permitted else "insufficient_data",
            ),
            "gaze_tracking_gaps_count": cls._metric(
                float(len(gk["gaps"])),
                "count",
                n_gaze_frames,
                status="valid" if n_gaze_frames > 0 else "insufficient_data",
            ),
            "longest_gaze_gap": cls._metric(
                float(max(gk["gaps"])) if gk["gaps"] else (0.0 if n_gaze_frames > 0 else None),
                "seconds",
                n_gaze_frames,
                status="valid" if n_gaze_frames > 0 else "insufficient_data",
            ),
        }

        # ------------------------------------------------------------------
        # 4. Object & Person Tracking Features (non-clinical)
        # ------------------------------------------------------------------
        person_det = cv_output.get("person_detections", {})
        object_det = cv_output.get("object_detections", {})
        person_pf = person_det.get("per_frame", [])
        object_pf = object_det.get("per_frame", [])

        person_presence = [bool(rec.get("detected_count", 0) > 0) for rec in person_pf]
        object_presence = [bool(rec.get("detected_count", 0) > 0) for rec in object_pf]
        p_gap_cnt, p_longest_gap = cls._compute_presence_gaps(person_presence, timestamps_sec)
        o_gap_cnt, o_longest_gap = cls._compute_presence_gaps(object_presence, timestamps_sec)

        person_tracks = person_det.get("tracks", [])
        object_tracks = object_det.get("tracks", [])
        person_tracked_dur = sum(float(t.get("duration_sec", 0.0)) for t in person_tracks)
        object_tracked_dur = sum(float(t.get("duration_sec", 0.0)) for t in object_tracks)

        object_tracking_features = {
            "person_detection_coverage_percent": cls._metric(
                person_det.get("detection_coverage_percent") if person_pf else None,
                "percent",
                len(person_pf),
                status="valid" if person_pf else "insufficient_data",
            ),
            "person_total_tracked_duration": cls._metric(
                person_tracked_dur if person_tracks else (0.0 if person_pf else None),
                "seconds",
                len(person_tracks),
                status="valid" if person_pf else "insufficient_data",
            ),
            "person_tracking_gaps_count": cls._metric(
                float(p_gap_cnt) if person_pf else None,
                "count",
                len(person_pf),
                status="valid" if person_pf else "insufficient_data",
            ),
            "longest_person_gap": cls._metric(
                p_longest_gap if person_pf else None,
                "seconds",
                len(person_pf),
                status="valid" if person_pf else "insufficient_data",
            ),
            "object_detection_coverage_percent": cls._metric(
                object_det.get("detection_coverage_percent") if object_pf else None,
                "percent",
                len(object_pf),
                status="valid" if object_pf else "insufficient_data",
            ),
            "object_total_tracked_duration": cls._metric(
                object_tracked_dur if object_tracks else (0.0 if object_pf else None),
                "seconds",
                len(object_tracks),
                status="valid" if object_pf else "insufficient_data",
            ),
            "object_tracking_gaps_count": cls._metric(
                float(o_gap_cnt) if object_pf else None,
                "count",
                len(object_pf),
                status="valid" if object_pf else "insufficient_data",
            ),
            "longest_object_gap": cls._metric(
                o_longest_gap if object_pf else None,
                "seconds",
                len(object_pf),
                status="valid" if object_pf else "insufficient_data",
            ),
            "unique_object_tracks_count": cls._metric(
                float(len(object_tracks)) if object_pf else None,
                "count",
                len(object_pf),
                status="valid" if object_pf else "insufficient_data",
            ),
            "detected_object_categories": object_det.get("categories_detected", []),
        }

        # ------------------------------------------------------------------
        # 5. Missing Data Summary & Feature Validity
        # ------------------------------------------------------------------
        cv_miss = cv_output.get("missing_landmark_information", {})
        gaze_miss = (eye_gaze_output or {}).get("missing_and_confidence", {})

        missing_data_summary = {
            "frames_analyzed": n_frames,
            "corrupted_frame_count": frame_tracking.get("corrupted_frame_count", 0),
            "skipped_frame_count": frame_tracking.get("skipped_frame_count", 0),
            "pose_missing_frames": cv_miss.get("pose_missing_frames", n_frames),
            "pose_missing_percentage": cv_miss.get("pose_missing_percentage", 100.0),
            "hand_missing_frames": cv_miss.get("hand_missing_frames", n_frames),
            "hand_missing_percentage": cv_miss.get("hand_missing_percentage", 100.0),
            "person_missing_frames": cv_miss.get("person_missing_frames", n_frames),
            "person_missing_percentage": cv_miss.get("person_missing_percentage", 100.0),
            "face_missing_frames": gaze_miss.get("missing_face_frames", n_gaze_frames),
            "face_missing_percentage": gaze_miss.get("missing_face_percentage", 100.0),
            "iris_missing_frames": gaze_miss.get("missing_iris_frames", n_gaze_frames),
            "iris_missing_percentage": gaze_miss.get("missing_iris_percentage", 100.0),
        }

        pose_valid = len(p_spd) >= 1
        hand_valid = hand_temporal_features["mean_wrist_speed"]["value"] is not None
        head_valid = len(h_spd) >= 1
        gaze_valid = len(g_spd) >= 1
        obj_valid = len(person_pf) >= 1 or len(object_pf) >= 1

        insufficient_reasons: List[str] = []
        if cv_status != "completed" or n_frames == 0:
            insufficient_reasons.append("No valid observation frames available.")
        if not pose_valid:
            insufficient_reasons.append("Insufficient consecutive valid pose detections.")
        if not hand_valid:
            insufficient_reasons.append("Insufficient consecutive valid hand detections.")
        if not head_valid:
            insufficient_reasons.append("Insufficient consecutive valid head-pose detections.")
        if not gaze_valid:
            insufficient_reasons.append("Insufficient consecutive valid eye-gaze detections.")
        if sampling_status == "insufficient_sampling_rate":
            insufficient_reasons.append("Effective sampling rate is too low for frequency/fixation dynamics.")

        domain_flags = [pose_valid, hand_valid, head_valid, gaze_valid, obj_valid]
        completeness_pct = round(sum(1 for f in domain_flags if f) / len(domain_flags) * 100.0, 2)

        feature_validity = {
            "pose_features_valid": pose_valid,
            "hand_features_valid": hand_valid,
            "head_motion_valid": head_valid,
            "gaze_features_valid": gaze_valid,
            "object_tracking_valid": obj_valid,
            "overall_feature_completeness_percent": completeness_pct,
            "insufficient_data_reasons": insufficient_reasons,
        }

        return {
            "pipeline_version": cls.PIPELINE_VERSION,
            "video_metadata": {
                **file_info,
                **video_meta,
                "data_quality_score": quality_metrics.get("data_quality_score"),
                "media_quality_status": quality_metrics.get("media_quality_status"),
            },
            "observation_duration": {
                "total_video_duration_sec": round(duration_sec, 3),
                "valid_observation_span_sec": round(obs_span_sec, 4),
                "active_pose_observation_duration_sec": round(pk["valid_observation_span_sec"], 4),
                "active_gaze_observation_duration_sec": round(gk["valid_observation_span_sec"], 4),
            },
            "sampling_quality": sampling_quality,
            "pose_temporal_features": pose_temporal_features,
            "hand_temporal_features": hand_temporal_features,
            "head_motion_features": head_motion_features,
            "gaze_temporal_features": gaze_temporal_features,
            "object_tracking_features": object_tracking_features,
            "missing_data_summary": missing_data_summary,
            "feature_validity": feature_validity,
            "errors": errors,
            "ethical_status": cls.get_ethical_status(),
        }

    @classmethod
    def extract_from_video(
        cls,
        file_path: Union[str, Path],
        sample_fps: float = 5.0,
        max_frames: int = 150,
        yolo_conf: float = 0.30,
        max_gap_sec: float = DEFAULT_MAX_GAP_SEC,
        calibration: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Orchestrate Phase 2 observations (UnifiedCVEngine + EyeGazeObservationAnalyzer)
        and extract Phase 3 temporal features without duplicating detection logic.
        """
        cv_output = UnifiedCVEngine.analyze_video(
            file_path=file_path,
            sample_fps=sample_fps,
            max_frames=max_frames,
            yolo_conf=yolo_conf,
        )
        if cv_output.get("status") != "completed":
            return cls.extract_from_observations(
                cv_output=cv_output,
                eye_gaze_output=None,
                max_gap_sec=max_gap_sec,
            )

        eye_gaze_output = EyeGazeObservationAnalyzer.analyze_video(
            file_path=file_path,
            sample_fps=sample_fps,
            max_frames=max_frames,
            calibration=calibration,
        )
        return cls.extract_from_observations(
            cv_output=cv_output,
            eye_gaze_output=eye_gaze_output,
            max_gap_sec=max_gap_sec,
        )
