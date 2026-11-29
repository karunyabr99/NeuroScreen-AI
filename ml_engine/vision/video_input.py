import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np


class VideoInputProcessor:
    """
    Real OpenCV (cv2.VideoCapture) video validation and frame extraction module.

    Validates video container format, file size, resolution, FPS, duration, and
    frame decodability. Tracks readable, skipped, and corrupted frames, and
    computes per-frame brightness and Laplacian sharpness metrics.

    Never fabricates synthetic frames or behavioral measurements when decoding fails.
    """

    SUPPORTED_VIDEO_FORMATS = {".mp4", ".mov", ".avi", ".webm", ".mkv"}
    MAX_FILE_SIZE_BYTES = 100 * 1024 * 1024  # 100 MB
    MIN_FILE_SIZE_BYTES = 1024  # 1 KB
    MIN_DURATION_SEC = 3.0
    MAX_DURATION_SEC = 600.0  # 10 minutes
    MIN_WIDTH = 64
    MIN_HEIGHT = 64
    LOW_RES_WARNING_WIDTH = 320
    LOW_RES_WARNING_HEIGHT = 240

    @staticmethod
    def _decode_fourcc(fourcc_val: float) -> str:
        try:
            code = int(fourcc_val)
            if code <= 0:
                return "unknown"
            chars = [chr((code >> (8 * i)) & 0xFF) for i in range(4)]
            cleaned = "".join(c if 32 <= ord(c) <= 126 else "?" for c in chars).strip()
            return cleaned or "unknown"
        except Exception:
            return "unknown"

    @staticmethod
    def _is_valid_frame(frame: Any) -> bool:
        return (
            frame is not None
            and isinstance(frame, np.ndarray)
            and frame.size > 0
            and frame.ndim >= 2
            and frame.shape[0] > 0
            and frame.shape[1] > 0
        )

    @classmethod
    def _build_rejected_result(
        cls,
        status: str,
        error_code: str,
        message: str,
        file_info: Dict[str, Any],
        video_metadata: Optional[Dict[str, Any]] = None,
        warnings: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        return {
            "is_valid": False,
            "status": status,
            "error_code": error_code,
            "message": message,
            "errors": [message],
            "warnings": warnings or [],
            "file_info": file_info,
            "video_metadata": video_metadata or {},
            "quality_metrics": None,
            "frame_tracking": {
                "readable_frame_count": (video_metadata or {}).get("readable_frame_count", 0),
                "sampled_frame_count": 0,
                "skipped_frame_count": 0,
                "corrupted_frame_count": (video_metadata or {}).get("corrupted_frame_count", 0),
            },
        }

    @classmethod
    def validate_and_extract(
        cls,
        file_path: Union[str, Path],
        sample_fps: float = 5.0,
        max_frames: int = 300,
        collect_frames: bool = True,
        min_duration_sec: Optional[float] = None,
        max_duration_sec: Optional[float] = None,
        max_file_size_bytes: Optional[int] = None,
        color_mode: str = "bgr",
    ) -> Dict[str, Any]:
        """
        Validate a video file via cv2.VideoCapture and extract sampled frames + quality metrics.

        Args:
            file_path: Path to the video file.
            sample_fps: Target sampling rate (frames per second) for extracted frames.
            max_frames: Maximum number of sampled frames to retain in memory.
            collect_frames: Whether to store decoded frames in the returned dictionary.
            min_duration_sec: Override minimum allowed duration (defaults to 3.0s).
            max_duration_sec: Override maximum allowed duration (defaults to 600.0s).
            max_file_size_bytes: Override maximum allowed file size (defaults to 100 MB).
            color_mode: 'bgr' (OpenCV native), 'rgb', or 'gray'.
        """
        path = Path(file_path)
        min_dur = cls.MIN_DURATION_SEC if min_duration_sec is None else float(min_duration_sec)
        max_dur = cls.MAX_DURATION_SEC if max_duration_sec is None else float(max_duration_sec)
        max_size = cls.MAX_FILE_SIZE_BYTES if max_file_size_bytes is None else int(max_file_size_bytes)

        if sample_fps <= 0:
            raise ValueError("sample_fps must be positive.")
        if max_frames <= 0:
            raise ValueError("max_frames must be positive.")

        if not path.exists() or not path.is_file():
            res = cls._build_rejected_result(
                status="rejected_not_found",
                error_code="VIDEO_NOT_FOUND",
                message="Video file does not exist on disk.",
                file_info={"filename": path.name, "format": path.suffix.lower()},
            )
            res["frames"] = []
            res["grayscale_frames"] = []
            res["timestamps_sec"] = []
            return res

        ext = path.suffix.lower()
        file_size = path.stat().st_size
        file_info = {
            "filename": path.name,
            "format": ext,
            "file_size_bytes": file_size,
            "file_size_mb": round(file_size / (1024 * 1024), 4),
        }

        if ext not in cls.SUPPORTED_VIDEO_FORMATS:
            res = cls._build_rejected_result(
                status="rejected_unsupported_format",
                error_code="UNSUPPORTED_VIDEO_FORMAT",
                message=(
                    f"Unsupported video format '{ext}'. "
                    f"Supported formats: {', '.join(sorted(cls.SUPPORTED_VIDEO_FORMATS))}"
                ),
                file_info=file_info,
            )
            res["frames"] = []
            res["grayscale_frames"] = []
            res["timestamps_sec"] = []
            return res

        if file_size > max_size:
            res = cls._build_rejected_result(
                status="rejected_file_too_large",
                error_code="FILE_TOO_LARGE",
                message=(
                    f"Video file size ({round(file_size / (1024 * 1024), 2)} MB) "
                    f"exceeds maximum limit of {round(max_size / (1024 * 1024), 2)} MB."
                ),
                file_info=file_info,
            )
            res["frames"] = []
            res["grayscale_frames"] = []
            res["timestamps_sec"] = []
            return res

        if file_size < cls.MIN_FILE_SIZE_BYTES:
            res = cls._build_rejected_result(
                status="rejected_corrupted",
                error_code="VIDEO_TOO_SMALL_OR_EMPTY",
                message="Video file is empty or corrupted (< 1 KB).",
                file_info=file_info,
            )
            res["frames"] = []
            res["grayscale_frames"] = []
            res["timestamps_sec"] = []
            return res

        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            cap.release()
            res = cls._build_rejected_result(
                status="rejected_unreadable",
                error_code="VIDEO_UNREADABLE_OR_UNSUPPORTED_CODEC",
                message=(
                    "Could not open video stream with OpenCV (corrupted container or "
                    "unsupported codec)."
                ),
                file_info=file_info,
            )
            res["frames"] = []
            res["grayscale_frames"] = []
            res["timestamps_sec"] = []
            return res

        warnings: List[str] = []
        sampled_frames: List[np.ndarray] = []
        grayscale_frames: List[np.ndarray] = []
        timestamps_sec: List[float] = []
        brightness_values: List[float] = []
        sharpness_values: List[float] = []
        contrast_values: List[float] = []

        readable_frame_count = 0
        corrupted_frame_count = 0
        skipped_frame_count = 0

        try:
            reported_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            reported_frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            reported_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            reported_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            codec_fourcc = cls._decode_fourcc(cap.get(cv2.CAP_PROP_FOURCC))

            has_valid_reported_fps = (
                math.isfinite(reported_fps) and 0.5 <= reported_fps <= 240.0
            )
            sample_interval = (
                max(1, round(reported_fps / sample_fps)) if has_valid_reported_fps else 1
            )

            expected_height: Optional[int] = reported_height if reported_height > 0 else None
            expected_width: Optional[int] = reported_width if reported_width > 0 else None
            last_pos_msec = 0.0
            frame_idx = 0

            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                if not cls._is_valid_frame(frame):
                    corrupted_frame_count += 1
                    frame_idx += 1
                    continue

                fh, fw = int(frame.shape[0]), int(frame.shape[1])
                if expected_height is None or expected_width is None:
                    expected_height, expected_width = fh, fw
                elif fh != expected_height or fw != expected_width:
                    corrupted_frame_count += 1
                    frame_idx += 1
                    continue

                readable_frame_count += 1
                pos_msec = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
                if math.isfinite(pos_msec) and pos_msec > last_pos_msec:
                    last_pos_msec = pos_msec

                should_sample = (
                    (frame_idx % sample_interval == 0)
                    and (len(brightness_values) < max_frames)
                )

                if should_sample:
                    if frame.ndim == 3 and frame.shape[2] >= 3:
                        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    elif frame.ndim == 2:
                        gray = frame
                    else:
                        gray = frame[..., 0]

                    brightness_values.append(float(np.mean(gray)))
                    contrast_values.append(float(np.std(gray)))
                    sharpness_values.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))

                    if has_valid_reported_fps:
                        timestamps_sec.append(round(frame_idx / reported_fps, 4))
                    else:
                        timestamps_sec.append(round(pos_msec / 1000.0, 4))

                    if collect_frames:
                        if color_mode == "rgb" and frame.ndim == 3 and frame.shape[2] >= 3:
                            sampled_frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                        elif color_mode == "gray":
                            sampled_frames.append(gray)
                        else:
                            sampled_frames.append(frame)
                        grayscale_frames.append(gray)
                else:
                    skipped_frame_count += 1

                frame_idx += 1

            # Check if stream ended prematurely compared to container metadata
            if reported_frame_count > 0:
                total_decoded_attempts = readable_frame_count + corrupted_frame_count
                if readable_frame_count == 0:
                    corrupted_frame_count = max(corrupted_frame_count, reported_frame_count)
                elif total_decoded_attempts < reported_frame_count - 1:
                    missing_frames = reported_frame_count - total_decoded_attempts
                    corrupted_frame_count += missing_frames
                    warnings.append(
                        f"Video stream ended early: {missing_frames} expected frames could not be decoded."
                    )
        finally:
            cap.release()

        width = int(expected_width or reported_width or 0)
        height = int(expected_height or reported_height or 0)

        if readable_frame_count == 0:
            res = cls._build_rejected_result(
                status="rejected_corrupted",
                error_code="NO_READABLE_FRAMES",
                message="Video decoding failed: 0 readable frames could be extracted.",
                file_info=file_info,
                video_metadata={
                    "width": width,
                    "height": height,
                    "resolution": f"{width}x{height}",
                    "fps": round(reported_fps, 3) if math.isfinite(reported_fps) else 0.0,
                    "reported_frame_count": reported_frame_count,
                    "readable_frame_count": 0,
                    "corrupted_frame_count": corrupted_frame_count,
                    "duration_seconds": 0.0,
                    "codec_fourcc": codec_fourcc,
                },
                warnings=warnings,
            )
            res["frames"] = []
            res["grayscale_frames"] = []
            res["timestamps_sec"] = []
            return res

        # Determine effective FPS and duration
        if has_valid_reported_fps:
            fps = reported_fps
            duration_seconds = readable_frame_count / fps
        elif last_pos_msec > 0 and readable_frame_count > 1:
            duration_seconds = last_pos_msec / 1000.0
            fps = readable_frame_count / duration_seconds if duration_seconds > 0 else 0.0
            warnings.append("Container FPS metadata was invalid; estimated FPS from frame timestamps.")
        else:
            fps = 0.0
            duration_seconds = 0.0

        video_metadata = {
            "width": width,
            "height": height,
            "resolution": f"{width}x{height}",
            "fps": round(float(fps), 3),
            "reported_frame_count": reported_frame_count,
            "readable_frame_count": readable_frame_count,
            "corrupted_frame_count": corrupted_frame_count,
            "duration_seconds": round(float(duration_seconds), 3),
            "codec_fourcc": codec_fourcc,
        }

        if width < cls.MIN_WIDTH or height < cls.MIN_HEIGHT:
            res = cls._build_rejected_result(
                status="rejected_invalid_resolution",
                error_code="INVALID_RESOLUTION",
                message=(
                    f"Video resolution {width}x{height} is below minimum "
                    f"required {cls.MIN_WIDTH}x{cls.MIN_HEIGHT}."
                ),
                file_info=file_info,
                video_metadata=video_metadata,
                warnings=warnings,
            )
            res["frames"] = []
            res["grayscale_frames"] = []
            res["timestamps_sec"] = []
            return res

        if not math.isfinite(fps) or fps <= 0.0 or duration_seconds <= 0.0:
            res = cls._build_rejected_result(
                status="rejected_invalid_fps",
                error_code="INVALID_FPS_OR_DURATION",
                message="Could not determine valid positive FPS or video duration.",
                file_info=file_info,
                video_metadata=video_metadata,
                warnings=warnings,
            )
            res["frames"] = []
            res["grayscale_frames"] = []
            res["timestamps_sec"] = []
            return res

        if duration_seconds < min_dur:
            res = cls._build_rejected_result(
                status="rejected_too_short",
                error_code="VIDEO_DURATION_TOO_SHORT",
                message=(
                    f"Video duration ({duration_seconds:.2f}s) is below the minimum "
                    f"required {min_dur:.1f}s."
                ),
                file_info=file_info,
                video_metadata=video_metadata,
                warnings=warnings,
            )
            res["frames"] = []
            res["grayscale_frames"] = []
            res["timestamps_sec"] = []
            return res

        if duration_seconds > max_dur:
            res = cls._build_rejected_result(
                status="rejected_too_long",
                error_code="VIDEO_DURATION_TOO_LONG",
                message=(
                    f"Video duration ({duration_seconds:.2f}s) exceeds the maximum "
                    f"allowed {max_dur:.1f}s."
                ),
                file_info=file_info,
                video_metadata=video_metadata,
                warnings=warnings,
            )
            res["frames"] = []
            res["grayscale_frames"] = []
            res["timestamps_sec"] = []
            return res

        if width < cls.LOW_RES_WARNING_WIDTH or height < cls.LOW_RES_WARNING_HEIGHT:
            warnings.append(
                f"Low video resolution ({width}x{height}); landmark tracking accuracy may be reduced."
            )

        # Compute brightness and Laplacian sharpness quality metrics
        mean_brightness = float(np.mean(brightness_values))
        min_brightness = float(np.min(brightness_values))
        max_brightness = float(np.max(brightness_values))
        mean_contrast = float(np.mean(contrast_values))

        mean_sharpness = float(np.mean(sharpness_values))
        min_sharpness = float(np.min(sharpness_values))
        max_sharpness = float(np.max(sharpness_values))

        if mean_brightness < 50.0:
            lighting_status = "underexposed"
            warnings.append("Low ambient illumination detected (mean brightness < 50).")
        elif mean_brightness > 205.0:
            lighting_status = "overexposed"
            warnings.append("Excessive brightness/overexposure detected (mean brightness > 205).")
        elif mean_contrast < 12.0:
            lighting_status = "low_contrast"
            warnings.append("Low frame contrast detected.")
        else:
            lighting_status = "balanced"

        if mean_sharpness >= 200.0:
            sharpness_status = "sharp"
        elif mean_sharpness >= 80.0:
            sharpness_status = "adequate"
        else:
            sharpness_status = "blurred"
            warnings.append("Motion blur or soft focus detected (Laplacian variance < 80).")

        total_seen = readable_frame_count + corrupted_frame_count
        corruption_ratio = corrupted_frame_count / total_seen if total_seen > 0 else 0.0

        quality_score = 0.50
        if sharpness_status == "sharp":
            quality_score += 0.25
        elif sharpness_status == "adequate":
            quality_score += 0.15
        if lighting_status == "balanced":
            quality_score += 0.25
        elif lighting_status == "low_contrast":
            quality_score += 0.10
        if width < cls.LOW_RES_WARNING_WIDTH or height < cls.LOW_RES_WARNING_HEIGHT:
            quality_score -= 0.15
        quality_score -= min(0.35, corruption_ratio * 0.5)
        quality_score = round(max(0.10, min(1.0, quality_score)), 2)

        if corrupted_frame_count > 0:
            quality_status = "degraded_corrupted_frames"
        elif lighting_status in ("underexposed", "overexposed"):
            quality_status = "degraded_lighting"
        elif sharpness_status == "blurred":
            quality_status = "motion_blurred"
        elif width < cls.LOW_RES_WARNING_WIDTH or height < cls.LOW_RES_WARNING_HEIGHT:
            quality_status = "low_resolution"
        elif quality_score >= 0.85:
            quality_status = "validated_high"
        else:
            quality_status = "validated_adequate"

        quality_metrics = {
            "data_quality_score": quality_score,
            "media_quality_status": quality_status,
            "mean_brightness": round(mean_brightness, 2),
            "min_brightness": round(min_brightness, 2),
            "max_brightness": round(max_brightness, 2),
            "mean_rms_contrast": round(mean_contrast, 2),
            "lighting_status": lighting_status,
            "mean_laplacian_sharpness": round(mean_sharpness, 2),
            "min_laplacian_sharpness": round(min_sharpness, 2),
            "max_laplacian_sharpness": round(max_sharpness, 2),
            "sharpness_status": sharpness_status,
            "corrupted_frame_ratio": round(corruption_ratio, 4),
        }

        return {
            "is_valid": True,
            "status": "validated",
            "error_code": None,
            "message": "Video validated and frames extracted successfully via OpenCV.",
            "errors": [],
            "warnings": warnings,
            "file_info": file_info,
            "video_metadata": video_metadata,
            "quality_metrics": quality_metrics,
            "frame_tracking": {
                "readable_frame_count": readable_frame_count,
                "sampled_frame_count": len(brightness_values),
                "skipped_frame_count": skipped_frame_count,
                "corrupted_frame_count": corrupted_frame_count,
            },
            "frames": sampled_frames if collect_frames else [],
            "grayscale_frames": grayscale_frames if collect_frames else [],
            "timestamps_sec": timestamps_sec,
        }

    @classmethod
    def validate_video(
        cls,
        file_path: Union[str, Path],
        min_duration_sec: Optional[float] = None,
        max_duration_sec: Optional[float] = None,
        max_file_size_bytes: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Validate a video file via cv2.VideoCapture without retaining frames in memory.
        """
        result = cls.validate_and_extract(
            file_path=file_path,
            sample_fps=2.0,
            max_frames=120,
            collect_frames=False,
            min_duration_sec=min_duration_sec,
            max_duration_sec=max_duration_sec,
            max_file_size_bytes=max_file_size_bytes,
        )
        result.pop("frames", None)
        result.pop("grayscale_frames", None)
        return result

    @classmethod
    def extract_frames(
        cls,
        file_path: Union[str, Path],
        sample_fps: float = 5.0,
        max_frames: int = 300,
        color_mode: str = "bgr",
        min_duration_sec: Optional[float] = None,
        max_duration_sec: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Validate video and extract sampled frames with timestamps and quality metrics.
        """
        return cls.validate_and_extract(
            file_path=file_path,
            sample_fps=sample_fps,
            max_frames=max_frames,
            collect_frames=True,
            min_duration_sec=min_duration_sec,
            max_duration_sec=max_duration_sec,
            color_mode=color_mode,
        )
