from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO


class IoUObjectTracker:
    """
    Deterministic multi-frame IoU + class-label tracker using SciPy linear assignment.
    Provides consistent temporal track IDs without requiring external 'lap' dependency.
    """

    def __init__(self, iou_threshold: float = 0.25, max_missed_frames: int = 3):
        self.iou_threshold = iou_threshold
        self.max_missed_frames = max_missed_frames
        self._next_track_id = 1
        self._tracks: Dict[int, Dict[str, Any]] = {}

    @staticmethod
    def _compute_iou(box_a: List[float], box_b: List[float]) -> float:
        x_a = max(box_a[0], box_b[0])
        y_a = max(box_a[1], box_b[1])
        x_b = min(box_a[2], box_b[2])
        y_b = min(box_a[3], box_b[3])

        inter_w = max(0.0, x_b - x_a)
        inter_h = max(0.0, y_b - y_a)
        inter_area = inter_w * inter_h
        if inter_area <= 0.0:
            return 0.0

        area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
        area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
        union = area_a + area_b - inter_area
        return inter_area / union if union > 0.0 else 0.0

    def update(
        self,
        detections: List[Dict[str, Any]],
        frame_idx: int,
        timestamp_sec: float,
    ) -> List[Dict[str, Any]]:
        """
        Match current frame detections to active tracks and return detections with track_id.
        """
        # Age existing tracks
        active_ids = [
            tid for tid, t in self._tracks.items()
            if (frame_idx - t["last_frame_idx"]) <= self.max_missed_frames
        ]

        if not detections:
            return []

        assigned_det_to_track: Dict[int, int] = {}

        if active_ids:
            cost_matrix = np.ones((len(active_ids), len(detections)), dtype=np.float64)
            for r, tid in enumerate(active_ids):
                track = self._tracks[tid]
                for c, det in enumerate(detections):
                    if track["label"] == det["label"]:
                        iou = self._compute_iou(track["bbox_xyxy"], det["bbox_xyxy"])
                        if iou >= self.iou_threshold:
                            cost_matrix[r, c] = 1.0 - iou

            row_ind, col_ind = linear_sum_assignment(cost_matrix)
            for r, c in zip(row_ind, col_ind):
                if cost_matrix[r, c] <= (1.0 - self.iou_threshold):
                    assigned_det_to_track[c] = active_ids[r]

        tracked_detections: List[Dict[str, Any]] = []
        for idx, det in enumerate(detections):
            if idx in assigned_det_to_track:
                tid = assigned_det_to_track[idx]
                track = self._tracks[tid]
                track["bbox_xyxy"] = det["bbox_xyxy"]
                track["last_frame_idx"] = frame_idx
                track["last_seen_sec"] = timestamp_sec
                track["frames_seen"] += 1
                track["confidences"].append(det["confidence"])
            else:
                tid = self._next_track_id
                self._next_track_id += 1
                self._tracks[tid] = {
                    "track_id": tid,
                    "label": det["label"],
                    "class_id": det["class_id"],
                    "bbox_xyxy": det["bbox_xyxy"],
                    "first_frame_idx": frame_idx,
                    "last_frame_idx": frame_idx,
                    "first_seen_sec": timestamp_sec,
                    "last_seen_sec": timestamp_sec,
                    "frames_seen": 1,
                    "confidences": [det["confidence"]],
                }

            enriched = dict(det)
            enriched["track_id"] = tid
            tracked_detections.append(enriched)

        return tracked_detections

    def summarize_tracks(self) -> List[Dict[str, Any]]:
        summaries = []
        for tid in sorted(self._tracks.keys()):
            t = self._tracks[tid]
            confs = t["confidences"]
            summaries.append({
                "track_id": tid,
                "label": t["label"],
                "class_id": t["class_id"],
                "frames_seen": t["frames_seen"],
                "first_seen_sec": round(float(t["first_seen_sec"]), 4),
                "last_seen_sec": round(float(t["last_seen_sec"]), 4),
                "duration_sec": round(max(0.0, float(t["last_seen_sec"] - t["first_seen_sec"])), 4),
                "mean_confidence": round(float(np.mean(confs)), 4) if confs else 0.0,
            })
        return summaries


from ml_engine.config import get_vision_models_dir


class ObjectDetector:
    """
    Detects and tracks visible persons and general objects in video frames using YOLO11n.
    This is general person/object detection only, not autism screening or clinical interpretation.
    """

    _DEFAULT_MODEL_PATH = Path(__file__).parent / "models" / "yolo11n.pt"
    MODEL_PATH = _DEFAULT_MODEL_PATH
    _cached_model: Optional[YOLO] = None
    _cached_model_path: Optional[Path] = None

    @classmethod
    def get_model_path(cls) -> Path:
        if cls.MODEL_PATH != cls._DEFAULT_MODEL_PATH:
            return Path(cls.MODEL_PATH)
        return get_vision_models_dir() / "yolo11n.pt"

    @classmethod
    def get_model(cls) -> YOLO:
        model_path = cls.get_model_path()
        if not model_path.is_file():
            raise FileNotFoundError(f"YOLO model file not found: {model_path}")
        if cls._cached_model is None or cls._cached_model_path != model_path:
            try:
                cv2.setNumThreads(0)
            except Exception:
                pass
            try:
                import torch
                torch.set_num_threads(1)
            except Exception:
                pass
            cls._cached_model = YOLO(str(model_path))
            cls._cached_model_path = model_path
        return cls._cached_model

    @staticmethod
    def _predict_boxes(model: Any, frame: np.ndarray, conf: float) -> List[Dict[str, Any]]:
        """
        Execute YOLO11n inference on a single BGR frame and return raw detections.
        For real Ultralytics YOLO models, runs eval-mode forward + LetterBox + NMS
        directly to avoid macOS Conv+BN fusion crashes after VideoCapture initialization.
        """
        h, w = int(frame.shape[0]), int(frame.shape[1])

        if not isinstance(model, YOLO):
            results = model.predict(frame, verbose=False, conf=conf)
            raw: List[Dict[str, Any]] = []
            for result in results:
                if result.boxes is None:
                    continue
                for box in result.boxes:
                    class_id = int(box.cls[0].item())
                    label = str(model.names[class_id])
                    confidence = float(box.conf[0].item())
                    x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
                    raw.append({
                        "class_id": class_id,
                        "label": label,
                        "confidence": round(confidence, 4),
                        "bbox_xyxy": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                        "bbox_normalized": [
                            round(max(0.0, min(1.0, x1 / max(1, w))), 4),
                            round(max(0.0, min(1.0, y1 / max(1, h))), 4),
                            round(max(0.0, min(1.0, x2 / max(1, w))), 4),
                            round(max(0.0, min(1.0, y2 / max(1, h))), 4),
                        ],
                    })
            return raw

        import torch
        from ultralytics.data.augment import LetterBox
        from ultralytics.utils import nms, ops

        lb = LetterBox((640, 640), auto=True, stride=32)(image=frame)
        tensor = (
            torch.from_numpy(lb[:, :, ::-1].transpose((2, 0, 1)).copy())
            .unsqueeze(0)
            .float()
            / 255.0
        )
        model.model.eval()
        with torch.no_grad():
            preds = model.model(tensor)
        dets = nms.non_max_suppression(preds, conf_thres=conf, iou_thres=0.45)

        raw_dets: List[Dict[str, Any]] = []
        if dets and len(dets[0]) > 0:
            det = dets[0].clone()
            det[:, :4] = ops.scale_boxes(tensor.shape[2:], det[:, :4], frame.shape)
            for row in det.tolist():
                x1, y1, x2, y2, confidence, cls_f = row[:6]
                class_id = int(cls_f)
                label = str(model.names[class_id])
                raw_dets.append({
                    "class_id": class_id,
                    "label": label,
                    "confidence": round(float(confidence), 4),
                    "bbox_xyxy": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                    "bbox_normalized": [
                        round(max(0.0, min(1.0, x1 / max(1, w))), 4),
                        round(max(0.0, min(1.0, y1 / max(1, h))), 4),
                        round(max(0.0, min(1.0, x2 / max(1, w))), 4),
                        round(max(0.0, min(1.0, y2 / max(1, h))), 4),
                    ],
                })
        return raw_dets

    @classmethod
    def detect_and_track_frames(
        cls,
        frames_bgr: List[np.ndarray],
        timestamps_sec: Optional[List[float]] = None,
        conf: float = 0.30,
    ) -> Dict[str, Any]:
        """
        Run YOLO11n person and object detection across pre-extracted BGR frames,
        separating person detections from non-person objects and assigning temporal track IDs.
        """
        if not cls.get_model_path().is_file():
            return {
                "status": "error",
                "message": "YOLO model file not found",
                "person_detections": {},
                "object_detections": {},
                "processing_errors": [{"stage": "yolo_init", "message": "YOLO model file not found"}],
            }

        model = cls.get_model()
        person_tracker = IoUObjectTracker(iou_threshold=0.25, max_missed_frames=3)
        object_tracker = IoUObjectTracker(iou_threshold=0.25, max_missed_frames=3)

        n_frames = len(frames_bgr)
        ts_list = timestamps_sec if (timestamps_sec and len(timestamps_sec) == n_frames) else [
            round(i * 0.2, 4) for i in range(n_frames)
        ]

        person_frames: List[Dict[str, Any]] = []
        object_frames: List[Dict[str, Any]] = []
        person_confs: List[float] = []
        object_confs: List[float] = []
        object_category_counts: Dict[str, int] = {}
        frames_with_person = 0
        frames_with_objects = 0
        errors: List[Dict[str, Any]] = []

        for idx, frame in enumerate(frames_bgr):
            ts_sec = float(ts_list[idx])

            raw_persons: List[Dict[str, Any]] = []
            raw_objects: List[Dict[str, Any]] = []

            try:
                frame_dets = cls._predict_boxes(model, frame, conf=conf)
                for det in frame_dets:
                    if det["label"] == "person" or det["class_id"] == 0:
                        raw_persons.append(det)
                        person_confs.append(float(det["confidence"]))
                    else:
                        raw_objects.append(det)
                        object_confs.append(float(det["confidence"]))
                        lbl = det["label"]
                        object_category_counts[lbl] = object_category_counts.get(lbl, 0) + 1
            except Exception as exc:
                errors.append({
                    "stage": "yolo_predict",
                    "frame_index": idx,
                    "timestamp_sec": ts_sec,
                    "message": str(exc),
                })

            tracked_persons = person_tracker.update(raw_persons, frame_idx=idx, timestamp_sec=ts_sec)
            tracked_objects = object_tracker.update(raw_objects, frame_idx=idx, timestamp_sec=ts_sec)

            if tracked_persons:
                frames_with_person += 1
            if tracked_objects:
                frames_with_objects += 1

            person_frames.append({
                "frame_index": idx,
                "timestamp_sec": ts_sec,
                "detected_count": len(tracked_persons),
                "detections": tracked_persons,
            })
            object_frames.append({
                "frame_index": idx,
                "timestamp_sec": ts_sec,
                "detected_count": len(tracked_objects),
                "detections": tracked_objects,
            })

        person_tracks = person_tracker.summarize_tracks()
        object_tracks = object_tracker.summarize_tracks()

        return {
            "status": "completed",
            "frames_analyzed": n_frames,
            "tracking_method": "scipy_iou_hungarian_v1",
            "person_detections": {
                "frames_with_person": frames_with_person,
                "detection_coverage_percent": round(frames_with_person / n_frames * 100, 2) if n_frames else 0.0,
                "total_detections": len(person_confs),
                "unique_track_count": len(person_tracks),
                "mean_confidence": round(float(np.mean(person_confs)), 4) if person_confs else None,
                "tracks": person_tracks,
                "per_frame": person_frames,
            },
            "object_detections": {
                "frames_with_objects": frames_with_objects,
                "detection_coverage_percent": round(frames_with_objects / n_frames * 100, 2) if n_frames else 0.0,
                "total_detections": len(object_confs),
                "unique_track_count": len(object_tracks),
                "categories_detected": sorted(object_category_counts.keys()),
                "category_detection_counts": object_category_counts,
                "mean_confidence": round(float(np.mean(object_confs)), 4) if object_confs else None,
                "tracks": object_tracks,
                "per_frame": object_frames,
            },
            "processing_errors": errors,
            "model": "YOLO11n pretrained general person and object detector",
            "clinical_interpretation": "not_performed",
        }

    @classmethod
    def analyze_video(
        cls,
        video_path: str,
        sample_fps: float = 2.0
    ) -> Dict[str, Any]:
        """
        Backward-compatible video object detection entrypoint.
        """
        path = Path(video_path)

        if not path.is_file():
            return {"status": "error", "message": "Video not found"}

        if sample_fps <= 0:
            return {"status": "error", "message": "Invalid sample_fps"}

        if not cls.get_model_path().is_file():
            return {
                "status": "error",
                "message": "YOLO model file not found"
            }

        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            return {"status": "error", "message": "Cannot open video"}

        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 0:
            cap.release()
            return {"status": "error", "message": "Invalid video FPS"}

        interval = max(1, round(fps / sample_fps))
        frame_no = 0
        frames_bgr: List[np.ndarray] = []
        timestamps_sec: List[float] = []

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if frame is not None and frame.size > 0 and (frame_no % interval == 0):
                    frames_bgr.append(frame)
                    timestamps_sec.append(round(frame_no / fps, 4))
                frame_no += 1
        finally:
            cap.release()

        tracked = cls.detect_and_track_frames(frames_bgr, timestamps_sec=timestamps_sec, conf=0.35)
        detections: Dict[str, int] = dict(tracked["object_detections"].get("category_detection_counts", {}))
        person_count = tracked["person_detections"].get("total_detections", 0)
        if person_count > 0:
            detections["person"] = person_count

        return {
            "status": tracked["status"],
            "frames_sampled": len(frames_bgr),
            "detected_objects": detections,
            "person_detections": tracked["person_detections"],
            "object_detections": tracked["object_detections"],
            "tracking_method": tracked["tracking_method"],
            "model": "YOLO11n pretrained general object detector",
            "clinical_interpretation": "not_performed"
        }
