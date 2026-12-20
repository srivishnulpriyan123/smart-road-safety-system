"""YOLO11n detection + ByteTrack multi-object tracking module (Stages 3 & 4).

Uses Ultralytics YOLO with the lightweight pretrained `yolo11n.pt` weights
stored inside `data/models/` and ByteTrack (`bytetrack.yaml`) for tracking.
The model is loaded once and reused across frames.

Scope notes:
- Supports only these 6 COCO classes: Person, Bicycle, Car, Motorcycle, Bus, Truck.
- Pothole detection is kept SEPARATE because standard COCO YOLO weights do NOT
  include a `pothole` class (not implemented yet).
- No fake or simulated detections or tracking IDs are ever generated.
"""

from dataclasses import dataclass, field
from pathlib import Path
import threading
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Protocol, Set, Tuple

import cv2
import numpy as np

from src.config import (
    BYTETRACK_CONFIG,
    CLASS_COLORS_BGR,
    POTHOLE_MODEL_PATH,
    PRIMARY_MODEL_PATH,
    PRIMARY_YOLO_MODEL,
    TARGET_TRAFFIC_CLASS_IDS,
    YOLO_CONFIDENCE_THRESHOLD,
    ensure_directories,
)

SUPPORTED_CLASS_LABELS: Dict[str, str] = {
    "person": "Person",
    "bicycle": "Bicycle",
    "car": "Car",
    "motorcycle": "Motorcycle",
    "bus": "Bus",
    "truck": "Truck",
}

SUPPORTED_DISPLAY_CLASSES: Tuple[str, ...] = tuple(SUPPORTED_CLASS_LABELS.values())

DEFAULT_BOX_COLOR_BGR: Tuple[int, int, int] = (56, 189, 248)


class DetectionError(Exception):
    """Raised when the YOLO model cannot be downloaded, loaded, or run."""


class TrackingError(DetectionError):
    """Raised when ByteTrack tracking fails during frame processing."""


@dataclass(frozen=True)
class ModelAvailability:
    """Reports honest availability of planned AI weight files."""

    primary_model_name: str
    primary_model_active: bool
    pothole_model_present: bool
    pothole_model_active: bool


class FrameDetector(Protocol):
    """Interface that future YOLO pedestrian/vehicle detectors will implement."""

    def detect(self, frame_bgr: Any) -> List[dict]:
        """Run detection on one OpenCV BGR frame and return structured results."""


class TrafficDetectorPlaceholder:
    """No-op detector stub kept ready for plug-in YOLO integration."""

    model_name: str = PRIMARY_YOLO_MODEL
    is_active: bool = False

    def detect(self, frame_bgr: Any) -> List[dict]:
        """Return an empty list until YOLO inference is implemented."""
        return []


class IsolatedByteTracker:
    """Per-session / per-job ByteTrack tracker isolated from all other users.

    Each instance owns:
    - Its own Ultralytics `BYTETracker` object (Kalman filter, tracked/lost/removed stracks, frame_id).
    - Its own session-local track ID map (`raw_id -> 1, 2, 3, ...`).

    Critically, `reset()` NEVER calls `BaseTrack.reset_id()` so resetting Session A
    never collides with or resets Session B's active tracks.
    """

    def __init__(self, tracker_config: str = BYTETRACK_CONFIG) -> None:
        self.tracker_config = tracker_config
        self._lock = threading.Lock()
        self._tracker: Any = None
        self._args: Any = None
        self._id_map: Dict[int, int] = {}
        self._local_counter: int = 0

    def _ensure_tracker(self) -> Any:
        if self._tracker is not None:
            return self._tracker
        try:
            from ultralytics.trackers.byte_tracker import BYTETracker
            from ultralytics.utils import YAML
            from ultralytics.utils.checks import check_yaml

            cfg_path = check_yaml(self.tracker_config)
            cfg_dict = YAML.load(cfg_path)
            self._args = SimpleNamespace(**cfg_dict)
            self._tracker = BYTETracker(args=self._args)
        except Exception as exc:
            raise TrackingError(
                f"Failed to initialize isolated ByteTrack tracker ('{self.tracker_config}'): {exc}"
            ) from exc
        return self._tracker

    def reset(self) -> None:
        """Reset only this session's tracker state and local ID counter."""
        with self._lock:
            if self._tracker is not None:
                self._tracker.tracked_stracks = []
                self._tracker.lost_stracks = []
                self._tracker.removed_stracks = []
                self._tracker.frame_id = 0
                if hasattr(self._tracker, "get_kalmanfilter"):
                    self._tracker.kalman_filter = self._tracker.get_kalmanfilter()
            self._id_map.clear()
            self._local_counter = 0

    def close(self) -> None:
        """Release references held by this session tracker."""
        with self._lock:
            self._tracker = None
            self._id_map.clear()
            self._local_counter = 0

    def _remap_id(self, raw_id: int) -> int:
        local = self._id_map.get(raw_id)
        if local is None:
            self._local_counter += 1
            local = self._local_counter
            self._id_map[raw_id] = local
        return local

    def update(
        self,
        boxes_np: Any,
        frame_bgr: np.ndarray,
        names_map: Dict[int, str],
        frame_w: int,
        frame_h: int,
        source_label: str = "AI Detection + ByteTrack",
    ) -> List[dict]:
        """Update this session's ByteTrack state from raw YOLO detections."""
        with self._lock:
            tracker = self._ensure_tracker()
            if boxes_np is None or len(boxes_np) == 0:
                # Advance tracker age cleanly with an empty Boxes object when supported.
                try:
                    empty_cls = type(boxes_np) if boxes_np is not None else None
                    if empty_cls is not None:
                        tracker.update(boxes_np, img=frame_bgr)
                except Exception:
                    pass
                return []

            tracks = tracker.update(boxes_np, img=frame_bgr)
            if tracks is None or len(tracks) == 0:
                return []

            detections: List[dict] = []
            for row in tracks:
                x1_f, y1_f, x2_f, y2_f, raw_tid_f, score_f, cls_id_f = row[:7]
                cls_id = int(round(float(cls_id_f)))
                raw_name = str(names_map.get(cls_id, "")).strip().lower()
                display_name = SUPPORTED_CLASS_LABELS.get(raw_name)
                if display_name is None:
                    continue

                x1 = max(0, min(frame_w - 1, int(round(float(x1_f)))))
                y1 = max(0, min(frame_h - 1, int(round(float(y1_f)))))
                x2 = max(0, min(frame_w - 1, int(round(float(x2_f)))))
                y2 = max(0, min(frame_h - 1, int(round(float(y2_f)))))
                if x2 <= x1 or y2 <= y1:
                    continue

                local_tid = self._remap_id(int(round(float(raw_tid_f))))
                detections.append(
                    {
                        "class_id": cls_id,
                        "class_name": display_name,
                        "raw_class": raw_name,
                        "confidence": float(score_f),
                        "bbox": (x1, y1, x2, y2),
                        "track_id": local_tid,
                        "source": source_label,
                    }
                )
            return detections


class YOLOTrafficDetector:
    """Thread-safe reusable Ultralytics YOLO detector for supported road traffic classes.

    For multi-user / concurrent video processing, share one `YOLOTrafficDetector`
    instance for read-only weights while creating one `IsolatedByteTracker` per
    user session or video job via `create_session_tracker()`.
    """

    def __init__(
        self,
        model_path: Path = PRIMARY_MODEL_PATH,
        conf_threshold: float = YOLO_CONFIDENCE_THRESHOLD,
        device: str = "cpu",
        tracker_config: str = BYTETRACK_CONFIG,
    ) -> None:
        self.model_path = Path(model_path)
        self.model_name = self.model_path.name
        self.conf_threshold = float(conf_threshold)
        self.device = device
        self.tracker_config = tracker_config
        self.model: Any = None
        self.load_error: Optional[str] = None
        self.tracker_initialized: bool = False
        self._infer_lock = threading.RLock()

    def create_session_tracker(self) -> IsolatedByteTracker:
        """Create an independent ByteTrack tracker for one user/video session."""
        return IsolatedByteTracker(tracker_config=self.tracker_config)

    @property
    def is_loaded(self) -> bool:
        """Return True once the YOLO weights are loaded in memory."""
        return self.model is not None

    def load_model(self, allow_download: bool = True) -> None:
        """Load YOLO weights from `data/models/`, downloading once if allowed."""
        with self._infer_lock:
            if self.model is not None:
                return

            ensure_directories()
            if not allow_download and not self.model_path.is_file():
                message = (
                    f"Model weights not found at '{self.model_path}'. "
                    "Enable download or place yolo11n.pt inside data/models/."
                )
                self.load_error = message
                raise DetectionError(message)

            try:
                from ultralytics import YOLO
            except ImportError as exc:
                message = (
                    "Ultralytics is not installed in the active environment. "
                    "Install dependencies with: pip install -r requirements.txt"
                )
                self.load_error = message
                raise DetectionError(message) from exc

            try:
                loaded = YOLO(str(self.model_path))
                self.model = loaded
                self.load_error = None
            except MemoryError as exc:
                message = (
                    f"Insufficient memory to load YOLO model '{self.model_name}'. "
                    "Running in video-preview mode without AI inference."
                )
                self.load_error = message
                raise DetectionError(message) from exc
            except Exception as exc:
                message = (
                    f"Failed to load YOLO model '{self.model_name}' from '{self.model_path}'. "
                    f"Details: {exc}"
                )
                self.load_error = message
                raise DetectionError(message) from exc

    def _parse_boxes(
        self,
        results: Any,
        frame_w: int,
        frame_h: int,
        source_label: str,
        include_track_ids: bool = False,
    ) -> List[dict]:
        """Extract validated detections (and optional real ByteTrack IDs) from YOLO output."""
        if not results:
            return []

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return []

        names_map = results[0].names or getattr(self.model, "names", {})
        detections: List[dict] = []

        xyxy_list = boxes.xyxy.cpu().tolist()
        cls_list = boxes.cls.cpu().tolist()
        conf_list = boxes.conf.cpu().tolist()

        ids_list: Optional[List[float]] = None
        if include_track_ids and getattr(boxes, "id", None) is not None:
            ids_list = boxes.id.cpu().tolist()

        for idx, (coords, raw_cls_id, score) in enumerate(zip(xyxy_list, cls_list, conf_list)):
            cls_id = int(raw_cls_id)
            raw_name = str(names_map.get(cls_id, "")).strip().lower()
            display_name = SUPPORTED_CLASS_LABELS.get(raw_name)
            if display_name is None:
                continue

            x1 = max(0, min(frame_w - 1, int(round(coords[0]))))
            y1 = max(0, min(frame_h - 1, int(round(coords[1]))))
            x2 = max(0, min(frame_w - 1, int(round(coords[2]))))
            y2 = max(0, min(frame_h - 1, int(round(coords[3]))))
            if x2 <= x1 or y2 <= y1:
                continue

            entry: Dict[str, Any] = {
                "class_id": cls_id,
                "class_name": display_name,
                "raw_class": raw_name,
                "confidence": float(score),
                "bbox": (x1, y1, x2, y2),
                "source": source_label,
            }
            if include_track_ids:
                # Never fabricate a tracking ID when ByteTrack did not assign one.
                entry["track_id"] = (
                    int(ids_list[idx])
                    if ids_list is not None and idx < len(ids_list)
                    else None
                )
            detections.append(entry)

        return detections

    def detect(
        self,
        frame_bgr: np.ndarray,
        conf_threshold: Optional[float] = None,
    ) -> List[dict]:
        """Run YOLO inference on one OpenCV BGR frame and return structured detections."""
        if self.model is None:
            raise DetectionError("YOLO model is not loaded yet.")
        if frame_bgr is None or frame_bgr.size == 0:
            return []

        conf = float(self.conf_threshold if conf_threshold is None else conf_threshold)
        frame_h, frame_w = frame_bgr.shape[:2]

        try:
            with self._infer_lock:
                results = self.model.predict(
                    source=frame_bgr,
                    classes=list(TARGET_TRAFFIC_CLASS_IDS),
                    conf=conf,
                    device=self.device,
                    verbose=False,
                )
        except Exception as exc:
            raise DetectionError(f"YOLO inference failed on frame: {exc}") from exc

        return self._parse_boxes(
            results=results,
            frame_w=frame_w,
            frame_h=frame_h,
            source_label="AI Detection",
            include_track_ids=False,
        )

    def track_with_session(
        self,
        frame_bgr: np.ndarray,
        session_tracker: IsolatedByteTracker,
        conf_threshold: Optional[float] = None,
    ) -> List[dict]:
        """Thread-safe shared YOLO inference + isolated per-session ByteTrack update.

        Only the forward pass holds `self._infer_lock`; ByteTrack association runs
        inside the caller's own `IsolatedByteTracker` instance so concurrent users
        never contaminate or reset each other's tracking IDs.
        """
        if self.model is None:
            raise TrackingError("YOLO model is not loaded yet.")
        if frame_bgr is None or frame_bgr.size == 0:
            return []

        conf = float(self.conf_threshold if conf_threshold is None else conf_threshold)
        frame_h, frame_w = frame_bgr.shape[:2]

        try:
            with self._infer_lock:
                results = self.model.predict(
                    source=frame_bgr,
                    classes=list(TARGET_TRAFFIC_CLASS_IDS),
                    conf=conf,
                    device=self.device,
                    verbose=False,
                )
                if not results or results[0].boxes is None:
                    return []
                names_map = dict(results[0].names or getattr(self.model, "names", {}))
                boxes_np = results[0].boxes.cpu().numpy()
        except Exception as exc:
            raise TrackingError(f"YOLO inference failed during session tracking: {exc}") from exc

        try:
            return session_tracker.update(
                boxes_np=boxes_np,
                frame_bgr=frame_bgr,
                names_map=names_map,
                frame_w=frame_w,
                frame_h=frame_h,
                source_label="AI Detection + ByteTrack",
            )
        except TrackingError:
            raise
        except Exception as exc:
            raise TrackingError(
                f"Isolated ByteTrack update failed ('{session_tracker.tracker_config}'): {exc}"
            ) from exc

    def reset_tracker(self) -> None:
        """Reset ByteTrack internal state and track IDs without reloading the YOLO model."""
        with self._infer_lock:
            if self.model is not None:
                predictor = getattr(self.model, "predictor", None)
                trackers = getattr(predictor, "trackers", None) if predictor is not None else None
                if trackers:
                    for tracker in trackers:
                        if hasattr(tracker, "reset"):
                            tracker.reset()
            self.tracker_initialized = False

    def track(
        self,
        frame_bgr: np.ndarray,
        conf_threshold: Optional[float] = None,
        persist: bool = True,
    ) -> List[dict]:
        """Run YOLO11n + ByteTrack on one BGR frame, preserving track IDs across frames."""
        if self.model is None:
            raise TrackingError("YOLO model is not loaded yet.")
        if frame_bgr is None or frame_bgr.size == 0:
            return []

        conf = float(self.conf_threshold if conf_threshold is None else conf_threshold)
        frame_h, frame_w = frame_bgr.shape[:2]

        try:
            with self._infer_lock:
                results = self.model.track(
                    source=frame_bgr,
                    classes=list(TARGET_TRAFFIC_CLASS_IDS),
                    conf=conf,
                    device=self.device,
                    tracker=self.tracker_config,
                    persist=persist,
                    verbose=False,
                )
                self.tracker_initialized = True
        except Exception as exc:
            raise TrackingError(
                f"ByteTrack tracking failed on frame (config='{self.tracker_config}'): {exc}"
            ) from exc

        return self._parse_boxes(
            results=results,
            frame_w=frame_w,
            frame_h=frame_h,
            source_label="AI Detection + ByteTrack",
            include_track_ids=True,
        )


def annotate_detections(
    frame_bgr: np.ndarray,
    detections: List[dict],
    inplace: bool = False,
    show_track_ids: bool = True,
) -> np.ndarray:
    """Draw bounding boxes, class names, optional tracking IDs, and confidence scores."""
    canvas = frame_bgr if inplace else frame_bgr.copy()
    if not detections:
        return canvas

    frame_h, frame_w = canvas.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.45, min(0.75, frame_w / 1400.0))
    thickness = max(1, min(3, int(round(frame_w / 480.0))))

    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        raw_class = str(det.get("raw_class", "")).lower()
        class_name = str(det.get("class_name", raw_class.title() or "Object"))
        confidence = float(det.get("confidence", 0.0))
        track_id = det.get("track_id")

        color = CLASS_COLORS_BGR.get(raw_class, DEFAULT_BOX_COLOR_BGR)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)

        if show_track_ids and track_id is not None:
            label = f"{class_name} #{int(track_id)} {confidence * 100:.0f}%"
        else:
            label = f"{class_name} {confidence * 100:.0f}%"

        (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, 1)
        pad = 4
        label_top = y1 - text_h - baseline - pad * 2
        if label_top < 0:
            label_top = min(frame_h - text_h - baseline - pad * 2, y1)
        label_bottom = label_top + text_h + baseline + pad * 2
        label_right = min(frame_w - 1, x1 + text_w + pad * 2)

        cv2.rectangle(canvas, (x1, max(0, label_top)), (label_right, max(0, label_bottom)), color, -1)
        cv2.putText(
            canvas,
            label,
            (x1 + pad, max(text_h + pad, label_bottom - baseline - pad)),
            font,
            font_scale,
            (15, 23, 42),
            1,
            cv2.LINE_AA,
        )

    return canvas


def summarize_detections(detections: List[dict]) -> Tuple[Dict[str, int], int]:
    """Count detections per supported class and return (counts_by_class, total)."""
    counts: Dict[str, int] = {label: 0 for label in SUPPORTED_DISPLAY_CLASSES}
    for det in detections:
        label = det.get("class_name")
        if label in counts:
            counts[label] += 1
    return counts, sum(counts.values())


@dataclass
class TrackSessionStats:
    """Separates raw detection events, active tracked objects, and unique track IDs.

    Every unique ByteTrack ID is assigned to exactly ONE canonical class via
    majority vote across frames (tie-broken by cumulative confidence, then
    first-observed class). This prevents YOLO class flicker (e.g., Car <-> Truck)
    from double-counting the same track ID across multiple classes, guaranteeing:
        sum(unique_counts_by_class().values()) == unique_track_count
    """

    frames_processed: int = 0
    raw_detection_events: int = 0
    current_tracked_objects: int = 0
    current_tracked_by_class: Dict[str, int] = field(
        default_factory=lambda: {label: 0 for label in SUPPORTED_DISPLAY_CLASSES}
    )
    unique_track_ids: Set[int] = field(default_factory=set)
    unique_ids_by_class: Dict[str, Set[int]] = field(
        default_factory=lambda: {label: set() for label in SUPPORTED_DISPLAY_CLASSES}
    )
    track_class_votes: Dict[int, Dict[str, int]] = field(default_factory=dict)
    track_class_conf: Dict[int, Dict[str, float]] = field(default_factory=dict)
    track_first_class: Dict[int, str] = field(default_factory=dict)
    track_canonical_class: Dict[int, str] = field(default_factory=dict)

    def reset(self) -> None:
        """Clear all accumulated metrics before starting a new video session."""
        self.frames_processed = 0
        self.raw_detection_events = 0
        self.current_tracked_objects = 0
        self.current_tracked_by_class = {label: 0 for label in SUPPORTED_DISPLAY_CLASSES}
        self.unique_track_ids.clear()
        self.unique_ids_by_class = {label: set() for label in SUPPORTED_DISPLAY_CLASSES}
        self.track_class_votes.clear()
        self.track_class_conf.clear()
        self.track_first_class.clear()
        self.track_canonical_class.clear()

    @property
    def unique_track_count(self) -> int:
        """Number of unique ByteTrack IDs observed during this video session."""
        return len(self.unique_track_ids)

    @property
    def reclassified_track_count(self) -> int:
        """Count of track IDs that received more than one class label across frames."""
        return sum(1 for votes in self.track_class_votes.values() if len(votes) > 1)

    def canonical_class_for(self, track_id: int) -> Optional[str]:
        """Return the single canonical class assigned to a tracked ID, if observed."""
        return self.track_canonical_class.get(int(track_id))

    def _assign_canonical_class(self, track_id: int) -> str:
        """Pick one consistent class for `track_id` and keep class sets disjoint."""
        votes = self.track_class_votes[track_id]
        confs = self.track_class_conf[track_id]
        first_label = self.track_first_class[track_id]

        chosen = max(
            votes.keys(),
            key=lambda cls_name: (
                votes[cls_name],
                confs.get(cls_name, 0.0),
                1 if cls_name == first_label else 0,
            ),
        )

        previous = self.track_canonical_class.get(track_id)
        if previous is not None and previous != chosen:
            self.unique_ids_by_class[previous].discard(track_id)

        self.track_canonical_class[track_id] = chosen
        self.unique_ids_by_class[chosen].add(track_id)
        return chosen

    def unique_counts_by_class(self) -> Dict[str, int]:
        """Return unique track ID counts grouped by each ID's single canonical class."""
        return {
            label: len(self.unique_ids_by_class.get(label, set()))
            for label in SUPPORTED_DISPLAY_CLASSES
        }

    def update(self, detections: List[dict]) -> Dict[str, Any]:
        """Update session counters from one processed frame's tracked detections."""
        self.frames_processed += 1
        self.raw_detection_events += len(detections)

        current_counts: Dict[str, int] = {label: 0 for label in SUPPORTED_DISPLAY_CLASSES}
        tracked_now = 0
        for det in detections:
            label = det.get("class_name")
            track_id = det.get("track_id")
            if track_id is not None and label in current_counts:
                tid = int(track_id)
                conf = float(det.get("confidence") or 0.0)
                tracked_now += 1
                current_counts[label] += 1

                self.unique_track_ids.add(tid)
                if tid not in self.track_first_class:
                    self.track_first_class[tid] = label
                    self.track_class_votes[tid] = {}
                    self.track_class_conf[tid] = {}

                self.track_class_votes[tid][label] = self.track_class_votes[tid].get(label, 0) + 1
                self.track_class_conf[tid][label] = self.track_class_conf[tid].get(label, 0.0) + conf
                self._assign_canonical_class(tid)

        self.current_tracked_objects = tracked_now
        self.current_tracked_by_class = current_counts

        return {
            "frames_processed": self.frames_processed,
            "raw_detection_events": self.raw_detection_events,
            "current_tracked_objects": self.current_tracked_objects,
            "current_tracked_by_class": dict(self.current_tracked_by_class),
            "unique_track_count": self.unique_track_count,
            "unique_by_class": self.unique_counts_by_class(),
            "reclassified_track_count": self.reclassified_track_count,
        }


def get_model_availability(primary_loaded: bool = False) -> ModelAvailability:
    """Inspect local model status without triggering a download or load."""
    return ModelAvailability(
        primary_model_name=PRIMARY_YOLO_MODEL,
        primary_model_active=bool(primary_loaded),
        pothole_model_present=POTHOLE_MODEL_PATH.exists(),
        pothole_model_active=False,  # Separate pothole model not implemented yet
    )


def get_planned_supported_sources() -> List[str]:
    """Return video sources supported now and planned for later stages."""
    return [
        "Uploaded Video (.mp4 / .avi / .mov) — Active (OpenCV + YOLO11n + ByteTrack)",
        "Laptop Webcam (local camera index) — Upcoming Stage",
        "Android IP Camera (Wi-Fi MJPEG/RTSP URL) — Upcoming Stage",
    ]
