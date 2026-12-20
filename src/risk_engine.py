"""Intelligent image-based road risk detection and warning engine (Stage 5).

Uses real YOLO11n detections and persistent ByteTrack IDs to evaluate
pedestrian-vehicle interactions against configurable image-space zones:
- Crossing zone (pedestrians)
- Approach zone (vehicles)
- Danger zone (exact overlap of crossing and approach zones)

Honesty & scope note:
- Operates purely in 2D image coordinates using bounding-box center points.
- Does NOT claim real-world distance estimation or guaranteed collision prediction.
- Applies temporal confirmation across consecutive processed frames and
  persistent tracking-ID deduplication to reduce false or repeated warnings.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import cv2
import numpy as np

from src.config import (
    BADGE_AI,
    BADGE_EXPERIMENTAL,
    BADGE_SIMULATED,
    DEFAULT_APPROACH_ZONE,
    DEFAULT_CROSSING_ZONE,
    RISK_CLEAR_FRAMES,
    RISK_CONFIRM_FRAMES_CAUTION,
    RISK_CONFIRM_FRAMES_HIGH,
    RISK_LEVEL_CAUTION,
    RISK_LEVEL_HIGH,
    RISK_LEVEL_SAFE,
    RISK_SAFE,
)

PEDESTRIAN_CLASSES = ("Person",)
VEHICLE_CLASSES = ("Bicycle", "Car", "Motorcycle", "Bus", "Truck")

RISK_LEVEL_STYLES: Dict[str, Dict[str, str]] = {
    RISK_LEVEL_SAFE: {
        "color": "#16a34a",
        "bg": "rgba(22, 163, 74, 0.14)",
        "border": "rgba(22, 163, 74, 0.45)",
        "bgr": (74, 222, 128),
    },
    RISK_LEVEL_CAUTION: {
        "color": "#d97706",
        "bg": "rgba(217, 119, 6, 0.14)",
        "border": "rgba(217, 119, 6, 0.45)",
        "bgr": (0, 185, 255),
    },
    RISK_LEVEL_HIGH: {
        "color": "#dc2626",
        "bg": "rgba(220, 38, 38, 0.16)",
        "border": "rgba(220, 38, 38, 0.50)",
        "bgr": (60, 60, 240),
    },
}


# ---------------------------------------------------------------------------
# Stage 1 compatibility helpers (preserved untouched for check_stage1.py)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RiskModuleSpec:
    """Metadata describing a planned risk-detection capability."""

    name: str
    source_badge: str
    target_stage: str
    description: str
    honest_note: str


def get_risk_module_specs() -> List[RiskModuleSpec]:
    """List planned risk-detection modules with transparent source labels."""
    return [
        RiskModuleSpec(
            name="Pedestrian Crossing Detection",
            source_badge=BADGE_AI,
            target_stage="Stage 5 (Active)",
            description=(
                "Evaluates when real YOLO-detected pedestrians and vehicles enter "
                "configurable image-space crossing, approach, and danger zones."
            ),
            honest_note="Image-based zone logic only — not real-world distance or collision prediction.",
        ),
        RiskModuleSpec(
            name="Blind-Turn Collision Risk",
            source_badge=BADGE_SIMULATED,
            target_stage="Upcoming Stage",
            description=(
                "Controlled test scenario modeling two vehicles approaching a blind "
                "corner from opposing zones to trigger roadside warnings."
            ),
            honest_note="Always labeled as a controlled simulation — not live multi-camera AI.",
        ),
        RiskModuleSpec(
            name="Pothole & Road Obstacle Detection",
            source_badge=BADGE_AI,
            target_stage="Upcoming Stage",
            description=(
                "Dedicated pothole/obstacle detection pipeline kept separate from the "
                "standard pedestrian & vehicle YOLO model."
            ),
            honest_note=(
                "Standard COCO YOLO weights cannot detect potholes. Only runs when a "
                "separate custom `pothole.pt` model is provided in `data/models/`."
            ),
        ),
        RiskModuleSpec(
            name="High-Beam Glare Detection",
            source_badge=BADGE_EXPERIMENTAL,
            target_stage="Upcoming Stage",
            description=(
                "OpenCV luminance and saturated-region heuristic to flag potential "
                "oncoming headlight glare in night-time clips."
            ),
            honest_note="Experimental image-processing heuristic, not deep-learning AI.",
        ),
    ]


def default_preview_status() -> str:
    """Return the neutral default state used in the Stage 1 UI preview."""
    return RISK_SAFE


# ---------------------------------------------------------------------------
# Stage 5 Image-Based Zone Risk Engine
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class NormalizedZone:
    """Axis-aligned rectangle in normalized [0.0, 1.0] image coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float
    name: str = "Zone"

    def __post_init__(self) -> None:
        nx1 = max(0.0, min(1.0, float(self.x1)))
        ny1 = max(0.0, min(1.0, float(self.y1)))
        nx2 = max(0.0, min(1.0, float(self.x2)))
        ny2 = max(0.0, min(1.0, float(self.y2)))
        if nx2 < nx1:
            nx1, nx2 = nx2, nx1
        if ny2 < ny1:
            ny1, ny2 = ny2, ny1
        # Keep non-degenerate area if caller passes equal bounds.
        if nx2 - nx1 < 0.01:
            nx2 = min(1.0, nx1 + 0.01)
            nx1 = max(0.0, nx2 - 0.01)
        if ny2 - ny1 < 0.01:
            ny2 = min(1.0, ny1 + 0.01)
            ny1 = max(0.0, ny2 - 0.01)
        object.__setattr__(self, "x1", nx1)
        object.__setattr__(self, "y1", ny1)
        object.__setattr__(self, "x2", nx2)
        object.__setattr__(self, "y2", ny2)

    def contains_point(self, nx: float, ny: float) -> bool:
        """Return True if normalized point (nx, ny) lies inside or on the zone."""
        return self.x1 <= nx <= self.x2 and self.y1 <= ny <= self.y2

    def to_pixel_rect(self, frame_width: int, frame_height: int) -> Tuple[int, int, int, int]:
        """Convert normalized zone bounds into clipped pixel coordinates."""
        w = max(1, int(frame_width))
        h = max(1, int(frame_height))
        px1 = max(0, min(w - 1, int(round(self.x1 * w))))
        py1 = max(0, min(h - 1, int(round(self.y1 * h))))
        px2 = max(px1 + 1, min(w - 1, int(round(self.x2 * w)))) if w > 1 else w - 1
        py2 = max(py1 + 1, min(h - 1, int(round(self.y2 * h)))) if h > 1 else h - 1
        return px1, py1, px2, py2

    def intersection(self, other: "NormalizedZone", name: str = "Danger Zone") -> Optional["NormalizedZone"]:
        """Return overlapping zone rectangle, or None if zones do not intersect."""
        ix1 = max(self.x1, other.x1)
        iy1 = max(self.y1, other.y1)
        ix2 = min(self.x2, other.x2)
        iy2 = min(self.y2, other.y2)
        if ix2 - ix1 < 0.01 or iy2 - iy1 < 0.01:
            return None
        return NormalizedZone(ix1, iy1, ix2, iy2, name=name)


@dataclass
class RiskConfig:
    """Configurable image-space road zones and temporal confirmation thresholds."""

    crossing_zone: NormalizedZone = field(
        default_factory=lambda: NormalizedZone(*DEFAULT_CROSSING_ZONE, name="Crossing Zone")
    )
    approach_zone: NormalizedZone = field(
        default_factory=lambda: NormalizedZone(*DEFAULT_APPROACH_ZONE, name="Approach Zone")
    )
    caution_confirm_frames: int = RISK_CONFIRM_FRAMES_CAUTION
    high_risk_confirm_frames: int = RISK_CONFIRM_FRAMES_HIGH
    clear_confirm_frames: int = RISK_CLEAR_FRAMES
    min_detection_confidence: float = 0.25

    @property
    def danger_zone(self) -> Optional[NormalizedZone]:
        """Exact overlapping area shared by crossing and approach zones."""
        return self.crossing_zone.intersection(self.approach_zone, name="Danger Zone")


@dataclass(frozen=True)
class RiskAssessment:
    """Structured risk evaluation output for one processed frame."""

    level: str
    raw_level: str
    reason: str
    pedestrians_in_crossing: int
    vehicles_in_approach: int
    pedestrians_in_danger_zone: int
    vehicles_in_danger_zone: int
    risk_event_count: int
    active_conflict_pairs: Tuple[Tuple[Optional[int], Optional[int]], ...]
    pending_confirmation: bool


def default_risk_assessment() -> RiskAssessment:
    """Neutral initial SAFE assessment before any video frames are processed."""
    return RiskAssessment(
        level=RISK_LEVEL_SAFE,
        raw_level=RISK_LEVEL_SAFE,
        reason="No detected pedestrian-vehicle conflict in monitored zones.",
        pedestrians_in_crossing=0,
        vehicles_in_approach=0,
        pedestrians_in_danger_zone=0,
        vehicles_in_danger_zone=0,
        risk_event_count=0,
        active_conflict_pairs=(),
        pending_confirmation=False,
    )


def _bbox_center_normalized(bbox: Tuple[int, int, int, int], width: int, height: int) -> Tuple[float, float]:
    """Compute normalized center point (nx, ny) of a pixel bounding box."""
    x1, y1, x2, y2 = bbox
    cx = (float(x1) + float(x2)) * 0.5
    cy = (float(y1) + float(y2)) * 0.5
    return cx / float(max(1, width)), cy / float(max(1, height))


def _format_ids(ids: List[Optional[int]], fallback_label: str) -> str:
    real_ids = sorted({int(tid) for tid in ids if tid is not None})
    if real_ids:
        shown = ", ".join(f"#{tid}" for tid in real_ids[:4])
        if len(real_ids) > 4:
            shown += f" (+{len(real_ids) - 4})"
        return shown
    return fallback_label


class RoadRiskEngine:
    """Stateful image-based risk detector with temporal confirmation & ID deduplication."""

    def __init__(self, config: Optional[RiskConfig] = None) -> None:
        self.config: RiskConfig = config or RiskConfig()
        self.current_level: str = RISK_LEVEL_SAFE
        self.last_assessment: RiskAssessment = default_risk_assessment()
        self._caution_streak: int = 0
        self._high_streak: int = 0
        self._non_high_streak: int = 0
        self._clear_streak: int = 0
        self._seen_caution_events: Set[Tuple[str, int]] = set()
        self._seen_high_pairs: Set[Tuple[int, int]] = set()
        self._untracked_caution_active: bool = False
        self._untracked_high_active: bool = False
        self._risk_event_count: int = 0

    def update_config(self, config: RiskConfig) -> None:
        """Apply updated zone/threshold settings without resetting tracking IDs."""
        self.config = config

    def reset(self) -> None:
        """Clear temporal streaks and recorded risk events for a new video session."""
        self.current_level = RISK_LEVEL_SAFE
        self.last_assessment = default_risk_assessment()
        self._caution_streak = 0
        self._high_streak = 0
        self._non_high_streak = 0
        self._clear_streak = 0
        self._seen_caution_events.clear()
        self._seen_high_pairs.clear()
        self._untracked_caution_active = False
        self._untracked_high_active = False
        self._risk_event_count = 0

    def _register_confirmed_events(
        self,
        ped_crossing_ids: List[Optional[int]],
        veh_approach_ids: List[Optional[int]],
        ped_danger_ids: List[Optional[int]],
        veh_danger_ids: List[Optional[int]],
    ) -> None:
        """Count distinct risk events using persistent tracking IDs where available."""
        if self.current_level == RISK_LEVEL_HIGH:
            tracked_pairs_seen = False
            for pid in ped_danger_ids:
                for vid in veh_danger_ids:
                    if pid is not None and vid is not None:
                        tracked_pairs_seen = True
                        pair = (int(pid), int(vid))
                        if pair not in self._seen_high_pairs:
                            self._seen_high_pairs.add(pair)
                            self._risk_event_count += 1
            if not tracked_pairs_seen and ped_danger_ids and veh_danger_ids:
                if not self._untracked_high_active:
                    self._untracked_high_active = True
                    self._risk_event_count += 1
            self._untracked_caution_active = False
            return

        self._untracked_high_active = False

        if self.current_level == RISK_LEVEL_CAUTION:
            added_tracked = False
            for pid in ped_crossing_ids:
                if pid is not None:
                    added_tracked = True
                    key = ("ped", int(pid))
                    if key not in self._seen_caution_events:
                        self._seen_caution_events.add(key)
                        self._risk_event_count += 1
            for vid in veh_approach_ids:
                if vid is not None:
                    added_tracked = True
                    key = ("veh", int(vid))
                    if key not in self._seen_caution_events:
                        self._seen_caution_events.add(key)
                        self._risk_event_count += 1
            if not added_tracked and (ped_crossing_ids or veh_approach_ids):
                if not self._untracked_caution_active:
                    self._untracked_caution_active = True
                    self._risk_event_count += 1
            return

        self._untracked_caution_active = False

    def evaluate(
        self,
        detections: List[dict],
        frame_width: int,
        frame_height: int,
    ) -> RiskAssessment:
        """Evaluate real detections against configured zones with temporal confirmation."""
        if frame_width <= 0 or frame_height <= 0:
            return self.last_assessment

        crossing = self.config.crossing_zone
        approach = self.config.approach_zone
        danger = self.config.danger_zone

        ped_crossing_ids: List[Optional[int]] = []
        veh_approach_ids: List[Optional[int]] = []
        ped_danger_ids: List[Optional[int]] = []
        veh_danger_ids: List[Optional[int]] = []

        min_conf = float(self.config.min_detection_confidence)
        for det in detections or ():
            score = float(det.get("confidence") or 0.0)
            if score < min_conf:
                continue
            bbox = det.get("bbox")
            if not bbox or len(bbox) != 4:
                continue
            cls_name = str(det.get("class_name") or "")
            raw_tid = det.get("track_id")
            tid = int(raw_tid) if raw_tid is not None else None

            nx, ny = _bbox_center_normalized(bbox, frame_width, frame_height)

            if cls_name in PEDESTRIAN_CLASSES:
                if crossing.contains_point(nx, ny):
                    ped_crossing_ids.append(tid)
                if danger is not None and danger.contains_point(nx, ny):
                    ped_danger_ids.append(tid)
            elif cls_name in VEHICLE_CLASSES:
                if approach.contains_point(nx, ny):
                    veh_approach_ids.append(tid)
                if danger is not None and danger.contains_point(nx, ny):
                    veh_danger_ids.append(tid)

        # Determine instantaneous (raw) risk candidate for this single frame.
        conflict_pairs: List[Tuple[Optional[int], Optional[int]]] = []
        if ped_danger_ids and veh_danger_ids:
            raw_level = RISK_LEVEL_HIGH
            for pid in ped_danger_ids:
                for vid in veh_danger_ids:
                    conflict_pairs.append((pid, vid))
        elif ped_crossing_ids or veh_approach_ids:
            raw_level = RISK_LEVEL_CAUTION
        else:
            raw_level = RISK_LEVEL_SAFE

        # Update consecutive streaks for temporal confirmation & flicker reduction.
        if raw_level == RISK_LEVEL_HIGH:
            self._high_streak += 1
            self._non_high_streak = 0
            self._caution_streak += 1
            self._clear_streak = 0
        elif raw_level == RISK_LEVEL_CAUTION:
            self._high_streak = 0
            self._non_high_streak += 1
            self._caution_streak += 1
            self._clear_streak = 0
        else:
            self._high_streak = 0
            self._non_high_streak += 1
            self._caution_streak = 0
            self._clear_streak += 1

        high_req = max(1, int(self.config.high_risk_confirm_frames))
        caution_req = max(1, int(self.config.caution_confirm_frames))
        clear_req = max(1, int(self.config.clear_confirm_frames))

        if self._high_streak >= high_req:
            self.current_level = RISK_LEVEL_HIGH
        elif self.current_level == RISK_LEVEL_HIGH:
            if self._clear_streak >= clear_req:
                self.current_level = RISK_LEVEL_SAFE
            elif self._non_high_streak >= clear_req and raw_level == RISK_LEVEL_CAUTION:
                self.current_level = RISK_LEVEL_CAUTION
        elif self._caution_streak >= caution_req:
            self.current_level = RISK_LEVEL_CAUTION
        elif self.current_level == RISK_LEVEL_CAUTION and self._clear_streak >= clear_req:
            self.current_level = RISK_LEVEL_SAFE

        # Track confirmed risk events deduplicated by persistent track IDs.
        self._register_confirmed_events(
            ped_crossing_ids=ped_crossing_ids,
            veh_approach_ids=veh_approach_ids,
            ped_danger_ids=ped_danger_ids,
            veh_danger_ids=veh_danger_ids,
        )

        # Build honest, specific explanation message.
        pending = False
        if self.current_level == RISK_LEVEL_HIGH:
            ped_label = _format_ids(ped_danger_ids, "untracked pedestrian")
            veh_label = _format_ids(veh_danger_ids, "untracked vehicle")
            if ped_danger_ids and veh_danger_ids:
                reason = (
                    f"Pedestrian ({ped_label}) and vehicle ({veh_label}) are simultaneously "
                    "detected inside the configured danger zone (image-based overlap check)."
                )
            else:
                reason = "Holding HIGH RISK briefly while confirming danger zone has cleared."
        elif self.current_level == RISK_LEVEL_CAUTION:
            if raw_level == RISK_LEVEL_HIGH:
                pending = True
                reason = (
                    f"Potential danger-zone conflict detected — confirming "
                    f"({self._high_streak}/{high_req} frames)."
                )
            elif ped_crossing_ids and veh_approach_ids:
                reason = (
                    f"Pedestrian ({_format_ids(ped_crossing_ids, 'untracked')}) in crossing zone "
                    f"and vehicle ({_format_ids(veh_approach_ids, 'untracked')}) in approach zone."
                )
            elif ped_crossing_ids:
                reason = (
                    f"Pedestrian ({_format_ids(ped_crossing_ids, 'untracked')}) detected "
                    "inside the configured crossing zone."
                )
            elif veh_approach_ids:
                reason = (
                    f"Vehicle ({_format_ids(veh_approach_ids, 'untracked')}) detected "
                    "inside the configured approach zone."
                )
            else:
                reason = "Holding CAUTION briefly while confirming monitored zones are clear."
        else:
            if raw_level != RISK_LEVEL_SAFE:
                pending = True
                needed = high_req if raw_level == RISK_LEVEL_HIGH else caution_req
                streak = self._high_streak if raw_level == RISK_LEVEL_HIGH else self._caution_streak
                reason = (
                    f"Candidate {raw_level} condition observed — awaiting temporal confirmation "
                    f"({streak}/{needed} frames) to avoid false warnings."
                )
            else:
                reason = "No detected pedestrian-vehicle conflict in monitored zones."

        assessment = RiskAssessment(
            level=self.current_level,
            raw_level=raw_level,
            reason=reason,
            pedestrians_in_crossing=len(ped_crossing_ids),
            vehicles_in_approach=len(veh_approach_ids),
            pedestrians_in_danger_zone=len(ped_danger_ids),
            vehicles_in_danger_zone=len(veh_danger_ids),
            risk_event_count=self._risk_event_count,
            active_conflict_pairs=tuple(conflict_pairs),
            pending_confirmation=pending,
        )
        self.last_assessment = assessment
        return assessment


def draw_risk_zones(
    frame_bgr: np.ndarray,
    config: RiskConfig,
    risk_level: str = RISK_LEVEL_SAFE,
    inplace: bool = False,
) -> np.ndarray:
    """Draw configured approach, crossing, and danger zones onto a BGR frame."""
    canvas = frame_bgr if inplace else frame_bgr.copy()
    frame_h, frame_w = canvas.shape[:2]
    if frame_w < 2 or frame_h < 2:
        return canvas

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.42, min(0.65, frame_w / 1700.0))

    # 1. Approach zone (outer vehicle monitoring area)
    ax1, ay1, ax2, ay2 = config.approach_zone.to_pixel_rect(frame_w, frame_h)
    cv2.rectangle(canvas, (ax1, ay1), (ax2, ay2), (0, 195, 255), 2)
    cv2.putText(
        canvas,
        "APPROACH ZONE",
        (ax1 + 8, max(18, ay1 + 18)),
        font,
        font_scale,
        (0, 195, 255),
        1,
        cv2.LINE_AA,
    )

    # 2. Crossing zone (pedestrian monitoring area)
    cx1, cy1, cx2, cy2 = config.crossing_zone.to_pixel_rect(frame_w, frame_h)
    cv2.rectangle(canvas, (cx1, cy1), (cx2, cy2), (255, 210, 0), 2)
    cv2.putText(
        canvas,
        "CROSSING ZONE",
        (cx1 + 8, max(18, cy1 + 18)),
        font,
        font_scale,
        (255, 210, 0),
        1,
        cv2.LINE_AA,
    )

    # 3. Danger zone (overlap of crossing & approach, tinted by confirmed risk level)
    danger = config.danger_zone
    if danger is not None:
        dx1, dy1, dx2, dy2 = danger.to_pixel_rect(frame_w, frame_h)
        tint_bgr = RISK_LEVEL_STYLES.get(risk_level, RISK_LEVEL_STYLES[RISK_LEVEL_SAFE])["bgr"]
        overlay = canvas[dy1:dy2, dx1:dx2]
        if overlay.size > 0:
            fill = np.full_like(overlay, tint_bgr)
            alpha = 0.22 if risk_level == RISK_LEVEL_HIGH else (0.14 if risk_level == RISK_LEVEL_CAUTION else 0.08)
            cv2.addWeighted(fill, alpha, overlay, 1.0 - alpha, 0.0, dst=overlay)
        cv2.rectangle(canvas, (dx1, dy1), (dx2, dy2), tint_bgr, 2)
        cv2.putText(
            canvas,
            f"DANGER ZONE [{risk_level}]",
            (dx1 + 8, max(18, dy2 - 10)),
            font,
            font_scale,
            tint_bgr,
            2 if risk_level == RISK_LEVEL_HIGH else 1,
            cv2.LINE_AA,
        )

    return canvas
