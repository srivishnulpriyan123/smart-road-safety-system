"""Stage 4 verification script for ByteTrack multi-object tracking.

Run from project root:
    python tests/check_stage4.py

Notes:
- Runs fully offline once `data/models/yolo11n.pt` and `lap` are installed.
- Never generates fake tracking IDs in production code.
"""

from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import BYTETRACK_CONFIG, PRIMARY_MODEL_PATH  # noqa: E402
from src.detector import (  # noqa: E402
    SUPPORTED_DISPLAY_CLASSES,
    TrackSessionStats,
    TrackingError,
    YOLOTrafficDetector,
    annotate_detections,
    get_model_availability,
)
from src.video_processor import iter_video_frames, process_frame  # noqa: E402


class _SyntheticBoxes:
    """Minimal Ultralytics-compatible Boxes adapter for deterministic ByteTrack tests."""

    def __init__(self, xywh: np.ndarray, conf: np.ndarray, cls: np.ndarray) -> None:
        self.xywh = xywh
        self.conf = conf
        self.cls = cls

    def __len__(self) -> int:
        return len(self.conf)

    def __getitem__(self, mask):
        return _SyntheticBoxes(self.xywh[mask], self.conf[mask], self.cls[mask])


def _create_blank_video(path: Path, width: int = 320, height: int = 240, fps: int = 10, frames: int = 6) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    assert writer.isOpened(), "Failed to create blank test video."
    try:
        blank = np.zeros((height, width, 3), dtype=np.uint8)
        for _ in range(frames):
            writer.write(blank)
    finally:
        writer.release()


def _test_bytetrack_persistence_and_reset() -> None:
    """Verify real Ultralytics BYTETracker + lap assigns, persists, and resets track IDs."""
    import lap  # noqa: F401
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.utils import YAML
    from ultralytics.utils.checks import check_yaml

    cfg_path = check_yaml(BYTETRACK_CONFIG)
    cfg = YAML.load(cfg_path)
    args = SimpleNamespace(**cfg)

    tracker = BYTETracker(args=args)
    tracker.reset()

    # Track one moving car box across 3 consecutive frames
    frame_boxes = [
        _SyntheticBoxes(
            xywh=np.array([[100.0, 120.0, 60.0, 40.0]], dtype=np.float32),
            conf=np.array([0.92], dtype=np.float32),
            cls=np.array([2.0], dtype=np.float32),  # car
        ),
        _SyntheticBoxes(
            xywh=np.array([[106.0, 120.0, 60.0, 40.0]], dtype=np.float32),
            conf=np.array([0.91], dtype=np.float32),
            cls=np.array([2.0], dtype=np.float32),
        ),
        _SyntheticBoxes(
            xywh=np.array([[112.0, 120.0, 60.0, 40.0]], dtype=np.float32),
            conf=np.array([0.90], dtype=np.float32),
            cls=np.array([2.0], dtype=np.float32),
        ),
    ]

    assigned_ids = []
    for dets in frame_boxes:
        tracks = tracker.update(dets)
        assert len(tracks) == 1, f"Expected 1 active track, got {len(tracks)}"
        # Ultralytics BYTETracker output row format: [x1, y1, x2, y2, track_id, score, cls, idx]
        track_id = int(tracks[0][4])
        assigned_ids.append(track_id)

    assert len(set(assigned_ids)) == 1, (
        f"Expected track ID to persist across consecutive frames, got {assigned_ids}"
    )

    # Confirm reset clears internal tracks and resets track ID counter for a new video
    tracker.reset()
    assert len(tracker.tracked_stracks) == 0
    assert len(tracker.lost_stracks) == 0
    assert tracker.frame_id == 0

    new_video_tracks = tracker.update(frame_boxes[0])
    assert len(new_video_tracks) == 1
    assert int(new_video_tracks[0][4]) == 1, (
        f"Expected track ID to restart at 1 after reset(), got {int(new_video_tracks[0][4])}"
    )


def main() -> None:
    # 1. Calling track() before model load raises TrackingError cleanly
    unloaded = YOLOTrafficDetector(model_path=PRIMARY_MODEL_PATH)
    try:
        unloaded.track(np.zeros((100, 100, 3), dtype=np.uint8))
        raise AssertionError("Expected TrackingError when tracking before load_model().")
    except TrackingError:
        pass

    # 2. Verify model file exists offline
    if not PRIMARY_MODEL_PATH.is_file():
        print(
            f"FAILED (model download required): '{PRIMARY_MODEL_PATH}' was not found.\n"
            "Download yolo11n.pt into data/models/ before running Stage 4 checks."
        )
        sys.exit(1)

    # 3. Verify real BYTETracker persistence & reset via lap linear assignment
    _test_bytetrack_persistence_and_reset()

    # 4. Initialize detector + tracker offline and confirm model reuse
    detector = YOLOTrafficDetector(model_path=PRIMARY_MODEL_PATH)
    assert detector.tracker_config == "bytetrack.yaml"
    detector.load_model(allow_download=False)
    model_ref = detector.model

    blank_bgr = np.zeros((240, 320, 3), dtype=np.uint8)
    empty_tracks = detector.track(blank_bgr, persist=True)
    assert isinstance(empty_tracks, list) and len(empty_tracks) == 0
    assert detector.tracker_initialized is True
    assert detector.model is model_ref, "YOLO model must not be reloaded during tracking."

    # Reset tracker for new video without reloading YOLO model
    detector.reset_tracker()
    assert detector.tracker_initialized is False
    assert detector.model is model_ref, "reset_tracker() must reuse the cached model."

    availability = get_model_availability(primary_loaded=detector.is_loaded)
    assert availability.primary_model_active is True
    assert availability.pothole_model_active is False

    # 5. Verify TrackSessionStats separates raw detections, tracked objects & unique IDs
    stats = TrackSessionStats()
    frame1 = [
        {
            "class_id": 2,
            "class_name": "Car",
            "raw_class": "car",
            "confidence": 0.90,
            "bbox": (20, 30, 120, 110),
            "track_id": 1,
            "source": "AI Detection + ByteTrack",
        },
        {
            # Raw detection without a tracker ID must NOT get a fake ID
            "class_id": 0,
            "class_name": "Person",
            "raw_class": "person",
            "confidence": 0.42,
            "bbox": (150, 60, 190, 180),
            "track_id": None,
            "source": "AI Detection + ByteTrack",
        },
    ]
    snap1 = stats.update(frame1)
    assert snap1["frames_processed"] == 1
    assert snap1["raw_detection_events"] == 2
    assert snap1["current_tracked_objects"] == 1
    assert snap1["unique_track_count"] == 1
    assert snap1["current_tracked_by_class"]["Car"] == 1
    assert snap1["current_tracked_by_class"]["Person"] == 0

    frame2 = [
        {**frame1[0], "bbox": (26, 30, 126, 110)},  # Same Car ID #1
        {
            "class_id": 3,
            "class_name": "Motorcycle",
            "raw_class": "motorcycle",
            "confidence": 0.85,
            "bbox": (200, 100, 270, 190),
            "track_id": 2,
            "source": "AI Detection + ByteTrack",
        },
    ]
    snap2 = stats.update(frame2)
    assert snap2["frames_processed"] == 2
    assert snap2["raw_detection_events"] == 4
    assert snap2["current_tracked_objects"] == 2
    assert snap2["unique_track_count"] == 2
    assert snap2["unique_by_class"]["Car"] == 1
    assert snap2["unique_by_class"]["Motorcycle"] == 1
    assert tuple(snap2["unique_by_class"].keys()) == SUPPORTED_DISPLAY_CLASSES

    stats.reset()
    assert stats.frames_processed == 0
    assert stats.raw_detection_events == 0
    assert stats.unique_track_count == 0
    assert stats.reclassified_track_count == 0
    assert all(len(ids) == 0 for ids in stats.unique_ids_by_class.values())

    # 5b. Regression test: highway Car <-> Truck class flicker must NOT double-count IDs
    mixed_frames = [
        [
            {"class_id": 2, "class_name": "Car", "raw_class": "car", "confidence": 0.90, "bbox": (10, 10, 60, 60), "track_id": 10},
            {"class_id": 7, "class_name": "Truck", "raw_class": "truck", "confidence": 0.52, "bbox": (70, 10, 140, 80), "track_id": 11},
            {"class_id": 7, "class_name": "Truck", "raw_class": "truck", "confidence": 0.88, "bbox": (150, 10, 230, 90), "track_id": 12},
            {"class_id": 0, "class_name": "Person", "raw_class": "person", "confidence": 0.76, "bbox": (240, 20, 270, 100), "track_id": 13},
            {"class_id": 3, "class_name": "Motorcycle", "raw_class": "motorcycle", "confidence": 0.81, "bbox": (280, 30, 310, 90), "track_id": 14},
            # Unassigned raw box must NOT become a unique vehicle
            {"class_id": 2, "class_name": "Car", "raw_class": "car", "confidence": 0.35, "bbox": (0, 0, 20, 20), "track_id": None},
        ],
        [
            # ID 10 flips briefly Car -> Truck; ID 11 flips Truck -> Car with higher confidence
            {"class_id": 7, "class_name": "Truck", "raw_class": "truck", "confidence": 0.55, "bbox": (12, 10, 62, 60), "track_id": 10},
            {"class_id": 2, "class_name": "Car", "raw_class": "car", "confidence": 0.88, "bbox": (72, 10, 142, 80), "track_id": 11},
            {"class_id": 7, "class_name": "Truck", "raw_class": "truck", "confidence": 0.89, "bbox": (152, 10, 232, 90), "track_id": 12},
        ],
        [
            {"class_id": 2, "class_name": "Car", "raw_class": "car", "confidence": 0.91, "bbox": (14, 10, 64, 60), "track_id": 10},
        ],
        [
            {"class_id": 2, "class_name": "Car", "raw_class": "car", "confidence": 0.89, "bbox": (16, 10, 66, 60), "track_id": 10},
        ],
    ]

    for frame_dets in mixed_frames:
        snap = stats.update(frame_dets)
        assert sum(snap["unique_by_class"].values()) == snap["unique_track_count"], (
            f"Discrepancy: class sum {sum(snap['unique_by_class'].values())} != unique {snap['unique_track_count']}"
        )
        # Ensure per-class ID sets remain strictly disjoint after every frame
        seen_across_classes = set()
        for cls_name, ids in stats.unique_ids_by_class.items():
            assert seen_across_classes.isdisjoint(ids), f"Duplicate track ID found in {cls_name}"
            seen_across_classes.update(ids)
        assert seen_across_classes == stats.unique_track_ids

    assert stats.frames_processed == 4
    assert stats.raw_detection_events == 11  # includes track_id=None raw box
    assert stats.unique_track_count == 5  # IDs 10..14 only (NOT 11, NOT 7)
    assert stats.reclassified_track_count == 2  # IDs 10 and 11
    assert stats.canonical_class_for(10) == "Car"
    assert stats.canonical_class_for(11) == "Car"  # tie broken by higher cumulative confidence
    assert stats.canonical_class_for(12) == "Truck"
    assert stats.canonical_class_for(13) == "Person"
    assert stats.canonical_class_for(14) == "Motorcycle"
    final_counts = stats.unique_counts_by_class()
    assert final_counts["Car"] == 2
    assert final_counts["Truck"] == 1
    assert final_counts["Person"] == 1
    assert final_counts["Motorcycle"] == 1
    assert final_counts["Bicycle"] == 0
    assert final_counts["Bus"] == 0
    assert sum(final_counts.values()) == stats.unique_track_count

    # 6. Verify tracking annotation toggle (show_track_ids True vs False) & empty frame
    unchanged = annotate_detections(blank_bgr, [], show_track_ids=True)
    assert np.array_equal(unchanged, blank_bgr)

    with_ids = annotate_detections(blank_bgr, [frame1[0]], show_track_ids=True)
    without_ids = annotate_detections(blank_bgr, [frame1[0]], show_track_ids=False)
    assert not np.array_equal(with_ids, blank_bgr), "Bounding box + ID not drawn."
    assert not np.array_equal(without_ids, blank_bgr), "Bounding box without ID not drawn."
    assert not np.array_equal(with_ids, without_ids), "show_track_ids toggle had no visual effect."

    # 7. Verify video_processor integration with blank video & tracking mode label
    with tempfile.TemporaryDirectory() as tmp:
        clip = Path(tmp) / "empty_track.mp4"
        _create_blank_video(clip, frames=6)
        detector.reset_tracker()
        frames = list(
            iter_video_frames(
                clip,
                frame_step=2,
                detector_hook=lambda frm: detector.track(frm, persist=True),
                annotator_hook=lambda frm, dets: annotate_detections(frm, dets, inplace=True, show_track_ids=True),
                processing_label="YOLO11n + ByteTrack",
            )
        )
        assert len(frames) == 3
        assert all(r.processor_mode == "YOLO11n + ByteTrack" for r in frames)
        assert all(r.detections == [] for r in frames)

    # Confirm default processing_label backward compatibility for Stage 3
    compat = process_frame(blank_bgr, frame_index=0, fps=10.0, detector_hook=lambda _f: [])
    assert compat.processor_mode == "YOLO AI Detection"

    print("Stage 4 checks PASSED:")
    print(f"  - ByteTrack ({BYTETRACK_CONFIG}) + lap initialized offline")
    print("  - Track ID persistence across consecutive frames verified")
    print("  - Tracker reset for new video verified (ID counter restarts at 1)")
    print("  - Model reuse confirmed across tracking calls and reset_tracker()")
    print("  - Empty detections handled cleanly with zero fake tracking IDs")
    print("  - Metric separation (raw vs current tracked vs unique IDs) verified")
    print("  - Annotation toggle (show_track_ids ON/OFF) verified")
    print("  - TrackingError raised cleanly before model load")


if __name__ == "__main__":
    main()
