"""Stage 3 verification script for YOLO11n AI object detection.

Run from project root:
    python tests/check_stage3.py

Notes:
- Uses `data/models/yolo11n.pt` directly with `allow_download=False` so repeated
  runs require zero internet access once the model file is downloaded.
- Never generates fake detections. Tests real inference on a blank frame (empty
  detections) plus bounding-box drawing on sample detection dictionaries.
"""

from pathlib import Path
import sys
import tempfile

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import PRIMARY_MODEL_PATH  # noqa: E402
from src.detector import (  # noqa: E402
    DetectionError,
    SUPPORTED_DISPLAY_CLASSES,
    YOLOTrafficDetector,
    annotate_detections,
    get_model_availability,
    summarize_detections,
)
from src.video_processor import iter_video_frames, process_frame  # noqa: E402


def _create_blank_video(path: Path, width: int = 320, height: int = 240, fps: int = 10, frames: int = 6) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    assert writer.isOpened(), "Failed to create temporary blank test video."
    try:
        blank = np.zeros((height, width, 3), dtype=np.uint8)
        for _ in range(frames):
            writer.write(blank)
    finally:
        writer.release()


def main() -> None:
    # 1. Verify supported COCO class list matches Stage 3 requirements
    expected_classes = ("Person", "Bicycle", "Car", "Motorcycle", "Bus", "Truck")
    assert SUPPORTED_DISPLAY_CLASSES == expected_classes, (
        f"Unexpected classes: {SUPPORTED_DISPLAY_CLASSES}"
    )

    # 2. Verify graceful error when model file is missing (no download)
    missing_detector = YOLOTrafficDetector(model_path=PROJECT_ROOT / "data" / "models" / "does_not_exist.pt")
    try:
        missing_detector.load_model(allow_download=False)
        raise AssertionError("Expected DetectionError for missing model file.")
    except DetectionError:
        pass
    assert missing_detector.is_loaded is False

    # 3. Verify yolo11n.pt exists in data/models/
    if not PRIMARY_MODEL_PATH.is_file():
        print(
            f"FAILED (model download required): '{PRIMARY_MODEL_PATH}' was not found.\n"
            "Run once with internet access to download it:\n"
            "  python -c \"from src.detector import YOLOTrafficDetector; YOLOTrafficDetector().load_model(allow_download=True)\""
        )
        sys.exit(1)

    # 4. Load model offline and verify reuse (same model object instance)
    detector = YOLOTrafficDetector(model_path=PRIMARY_MODEL_PATH)
    detector.load_model(allow_download=False)
    assert detector.is_loaded is True
    first_model_ref = detector.model
    detector.load_model(allow_download=False)
    assert detector.model is first_model_ref, "Model should be reused, not reloaded."

    availability = get_model_availability(primary_loaded=detector.is_loaded)
    assert availability.primary_model_active is True
    assert availability.pothole_model_active is False, "Pothole detection must stay inactive in Stage 3."

    # 5. Real inference on a blank frame -> should return empty list cleanly
    blank_bgr = np.zeros((320, 480, 3), dtype=np.uint8)
    empty_dets = detector.detect(blank_bgr)
    assert isinstance(empty_dets, list)
    assert len(empty_dets) == 0, f"Expected 0 detections on blank frame, got {empty_dets}"

    counts, total = summarize_detections(empty_dets)
    assert total == 0
    assert list(counts.keys()) == list(expected_classes)
    assert all(v == 0 for v in counts.values())

    # 6. Annotator leaves frame unchanged when detections list is empty
    unchanged = annotate_detections(blank_bgr, [])
    assert np.array_equal(unchanged, blank_bgr), "Empty detections should not alter the frame."

    # 7. Annotator draws bounding box, class label, and confidence for valid detection format
    sample_detections = [
        {
            "class_id": 0,
            "class_name": "Person",
            "raw_class": "person",
            "confidence": 0.91,
            "bbox": (40, 50, 140, 220),
            "source": "AI Detection",
        },
        {
            "class_id": 3,
            "class_name": "Motorcycle",
            "raw_class": "motorcycle",
            "confidence": 0.84,
            "bbox": (200, 120, 340, 260),
            "source": "AI Detection",
        },
    ]
    sample_counts, sample_total = summarize_detections(sample_detections)
    assert sample_total == 2
    assert sample_counts["Person"] == 1 and sample_counts["Motorcycle"] == 1

    annotated_bgr = annotate_detections(blank_bgr, sample_detections, inplace=False)
    assert not np.array_equal(annotated_bgr, blank_bgr), "Annotation did not draw boxes/labels."

    # 8. Check video_processor integration with detector_hook + annotator_hook + BGR->RGB
    hook_result = process_frame(
        blank_bgr,
        frame_index=0,
        fps=10.0,
        detector_hook=detector.detect,
        annotator_hook=lambda frm, dets: annotate_detections(frm, dets, inplace=True),
    )
    assert hook_result.processor_mode == "YOLO AI Detection"
    assert hook_result.frame_rgb.shape == blank_bgr.shape
    assert hook_result.detections == []

    # 9. Verify full video iteration handles videos with zero detections + frame stepping
    with tempfile.TemporaryDirectory() as tmp:
        clip = Path(tmp) / "blank_traffic.mp4"
        _create_blank_video(clip, frames=6)
        results = list(
            iter_video_frames(
                clip,
                frame_step=2,
                detector_hook=detector.detect,
                annotator_hook=lambda frm, dets: annotate_detections(frm, dets, inplace=True),
            )
        )
        assert len(results) == 3
        assert all(r.detections == [] for r in results)

    # 10. Check BGR->RGB color conversion order after box annotation
    pure_red_bgr = np.zeros((100, 100, 3), dtype=np.uint8)
    pure_red_bgr[:, :] = (0, 0, 255)  # Red in OpenCV BGR
    rgb_result = process_frame(
        pure_red_bgr,
        frame_index=0,
        fps=10.0,
        detector_hook=lambda _f: [],
        annotator_hook=lambda frm, dets: annotate_detections(frm, dets, inplace=True),
    )
    assert tuple(rgb_result.frame_rgb[0, 0]) == (255, 0, 0), "Frame was not converted from BGR to RGB."

    print("Stage 3 checks PASSED:")
    print(f"  - Model loaded offline from: {PRIMARY_MODEL_PATH}")
    print("  - Model reuse confirmed (no reload on repeated calls)")
    print(f"  - Supported classes verified: {', '.join(expected_classes)}")
    print("  - Missing model file handled gracefully via DetectionError")
    print("  - Empty detections on blank frame & blank video handled cleanly")
    print("  - Bounding-box/label annotation and BGR->RGB color conversion verified")
    print("  - Pothole detection remains inactive and separate")


if __name__ == "__main__":
    main()
