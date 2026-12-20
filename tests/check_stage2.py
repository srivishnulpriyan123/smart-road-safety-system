"""Stage 2 verification script for the Road Monitoring OpenCV pipeline.

Run from project root:
    python tests/check_stage2.py
"""

from pathlib import Path
import sys
import tempfile

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.detector import TrafficDetectorPlaceholder, get_model_availability  # noqa: E402
from src.video_processor import (  # noqa: E402
    VideoProcessingError,
    format_duration,
    format_timestamp,
    inspect_video,
    iter_video_frames,
    process_frame,
    remove_temp_video,
    save_uploaded_video,
    validate_video_extension,
)


def _create_synthetic_video(path: Path, width: int = 320, height: int = 240, fps: int = 10, frames: int = 20) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    assert writer.isOpened(), "Failed to initialize OpenCV VideoWriter for test clip."
    try:
        for i in range(frames):
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            frame[:, :] = (40, 60 + (i * 5) % 150, 90)
            cv2.rectangle(frame, (20 + i * 8, 80), (60 + i * 8, 140), (0, 200, 255), -1)
            writer.write(frame)
    finally:
        writer.release()


def _expect_error(fn, label: str) -> None:
    try:
        fn()
    except VideoProcessingError:
        return
    raise AssertionError(f"Expected VideoProcessingError for: {label}")


def main() -> None:
    # 1. AI detection must remain inactive in Stage 2
    models = get_model_availability()
    assert models.primary_model_active is False, "YOLO must remain inactive in Stage 2."
    assert models.pothole_model_active is False, "Pothole model must remain separate/inactive."

    stub = TrafficDetectorPlaceholder()
    assert stub.detect(np.zeros((10, 10, 3), dtype=np.uint8)) == []

    # 2. Formatting helpers
    assert format_duration(None) == "Unavailable"
    assert format_duration(0) == "Unavailable"
    assert format_duration(75.2) == "01:15"
    assert format_timestamp(65.4) == "01:05.4"

    # 3. Synthetic valid video lifecycle
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        src_clip = tmp_dir / "sample_traffic.mp4"
        _create_synthetic_video(src_clip, width=320, height=240, fps=10, frames=20)

        staged_path = save_uploaded_video(src_clip.read_bytes(), "sample_traffic.mp4")
        try:
            meta = inspect_video(staged_path, display_name="sample_traffic.mp4")
            assert meta.filename == "sample_traffic.mp4"
            assert meta.width == 320 and meta.height == 240
            assert meta.resolution_label == "320 × 240"
            assert meta.frame_count == 20
            assert meta.duration_seconds is not None and abs(meta.duration_seconds - 2.0) < 0.2

            # Process frames with step=2, no AI hook
            frames = list(iter_video_frames(staged_path, frame_step=2, detector_hook=None))
            assert len(frames) == 10
            assert frames[0].frame_rgb.shape == (240, 320, 3)
            assert frames[0].detections == []

            # Confirm optional detector_hook is wired cleanly for future YOLO
            dummy_bgr = np.zeros((240, 320, 3), dtype=np.uint8)
            hooked = process_frame(
                dummy_bgr,
                frame_index=0,
                fps=10.0,
                detector_hook=lambda _f: [{"class": "person", "confidence": 0.9}],
            )
            assert len(hooked.detections) == 1
            assert hooked.detections[0]["class"] == "person"
        finally:
            remove_temp_video(str(staged_path))
            assert not staged_path.exists(), "Temp video was not cleaned up."

        # 4. Graceful error handling
        _expect_error(lambda: validate_video_extension("notes.txt"), "unsupported extension")
        _expect_error(lambda: save_uploaded_video(b"", "empty.mp4"), "empty upload bytes")

        corrupt = tmp_dir / "corrupt.mp4"
        corrupt.write_bytes(b"not a real mp4 file content")
        _expect_error(lambda: inspect_video(corrupt), "corrupt mp4")

        _expect_error(lambda: inspect_video(tmp_dir / "missing.mp4"), "missing file")

    print("Stage 2 checks PASSED:")
    print("  - Valid synthetic MP4 saved, inspected (320 × 240, 20 frames, ~2.0s), and decoded")
    print("  - Frame stepping yielded 10 RGB frames with empty detections (no fake AI)")
    print("  - Optional detector_hook verified ready for future YOLO integration")
    print("  - Invalid extension, empty bytes, corrupt MP4, and missing file handled gracefully")
    print("  - Temp video cleanup verified")


if __name__ == "__main__":
    main()
