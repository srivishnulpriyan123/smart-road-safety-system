"""OpenCV video ingestion and frame-processing module (Stage 2).

This module handles:
- Safe saving and cleanup of uploaded traffic videos (MP4, AVI, MOV)
- Validation and metadata extraction (resolution, FPS, frame count, duration)
- Frame-by-frame reading via OpenCV with graceful error handling
- A clean optional `detector_hook` parameter prepared for future YOLO
  pedestrian and vehicle detection (NOT implemented in Stage 2).
"""

import atexit
from dataclasses import dataclass
from pathlib import Path
import tempfile
import threading
import time as _time
from typing import Callable, Iterator, List, Optional, Set, Tuple

import cv2
import numpy as np

from src.config import (
    MAX_VIDEO_UPLOAD_MB,
    SUPPORTED_VIDEO_EXTENSIONS,
    TEMP_VIDEO_TTL_SECONDS,
)

# Registry of currently active temp videos so TTL cleanup never deletes live streams.
_ACTIVE_VIDEO_LOCK = threading.Lock()
_ACTIVE_VIDEO_PATHS: Set[Path] = set()


def register_active_video(video_path: Optional[object]) -> None:
    """Protect a temporary video path from TTL cleanup while a session uses it."""
    if not video_path:
        return
    try:
        resolved = Path(str(video_path)).resolve()
    except OSError:
        return
    with _ACTIVE_VIDEO_LOCK:
        _ACTIVE_VIDEO_PATHS.add(resolved)


def unregister_active_video(video_path: Optional[object]) -> None:
    """Release TTL protection for a temporary video path when monitoring ends."""
    if not video_path:
        return
    try:
        resolved = Path(str(video_path)).resolve()
    except OSError:
        return
    with _ACTIVE_VIDEO_LOCK:
        _ACTIVE_VIDEO_PATHS.discard(resolved)


def is_active_video(video_path: Path) -> bool:
    """Return True if a temp video path is currently registered as active."""
    try:
        resolved = video_path.resolve()
    except OSError:
        return False
    with _ACTIVE_VIDEO_LOCK:
        return resolved in _ACTIVE_VIDEO_PATHS


def cleanup_stale_temp_videos(
    ttl_seconds: int = TEMP_VIDEO_TTL_SECONDS,
    temp_dir: Optional[Path] = None,
) -> int:
    """Delete inactive `srs_video_*` temp files older than `ttl_seconds`."""
    search_dir = Path(temp_dir) if temp_dir is not None else Path(tempfile.gettempdir())
    if not search_dir.is_dir():
        return 0

    now = _time.time()
    max_age = max(0, int(ttl_seconds))
    removed = 0

    for candidate in search_dir.glob("srs_video_*"):
        if not candidate.is_file():
            continue
        if is_active_video(candidate):
            continue
        try:
            age = now - candidate.stat().st_mtime
            if age >= max_age:
                candidate.unlink()
                removed += 1
        except OSError:
            continue
    return removed


def _shutdown_cleanup() -> None:
    """Best-effort cleanup of stale inactive temp videos on process exit."""
    try:
        cleanup_stale_temp_videos(ttl_seconds=TEMP_VIDEO_TTL_SECONDS)
    except Exception:
        pass


atexit.register(_shutdown_cleanup)

DetectorHook = Callable[[np.ndarray], List[dict]]
AnnotatorHook = Callable[[np.ndarray, List[dict]], np.ndarray]


class VideoProcessingError(Exception):
    """Raised when a video file cannot be validated, opened, or decoded."""


@dataclass(frozen=True)
class VideoMetadata:
    """Basic metadata extracted from an uploaded road traffic video."""

    filename: str
    file_size_mb: float
    width: Optional[int]
    height: Optional[int]
    fps: Optional[float]
    frame_count: Optional[int]
    duration_seconds: Optional[float]

    @property
    def resolution_label(self) -> str:
        if self.width and self.height:
            return f"{self.width} × {self.height}"
        return "Unavailable"

    @property
    def fps_label(self) -> str:
        if self.fps and self.fps > 0:
            return f"{self.fps:.1f} FPS"
        return "Unavailable"

    @property
    def frame_count_label(self) -> str:
        if self.frame_count and self.frame_count > 0:
            return f"{self.frame_count:,}"
        return "Unavailable"

    @property
    def duration_label(self) -> str:
        return format_duration(self.duration_seconds)


@dataclass
class FrameProcessingResult:
    """Processed frame output returned to the Road Monitoring dashboard."""

    frame_rgb: Optional[np.ndarray]
    frame_index: int
    timestamp_seconds: float
    detections: List[dict]
    processor_mode: str
    frame_jpeg: Optional[bytes] = None
    timings_ms: Optional[dict] = None


def format_duration(seconds: Optional[float]) -> str:
    """Format seconds into MM:SS or HH:MM:SS, or 'Unavailable' when missing."""
    if seconds is None or seconds <= 0 or not np.isfinite(seconds):
        return "Unavailable"
    total = int(round(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def format_timestamp(seconds: float) -> str:
    """Format frame playback timestamp as MM:SS.s."""
    if seconds < 0 or not np.isfinite(seconds):
        return "00:00.0"
    minutes, secs = divmod(seconds, 60)
    return f"{int(minutes):02d}:{secs:04.1f}"


def validate_video_extension(filename: str) -> str:
    """Validate that a filename has a supported video extension."""
    suffix = Path(filename).suffix.lower()
    allowed = {f".{ext.lower().lstrip('.')}" for ext in SUPPORTED_VIDEO_EXTENSIONS}
    if suffix not in allowed:
        allowed_text = ", ".join(sorted(ext.upper().lstrip(".") for ext in allowed))
        raise VideoProcessingError(
            f"Unsupported file format '{suffix or 'unknown'}'. "
            f"Please upload one of: {allowed_text}."
        )
    return suffix


def save_uploaded_video(
    file_bytes: bytes,
    original_name: str,
    max_size_mb: float = MAX_VIDEO_UPLOAD_MB,
    temp_dir: Optional[Path] = None,
) -> Path:
    """Validate size/extension and persist uploaded video bytes to a temp file."""
    suffix = validate_video_extension(original_name)
    if not file_bytes:
        raise VideoProcessingError("The uploaded file is empty (0 bytes).")

    max_bytes = int(float(max_size_mb) * 1024 * 1024)
    if len(file_bytes) > max_bytes:
        actual_mb = len(file_bytes) / (1024 * 1024)
        raise VideoProcessingError(
            f"Video file is too large ({actual_mb:.1f} MB). "
            f"Maximum allowed size is {max_size_mb:.0f} MB."
        )

    target_dir = str(temp_dir) if temp_dir is not None else None
    temp_file = tempfile.NamedTemporaryFile(
        prefix="srs_video_",
        suffix=suffix,
        dir=target_dir,
        delete=False,
    )
    try:
        temp_file.write(file_bytes)
        temp_file.flush()
    finally:
        temp_file.close()
    saved_path = Path(temp_file.name)
    register_active_video(saved_path)
    return saved_path


def remove_temp_video(video_path: Optional[str]) -> None:
    """Unregister and safely remove a previously stored temporary video file."""
    if not video_path:
        return
    unregister_active_video(video_path)
    try:
        path = Path(video_path)
        if path.is_file() and path.name.startswith("srs_video_"):
            path.unlink()
    except OSError:
        pass


def open_video_capture(video_path: Path) -> cv2.VideoCapture:
    """Open a video file with OpenCV and fail with a friendly error if unreadable."""
    if not video_path.exists() or not video_path.is_file():
        raise VideoProcessingError("Video file could not be found on disk.")
    if video_path.stat().st_size == 0:
        raise VideoProcessingError("Video file is empty (0 bytes).")

    validate_video_extension(video_path.name)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise VideoProcessingError(
            "OpenCV could not open this video. The file may be corrupted or use an unsupported codec."
        )
    return cap


def inspect_video(video_path: Path, display_name: Optional[str] = None) -> VideoMetadata:
    """Validate readability by decoding one frame and extract video metadata."""
    cap = open_video_capture(video_path)
    try:
        ok, first_frame = cap.read()
        if not ok or first_frame is None or first_frame.size == 0:
            raise VideoProcessingError(
                "No readable video frames were found. Please try a different MP4, AVI, or MOV clip."
            )

        raw_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        raw_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        frame_h, frame_w = first_frame.shape[:2]

        width = raw_width if raw_width > 0 else frame_w
        height = raw_height if raw_height > 0 else frame_h

        raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        fps = raw_fps if raw_fps > 0 and np.isfinite(raw_fps) else None

        raw_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        frame_count = raw_frames if raw_frames > 0 else None

        duration = None
        if fps and frame_count:
            duration = frame_count / fps

        file_size_mb = video_path.stat().st_size / (1024 * 1024)

        return VideoMetadata(
            filename=display_name or video_path.name,
            file_size_mb=file_size_mb,
            width=width if width > 0 else None,
            height=height if height > 0 else None,
            fps=fps,
            frame_count=frame_count,
            duration_seconds=duration,
        )
    finally:
        cap.release()


def process_frame(
    frame_bgr: np.ndarray,
    frame_index: int,
    fps: Optional[float],
    detector_hook: Optional[DetectorHook] = None,
    annotator_hook: Optional[AnnotatorHook] = None,
    processing_label: Optional[str] = None,
) -> FrameProcessingResult:
    """Process one OpenCV BGR frame and optionally invoke a detector & annotator hook."""
    if frame_bgr is None or frame_bgr.size == 0:
        raise VideoProcessingError(f"Encountered an empty frame at index {frame_index}.")

    detections: List[dict] = []
    output_bgr = frame_bgr
    if detector_hook is not None:
        detections = detector_hook(frame_bgr)
        if annotator_hook is not None:
            output_bgr = annotator_hook(frame_bgr, detections)
        mode = processing_label or "YOLO AI Detection"
    else:
        mode = "OpenCV Frame Processing (AI Pending)"

    frame_rgb = cv2.cvtColor(output_bgr, cv2.COLOR_BGR2RGB)
    timestamp = (frame_index / fps) if fps and fps > 0 else 0.0

    return FrameProcessingResult(
        frame_rgb=frame_rgb,
        frame_index=frame_index,
        timestamp_seconds=timestamp,
        detections=detections,
        processor_mode=mode,
    )


def iter_video_frames(
    video_path: Path,
    frame_step: int = 1,
    detector_hook: Optional[DetectorHook] = None,
    annotator_hook: Optional[AnnotatorHook] = None,
    processing_label: Optional[str] = None,
) -> Iterator[FrameProcessingResult]:
    """Yield processed frames from a video file using OpenCV, always releasing handles."""
    step = max(1, int(frame_step))
    cap = open_video_capture(video_path)
    try:
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        fps = raw_fps if raw_fps > 0 and np.isfinite(raw_fps) else None

        frame_index = 0
        yielded = 0
        while True:
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                break

            if frame_index % step == 0:
                yield process_frame(
                    frame_bgr=frame_bgr,
                    frame_index=frame_index,
                    fps=fps,
                    detector_hook=detector_hook,
                    annotator_hook=annotator_hook,
                    processing_label=processing_label,
                )
                yielded += 1

            frame_index += 1

        if yielded == 0:
            raise VideoProcessingError(
                "No frames could be decoded from this video file."
            )
    finally:
        cap.release()


def read_next_stepped_frame(
    cap: cv2.VideoCapture,
    next_frame_index: int,
    frame_step: int = 1,
    fps: Optional[float] = None,
    detector_hook: Optional[DetectorHook] = None,
    annotator_hook: Optional[AnnotatorHook] = None,
    processing_label: Optional[str] = None,
) -> Tuple[Optional[FrameProcessingResult], int]:
    """Read and process the next frame aligned with `frame_step` from an open capture.

    Uses lightweight `cap.grab()` for skipped frames so a Streamlit rerun never
    reopens the video or reprocesses earlier frames.

    Returns:
        `(result, updated_next_frame_index)` where `result` is `None` at EOF.
    """
    step = max(1, int(frame_step))
    current_idx = max(0, int(next_frame_index))

    if cap is None or not cap.isOpened():
        raise VideoProcessingError("Video stream is closed or unavailable.")

    while True:
        if current_idx % step == 0:
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                return None, current_idx
            result = process_frame(
                frame_bgr=frame_bgr,
                frame_index=current_idx,
                fps=fps,
                detector_hook=detector_hook,
                annotator_hook=annotator_hook,
                processing_label=processing_label,
            )
            return result, current_idx + 1

        if not cap.grab():
            return None, current_idx
        current_idx += 1


def compute_processing_metrics(elapsed_ms: float) -> Tuple[float, float]:
    """Return honest `(ms_per_frame, processing_fps)` from measured frame time."""
    if elapsed_ms is None or not np.isfinite(elapsed_ms) or elapsed_ms <= 0.0:
        return 0.0, 0.0
    ms_val = float(elapsed_ms)
    fps_val = 1000.0 / ms_val
    return ms_val, fps_val


def compute_adaptive_interval(
    measured_ms: float,
    min_interval: float = 0.25,
    max_interval: float = 1.50,
    headroom_multiplier: float = 2.2,
) -> float:
    """Compute a non-overlapping fragment `run_every` interval in 0.05s steps."""
    floor_s = max(0.10, float(min_interval))
    ceil_s = max(floor_s, float(max_interval))
    if measured_ms is None or not np.isfinite(measured_ms) or measured_ms <= 0.0:
        return round(floor_s, 2)
    target_s = (float(measured_ms) * float(headroom_multiplier)) / 1000.0
    clamped = max(floor_s, min(ceil_s, target_s))
    # Round UP to the nearest 0.05s step so the timer never beats measured work.
    stepped = np.ceil(clamped * 20.0 - 1e-9) / 20.0
    return round(float(min(ceil_s, stepped)), 2)


def encode_bgr_jpeg(
    frame_bgr: np.ndarray,
    quality: int = 80,
    max_width: int = 1280,
) -> bytes:
    """Encode a BGR OpenCV frame directly to JPEG bytes without RGB round-trips.

    Only resizes a display copy when `width > max_width`; never mutates the
    original-resolution frame used for YOLO inference.
    """
    if frame_bgr is None or frame_bgr.size == 0 or frame_bgr.ndim != 3:
        raise VideoProcessingError("Cannot encode an empty or invalid frame as JPEG.")

    jpeg_quality = max(1, min(100, int(quality)))
    display_bgr = frame_bgr

    if max_width and max_width > 0:
        height, width = frame_bgr.shape[:2]
        if width > max_width:
            scale = max_width / float(width)
            new_h = max(1, int(round(height * scale)))
            display_bgr = cv2.resize(
                frame_bgr,
                (int(max_width), new_h),
                interpolation=cv2.INTER_AREA,
            )

    try:
        ok, encoded = cv2.imencode(
            ".jpg",
            display_bgr,
            [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality],
        )
    except Exception as exc:
        raise VideoProcessingError(f"Failed to encode annotated frame as JPEG: {exc}") from exc

    if not ok or encoded is None or encoded.size == 0:
        raise VideoProcessingError("OpenCV failed to encode the annotated frame as JPEG.")

    return encoded.tobytes()


def encode_frame_jpeg(
    frame_rgb: np.ndarray,
    quality: int = 80,
    max_width: int = 1280,
) -> bytes:
    """Encode an RGB frame as compact JPEG bytes for smooth Streamlit display.

    Only resizes a display copy when `width > max_width`; never mutates the
    original-resolution frame used for YOLO inference. Raises
    `VideoProcessingError` if encoding fails.
    """
    if frame_rgb is None or frame_rgb.size == 0 or frame_rgb.ndim != 3:
        raise VideoProcessingError("Cannot encode an empty or invalid frame as JPEG.")

    try:
        display_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    except Exception as exc:
        raise VideoProcessingError(f"Failed to convert frame for JPEG encoding: {exc}") from exc

    return encode_bgr_jpeg(display_bgr, quality=quality, max_width=max_width)


def read_next_stepped_frame_jpeg(
    cap: cv2.VideoCapture,
    next_frame_index: int,
    frame_step: int = 1,
    fps: Optional[float] = None,
    detector_hook: Optional[DetectorHook] = None,
    annotator_hook: Optional[AnnotatorHook] = None,
    processing_label: Optional[str] = None,
    jpeg_quality: int = 80,
    max_display_width: int = 1280,
) -> Tuple[Optional[FrameProcessingResult], int]:
    """Fast forward-only frame step encoding directly BGR -> JPEG (no RGB round-trip).

    Runs detector inference on the original-resolution BGR frame, annotates it
    in place, encodes a display copy as JPEG, and records independent stage
    timings (ms) for honest performance reporting.
    """
    import time

    step = max(1, int(frame_step))
    current_idx = max(0, int(next_frame_index))

    if cap is None or not cap.isOpened():
        raise VideoProcessingError("Video stream is closed or unavailable.")

    t_decode_start = time.perf_counter()
    while True:
        if current_idx % step == 0:
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None or frame_bgr.size == 0:
                return None, current_idx
            decode_ms = (time.perf_counter() - t_decode_start) * 1000.0
            break

        if not cap.grab():
            return None, current_idx
        current_idx += 1

    detections: List[dict] = []
    output_bgr = frame_bgr
    detect_ms = 0.0
    annotate_ms = 0.0

    if detector_hook is not None:
        t0 = time.perf_counter()
        detections = detector_hook(frame_bgr)
        detect_ms = (time.perf_counter() - t0) * 1000.0

        if annotator_hook is not None:
            t1 = time.perf_counter()
            output_bgr = annotator_hook(frame_bgr, detections)
            annotate_ms = (time.perf_counter() - t1) * 1000.0

        mode = processing_label or "YOLO AI Detection"
    else:
        mode = "OpenCV Frame Processing (AI Pending)"

    t2 = time.perf_counter()
    frame_jpeg = encode_bgr_jpeg(
        output_bgr,
        quality=jpeg_quality,
        max_width=max_display_width,
    )
    jpeg_ms = (time.perf_counter() - t2) * 1000.0

    total_ms = decode_ms + detect_ms + annotate_ms + jpeg_ms
    timestamp = (current_idx / fps) if fps and fps > 0 else 0.0

    result = FrameProcessingResult(
        frame_rgb=None,
        frame_index=current_idx,
        timestamp_seconds=timestamp,
        detections=detections,
        processor_mode=mode,
        frame_jpeg=frame_jpeg,
        timings_ms={
            "decode_ms": decode_ms,
            "detect_track_ms": detect_ms,
            "annotate_ms": annotate_ms,
            "jpeg_ms": jpeg_ms,
            "total_ms": total_ms,
        },
    )
    return result, current_idx + 1


def read_preview_frame(video_path: Path) -> Tuple[np.ndarray, VideoMetadata]:
    """Read the first frame (RGB) alongside extracted metadata for quick preview."""
    metadata = inspect_video(video_path)
    cap = open_video_capture(video_path)
    try:
        ok, frame_bgr = cap.read()
        if not ok or frame_bgr is None:
            raise VideoProcessingError("Could not read a preview frame from this video.")
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        return frame_rgb, metadata
    finally:
        cap.release()
