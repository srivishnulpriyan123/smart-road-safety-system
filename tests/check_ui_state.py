"""Regression tests for simplified, stable Stage 4 Road Monitoring UI:

Verifies:
- Removed UI controls are absent (no tracking ID toggle, no interval slider, no adaptive pacing toggle).
- Tracking IDs remain visible throughout monitoring.
- Start, Pause, Resume, and Stop 5-state machine works cleanly in one click.
- Pause/Resume preserves VideoCapture, frame position, ByteTrack state, and unique track counts.
- No unnecessary VideoCapture reopening or tracker resets.
- Direct BGR->JPEG encoding, non-mutating display resize, and FPS/latency math stay valid.
- EOF transitions cleanly to completed.
- All four navigation pages render cleanly.

Run from project root:
    python tests/check_ui_state.py
"""

from pathlib import Path
import sys
import tempfile

import cv2
import numpy as np
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app as srs_app  # noqa: E402
from src.config import DISPLAY_JPEG_QUALITY, DISPLAY_MAX_WIDTH  # noqa: E402
from src.detector import TrackSessionStats, annotate_detections  # noqa: E402
from src.video_processor import (  # noqa: E402
    VideoProcessingError,
    compute_processing_metrics,
    encode_bgr_jpeg,
    encode_frame_jpeg,
    inspect_video,
    open_video_capture,
)


class _SpyDetector:
    """Tracks reset_tracker() and track() calls and emits one stable track."""

    def __init__(self) -> None:
        self.is_loaded = True
        self.reset_calls = 0
        self.track_calls = 0

    def reset_tracker(self) -> None:
        self.reset_calls += 1

    def track(self, _frame_bgr, conf_threshold=0.25, persist=True):
        self.track_calls += 1
        assert persist is True
        return [
            {
                "class_id": 2,
                "class_name": "Car",
                "raw_class": "car",
                "confidence": 0.91,
                "bbox": (40, 60, 120, 140),
                "track_id": 7,
                "source": "AI Detection + ByteTrack",
            }
        ]


class _FakeStModule:
    def __init__(self, state: dict) -> None:
        self.session_state = state


def _create_synthetic_video(path: Path, frames: int = 12, width: int = 320, height: int = 240, fps: int = 10) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    assert writer.isOpened(), "Failed to create synthetic video."
    try:
        for i in range(frames):
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            frame[:, :] = (30, 50 + (i * 15) % 150, 80)
            cv2.rectangle(frame, (20 + i * 10, 70), (70 + i * 10, 150), (0, 200, 255), -1)
            writer.write(frame)
    finally:
        writer.release()


def _make_fake_state(clip: Path, meta) -> dict:
    return {
        "rm_video_path": str(clip),
        "rm_video_meta": meta,
        "rm_video_sig": (clip.name, clip.stat().st_size),
        "rm_state": srs_app.MONITOR_IDLE,
        "rm_capture": None,
        "rm_next_frame_idx": 0,
        "rm_video_fps": None,
        "rm_session_stats": TrackSessionStats(),
        "rm_last_summary": None,
        "rm_error": None,
        "rm_last_frame_jpeg": None,
        "rm_last_frame_caption": "",
        "rm_last_frame_index": 0,
        "rm_last_timestamp": 0.0,
        "rm_last_frame_tracked": 0,
        "rm_last_ms_per_frame": 0.0,
        "rm_last_fps": 0.0,
        "rm_last_timings": None,
        "rm_step_in_progress": False,
        "rm_progress_pct": 0,
        "rm_progress_text": "",
    }


def _test_button_state_machine() -> None:
    idle = srs_app.get_monitoring_button_states(srs_app.MONITOR_IDLE)
    assert idle["start_disabled"] is False
    assert idle["pause_disabled"] is True and idle["pause_label"] == "Pause Monitoring"
    assert idle["stop_disabled"] is True

    running = srs_app.get_monitoring_button_states(srs_app.MONITOR_RUNNING)
    assert running["start_disabled"] is True
    assert running["pause_disabled"] is False and running["pause_label"] == "Pause Monitoring"
    assert running["stop_disabled"] is False

    paused = srs_app.get_monitoring_button_states(srs_app.MONITOR_PAUSED)
    assert paused["start_disabled"] is True
    assert paused["pause_disabled"] is False and paused["pause_label"] == "Resume Monitoring"
    assert paused["stop_disabled"] is False

    stopped = srs_app.get_monitoring_button_states(srs_app.MONITOR_STOPPED)
    assert stopped["start_disabled"] is False
    assert stopped["pause_disabled"] is True and stopped["pause_label"] == "Pause Monitoring"
    assert stopped["stop_disabled"] is True

    completed = srs_app.get_monitoring_button_states(srs_app.MONITOR_COMPLETED)
    assert completed["start_disabled"] is False
    assert completed["pause_disabled"] is True and completed["pause_label"] == "Pause Monitoring"
    assert completed["stop_disabled"] is True


def _test_jpeg_tracking_ids_and_speed_metrics() -> None:
    # Tracking IDs are drawn by default (show_track_ids defaults to True)
    base = np.zeros((240, 320, 3), dtype=np.uint8)
    sample = _SpyDetector().track(base)
    img_default = annotate_detections(base, sample)
    img_no_id = annotate_detections(base, sample, show_track_ids=False)
    assert not np.array_equal(img_default, base)
    assert not np.array_equal(img_default, img_no_id), "Tracking IDs must be drawn by default."

    # Direct BGR -> JPEG resizes display copy only (original untouched)
    orig_bgr = np.full((1080, 1920, 3), (200, 120, 40), dtype=np.uint8)
    orig_copy = orig_bgr.copy()
    bgr_jpeg = encode_bgr_jpeg(orig_bgr, quality=DISPLAY_JPEG_QUALITY, max_width=DISPLAY_MAX_WIDTH)
    assert isinstance(bgr_jpeg, bytes) and bgr_jpeg.startswith(b"\xff\xd8\xff")
    assert np.array_equal(orig_bgr, orig_copy), "Original inference frame must not be mutated."
    decoded = cv2.imdecode(np.frombuffer(bgr_jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None and decoded.shape[:2] == (720, DISPLAY_MAX_WIDTH)

    # RGB -> JPEG wrapper remains intact and never upscales small frames
    small_rgb = np.full((240, 320, 3), (10, 20, 30), dtype=np.uint8)
    small_jpeg = encode_frame_jpeg(small_rgb, quality=80, max_width=1280)
    decoded_small = cv2.imdecode(np.frombuffer(small_jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded_small.shape[:2] == (240, 320)

    for bad_frame in (None, np.array([], dtype=np.uint8), np.zeros((10, 10), dtype=np.uint8)):
        for encoder in (encode_bgr_jpeg, encode_frame_jpeg):
            try:
                encoder(bad_frame)
                raise AssertionError("Expected VideoProcessingError for invalid frame.")
            except VideoProcessingError:
                pass

    ms, fps = compute_processing_metrics(77.0)
    assert abs(ms - 77.0) < 1e-6 and abs(fps - (1000.0 / 77.0)) < 1e-4
    for bad_ms in (0.0, -5.0, float("nan"), float("inf"), None):
        assert compute_processing_metrics(bad_ms) == (0.0, 0.0)


def _test_full_lifecycle_pause_resume_and_single_stop() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        clip = Path(tmp) / "stabilized_loop.mp4"
        _create_synthetic_video(clip, frames=12)
        meta = inspect_video(clip, display_name="stabilized_loop.mp4")

        detector = _SpyDetector()
        real_st = srs_app.st
        state = _make_fake_state(clip, meta)
        srs_app.st = _FakeStModule(state)
        try:
            # Start -> opens capture once & resets tracker exactly once
            srs_app._handle_start_monitoring(detector=detector)
            assert state["rm_state"] == srs_app.MONITOR_RUNNING
            assert detector.reset_calls == 1
            first_cap = state["rm_capture"]
            assert first_cap is not None and first_cap.isOpened()

            # Process frames 0 and 2 on the same capture
            out0 = srs_app._run_monitoring_step(detector, meta, True, 2, 0.25)
            out2 = srs_app._run_monitoring_step(detector, meta, True, 2, 0.25)
            assert out0["status"] == "processed" and out2["status"] == "processed"
            assert state["rm_capture"] is first_cap
            assert state["rm_last_frame_index"] == 2
            assert state["rm_next_frame_idx"] == 3
            assert state["rm_session_stats"].frames_processed == 2
            assert state["rm_session_stats"].unique_track_count == 1
            assert detector.reset_calls == 1

            # Pause preserves capture, frame cursor, ByteTrack, and stats (no extra frames)
            srs_app._handle_pause_or_resume()
            assert state["rm_state"] == srs_app.MONITOR_PAUSED
            assert state["rm_capture"] is first_cap and first_cap.isOpened()
            assert detector.reset_calls == 1
            paused_step = srs_app._run_monitoring_step(detector, meta, True, 2, 0.25)
            assert paused_step["status"] == "skipped"
            assert state["rm_next_frame_idx"] == 3
            assert detector.track_calls == 2

            # Rapid Pause/Resume clicks stay consistent
            srs_app._handle_pause_or_resume()  # Resume
            assert state["rm_state"] == srs_app.MONITOR_RUNNING
            srs_app._handle_pause_or_resume()  # Pause
            assert state["rm_state"] == srs_app.MONITOR_PAUSED
            srs_app._handle_pause_or_resume()  # Resume
            assert state["rm_state"] == srs_app.MONITOR_RUNNING
            assert state["rm_capture"] is first_cap
            assert detector.reset_calls == 1

            # Resume continues at EXACT next frame (4)
            out4 = srs_app._run_monitoring_step(detector, meta, True, 2, 0.25)
            assert out4["status"] == "processed"
            assert state["rm_last_frame_index"] == 4
            assert state["rm_session_stats"].frames_processed == 3
            assert state["rm_session_stats"].unique_track_count == 1

            # Stop while PAUSED works in one click and releases capture
            srs_app._handle_pause_or_resume()
            assert state["rm_state"] == srs_app.MONITOR_PAUSED
            srs_app._handle_stop_monitoring()
            assert state["rm_state"] == srs_app.MONITOR_STOPPED
            assert state["rm_capture"] is None and not first_cap.isOpened()
            assert state["rm_session_stats"].frames_processed == 3

            # New Start after Stop opens fresh capture & resets tracker once
            srs_app._handle_start_monitoring(detector=detector)
            assert state["rm_state"] == srs_app.MONITOR_RUNNING
            assert detector.reset_calls == 2
            assert state["rm_session_stats"].frames_processed == 0
            second_cap = state["rm_capture"]
            assert second_cap is not None and second_cap is not first_cap

            # Run to EOF -> transitions cleanly to COMPLETED
            seen = []
            while True:
                res = srs_app._run_monitoring_step(detector, meta, True, 2, 0.25)
                if res["status"] == "eof":
                    break
                assert res["status"] == "processed"
                seen.append(state["rm_last_frame_index"])
            assert seen == [0, 2, 4, 6, 8, 10]
            assert state["rm_state"] == srs_app.MONITOR_COMPLETED
            assert state["rm_capture"] is None
            assert state["rm_progress_pct"] == 100

            # Stop while RUNNING works in one click
            srs_app._handle_start_monitoring(detector=detector)
            third_cap = state["rm_capture"]
            srs_app._handle_stop_monitoring()
            assert state["rm_state"] == srs_app.MONITOR_STOPPED
            assert state["rm_capture"] is None and not third_cap.isOpened()
        finally:
            srs_app._release_active_capture()
            srs_app.st = real_st


def _test_streamlit_apptest_simplified_ui_and_pages() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        clip = Path(tmp) / "ui_simple.mp4"
        _create_synthetic_video(clip, frames=6)
        meta = inspect_video(clip, display_name="ui_simple.mp4")

        # 1. Idle UI: confirm removed controls are completely ABSENT
        at = AppTest.from_file(str(PROJECT_ROOT / "app.py"))
        at.session_state["rm_video_path"] = str(clip)
        at.session_state["rm_video_meta"] = meta
        at.session_state["rm_state"] = srs_app.MONITOR_IDLE
        at.run(timeout=45)
        assert not at.exception, at.exception

        slider_keys = [s.key for s in at.slider]
        toggle_keys = [t.key for t in at.toggle]
        assert "rm_update_interval" not in slider_keys, f"Interval slider should be removed: {slider_keys}"
        assert "rm_show_track_ids" not in toggle_keys, f"Tracking ID toggle should be removed: {toggle_keys}"
        assert "rm_adaptive_pacing" not in toggle_keys, f"Adaptive pacing toggle should be removed: {toggle_keys}"

        assert at.button(key="rm_start_btn").disabled is False
        assert at.button(key="rm_pause_btn").disabled is True
        assert at.button(key="rm_stop_btn").disabled is True

        # 2. Click Start Monitoring -> streams frames 0, 2, 4 in-place to EOF -> COMPLETED
        at.button(key="rm_start_btn").click().run(timeout=60)
        assert not at.exception, at.exception
        assert at.session_state["rm_state"] == srs_app.MONITOR_COMPLETED
        assert at.session_state["rm_session_stats"].frames_processed == 3
        assert at.button(key="rm_start_btn").disabled is False
        assert at.button(key="rm_pause_btn").disabled is True
        assert at.button(key="rm_stop_btn").disabled is True
        assert isinstance(at.session_state["rm_last_frame_jpeg"], bytes)
        assert at.session_state["rm_last_frame_jpeg"].startswith(b"\xff\xd8\xff")

        # 3. Verify PAUSED UI state renders Resume & Stop enabled, Start disabled, and Stop works in 1 click
        cap = open_video_capture(clip)
        preserved = TrackSessionStats()
        preserved.update(_SpyDetector().track(np.zeros((240, 320, 3), dtype=np.uint8)))
        at_paused = AppTest.from_file(str(PROJECT_ROOT / "app.py"))
        at_paused.session_state["rm_video_path"] = str(clip)
        at_paused.session_state["rm_video_meta"] = meta
        at_paused.session_state["rm_state"] = srs_app.MONITOR_PAUSED
        at_paused.session_state["rm_capture"] = cap
        at_paused.session_state["rm_next_frame_idx"] = 2
        at_paused.session_state["rm_session_stats"] = preserved
        at_paused.session_state["rm_last_summary"] = "Monitoring paused."
        at_paused.run(timeout=45)
        assert not at_paused.exception, at_paused.exception
        assert at_paused.button(key="rm_start_btn").disabled is True
        assert at_paused.button(key="rm_pause_btn").disabled is False
        assert at_paused.button(key="rm_pause_btn").label == "Resume Monitoring"
        assert at_paused.button(key="rm_stop_btn").disabled is False
        assert at_paused.session_state["rm_session_stats"].frames_processed == 1

        at_paused.button(key="rm_stop_btn").click().run(timeout=45)
        assert not at_paused.exception, at_paused.exception
        assert at_paused.session_state["rm_state"] == srs_app.MONITOR_STOPPED
        assert at_paused.button(key="rm_start_btn").disabled is False
        assert at_paused.button(key="rm_pause_btn").disabled is True
        assert at_paused.button(key="rm_stop_btn").disabled is True
        assert at_paused.session_state["rm_capture"] is None and not cap.isOpened()

    # 4. All four clickable sidebar navigation buttons render & switch cleanly (no st.radio!)
    at_nav = AppTest.from_file(str(PROJECT_ROOT / "app.py")).run(timeout=45)
    assert not at_nav.exception, at_nav.exception
    assert len(at_nav.sidebar.radio) == 0, "Sidebar navigation must not use st.radio."
    for page in ("Risk Detection", "Hazard Reporting", "Rider Alerts", "Road Monitoring"):
        at_nav.sidebar.button(key=f"nav_btn_{page}").click().run(timeout=30)
        assert not at_nav.exception, f"Exception on {page}: {at_nav.exception}"
        assert at_nav.session_state["nav_section"] == page


def main() -> None:
    _test_button_state_machine()
    _test_jpeg_tracking_ids_and_speed_metrics()
    _test_full_lifecycle_pause_resume_and_single_stop()
    _test_streamlit_apptest_simplified_ui_and_pages()
    print("Simplified Road Monitoring regression checks PASSED:")
    print("  - Removed controls absent (no ID toggle, no interval slider, no adaptive pacing toggle)")
    print("  - Tracking IDs always enabled by default and verified visually")
    print("  - Direct BGR->JPEG, RGB->JPEG, non-mutating resize & FPS math verified")
    print("  - Start/Pause/Resume/Stop state machine verified (one-click Stop from running & paused)")
    print("  - No unnecessary VideoCapture reopening or tracker resets")
    print("  - Real Streamlit AppTest verified in-place loop -> EOF, paused -> Stop, and all 4 pages")


if __name__ == "__main__":
    main()
