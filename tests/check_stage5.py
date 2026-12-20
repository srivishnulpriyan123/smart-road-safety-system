"""Stage 5 verification script for the image-based Road Risk Detection Engine.

Run from project root:
    python tests/check_stage5.py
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
from src.config import (  # noqa: E402
    RISK_LEVEL_CAUTION,
    RISK_LEVEL_HIGH,
    RISK_LEVEL_SAFE,
)
from src.detector import TrackSessionStats  # noqa: E402
from src.risk_engine import (  # noqa: E402
    NormalizedZone,
    RiskConfig,
    RoadRiskEngine,
    default_risk_assessment,
    draw_risk_zones,
)
from src.video_processor import inspect_video  # noqa: E402

FRAME_W, FRAME_H = 1000, 1000


def _det(cls_name: str, bbox: tuple, track_id, conf: float = 0.9) -> dict:
    return {
        "class_id": 0 if cls_name == "Person" else 2,
        "class_name": cls_name,
        "raw_class": cls_name.lower(),
        "confidence": conf,
        "bbox": bbox,
        "track_id": track_id,
        "source": "AI Detection + ByteTrack",
    }


def _make_config() -> RiskConfig:
    return RiskConfig(
        crossing_zone=NormalizedZone(0.20, 0.45, 0.80, 0.85, name="Crossing Zone"),
        approach_zone=NormalizedZone(0.05, 0.35, 0.95, 0.95, name="Approach Zone"),
        caution_confirm_frames=2,
        high_risk_confirm_frames=3,
        clear_confirm_frames=3,
        min_detection_confidence=0.25,
    )


def _create_synthetic_video(path: Path, frames: int = 12, width: int = 320, height: int = 240, fps: int = 10) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    assert writer.isOpened()
    try:
        for i in range(frames):
            frm = np.zeros((height, width, 3), dtype=np.uint8)
            frm[:, :] = (30, 60 + i * 5, 90)
            writer.write(frm)
    finally:
        writer.release()


def _test_safe_and_empty_scenarios() -> None:
    engine = RoadRiskEngine(_make_config())
    # Empty detections -> SAFE, zero events
    r0 = engine.evaluate([], FRAME_W, FRAME_H)
    assert r0.level == RISK_LEVEL_SAFE
    assert r0.risk_event_count == 0
    assert r0.pedestrians_in_danger_zone == 0
    assert r0.vehicles_in_danger_zone == 0

    # Objects strictly OUTSIDE all monitored zones -> SAFE
    outside_dets = [
        _det("Person", (20, 20, 60, 120), 1),
        _det("Car", (800, 50, 920, 150), 2),
    ]
    for _ in range(5):
        r = engine.evaluate(outside_dets, FRAME_W, FRAME_H)
        assert r.level == RISK_LEVEL_SAFE
        assert r.risk_event_count == 0


def _test_pedestrian_and_vehicle_zones_with_dedup() -> None:
    # Pedestrian inside crossing zone (center = 0.50, 0.65)
    ped_in_crossing = [_det("Person", (450, 600, 550, 700), 10)]
    engine = RoadRiskEngine(_make_config())

    # Frame 1: pending confirmation (false-warning reduction)
    r1 = engine.evaluate(ped_in_crossing, FRAME_W, FRAME_H)
    assert r1.raw_level == RISK_LEVEL_CAUTION
    assert r1.level == RISK_LEVEL_SAFE
    assert r1.pending_confirmation is True
    assert r1.risk_event_count == 0

    # Frame 2: confirmed CAUTION; same track ID across 6 more frames = still 1 event!
    r2 = engine.evaluate(ped_in_crossing, FRAME_W, FRAME_H)
    assert r2.level == RISK_LEVEL_CAUTION
    assert r2.pedestrians_in_crossing == 1
    assert "Pedestrian" in r2.reason and "#10" in r2.reason
    assert r2.risk_event_count == 1

    for _ in range(6):
        rn = engine.evaluate(ped_in_crossing, FRAME_W, FRAME_H)
        assert rn.level == RISK_LEVEL_CAUTION
        assert rn.risk_event_count == 1, "Same tracking ID must not create duplicate events."

    # Vehicle inside approach zone ONLY (center = 0.12, 0.55 -> outside crossing/danger)
    engine2 = RoadRiskEngine(_make_config())
    veh_approach = [_det("Car", (70, 500, 170, 600), 20)]
    a1 = engine2.evaluate(veh_approach, FRAME_W, FRAME_H)
    assert a1.level == RISK_LEVEL_SAFE and a1.pending_confirmation is True
    a2 = engine2.evaluate(veh_approach, FRAME_W, FRAME_H)
    assert a2.level == RISK_LEVEL_CAUTION
    assert a2.vehicles_in_approach == 1
    assert a2.vehicles_in_danger_zone == 0
    assert "Vehicle" in a2.reason and "#20" in a2.reason
    assert a2.risk_event_count == 1


def _test_conflict_transitions_and_temporal_confirmation() -> None:
    engine = RoadRiskEngine(_make_config())
    conflict = [
        _det("Person", (450, 550, 550, 650), 1),   # center (0.50, 0.60) in danger zone
        _det("Car", (400, 580, 520, 680), 2),      # center (0.46, 0.63) in danger zone
    ]
    ped_only = [_det("Person", (450, 550, 550, 650), 1)]

    # Single-frame flicker must NOT trigger CAUTION or HIGH RISK
    f1 = engine.evaluate(conflict, FRAME_W, FRAME_H)
    assert f1.raw_level == RISK_LEVEL_HIGH
    assert f1.level == RISK_LEVEL_SAFE
    assert f1.pending_confirmation is True
    assert engine.evaluate([], FRAME_W, FRAME_H).level == RISK_LEVEL_SAFE

    # Escalate cleanly: frame 1 SAFE(pending) -> frame 2 CAUTION(pending HIGH) -> frame 3 HIGH RISK
    assert engine.evaluate(conflict, FRAME_W, FRAME_H).level == RISK_LEVEL_SAFE
    r_caut = engine.evaluate(conflict, FRAME_W, FRAME_H)
    assert r_caut.level == RISK_LEVEL_CAUTION and r_caut.pending_confirmation is True
    r_high = engine.evaluate(conflict, FRAME_W, FRAME_H)
    assert r_high.level == RISK_LEVEL_HIGH
    assert r_high.pedestrians_in_danger_zone == 1
    assert r_high.vehicles_in_danger_zone == 1
    assert r_high.active_conflict_pairs == ((1, 2),)
    assert "#1" in r_high.reason and "#2" in r_high.reason

    # Staying in conflict keeps pair count deduplicated
    events_at_high = r_high.risk_event_count
    for _ in range(4):
        hold = engine.evaluate(conflict, FRAME_W, FRAME_H)
        assert hold.level == RISK_LEVEL_HIGH
        assert hold.risk_event_count == events_at_high

    # Step down HIGH RISK -> CAUTION requires clear_confirm_frames (3) non-HIGH frames
    assert engine.evaluate(ped_only, FRAME_W, FRAME_H).level == RISK_LEVEL_HIGH
    assert engine.evaluate(ped_only, FRAME_W, FRAME_H).level == RISK_LEVEL_HIGH
    assert engine.evaluate(ped_only, FRAME_W, FRAME_H).level == RISK_LEVEL_CAUTION

    # Step down CAUTION -> SAFE requires clear_confirm_frames (3) empty frames
    assert engine.evaluate([], FRAME_W, FRAME_H).level == RISK_LEVEL_CAUTION
    assert engine.evaluate([], FRAME_W, FRAME_H).level == RISK_LEVEL_CAUTION
    r_safe = engine.evaluate([], FRAME_W, FRAME_H)
    assert r_safe.level == RISK_LEVEL_SAFE

    # Reset clears state & counters completely
    engine.reset()
    assert engine.current_level == RISK_LEVEL_SAFE
    assert engine.last_assessment.risk_event_count == 0


def _test_low_confidence_and_zone_drawing() -> None:
    cfg = _make_config()
    engine = RoadRiskEngine(cfg)
    # Low-confidence box below threshold is ignored
    low_conf = [_det("Person", (450, 550, 550, 650), 99, conf=0.10)]
    for _ in range(4):
        assert engine.evaluate(low_conf, FRAME_W, FRAME_H).level == RISK_LEVEL_SAFE

    # Zone drawing modifies pixels cleanly for SAFE/CAUTION/HIGH RISK
    base = np.zeros((360, 640, 3), dtype=np.uint8)
    for level in (RISK_LEVEL_SAFE, RISK_LEVEL_CAUTION, RISK_LEVEL_HIGH):
        drawn = draw_risk_zones(base, cfg, risk_level=level, inplace=False)
        assert not np.array_equal(drawn, base)
        assert drawn.shape == base.shape

    # Non-overlapping zones handle intersection() -> None gracefully
    disjoint_cfg = RiskConfig(
        crossing_zone=NormalizedZone(0.05, 0.05, 0.25, 0.25),
        approach_zone=NormalizedZone(0.75, 0.75, 0.95, 0.95),
    )
    assert disjoint_cfg.danger_zone is None
    disjoint_drawn = draw_risk_zones(base, disjoint_cfg, risk_level=RISK_LEVEL_SAFE, inplace=False)
    assert not np.array_equal(disjoint_drawn, base)


class _ConflictSpyDetector:
    def __init__(self) -> None:
        self.is_loaded = True
        self.reset_calls = 0

    def reset_tracker(self) -> None:
        self.reset_calls += 1

    def track(self, _frame_bgr, conf_threshold=0.25, persist=True):
        return [
            _det("Person", (120, 120, 170, 190), 5),  # center ~(0.45, 0.65) in danger zone
            _det("Car", (110, 130, 180, 195), 8),     # center ~(0.45, 0.68) in danger zone
        ]


class _FakeStModule:
    def __init__(self, state: dict) -> None:
        self.session_state = state


def _test_monitoring_loop_integration_and_ui() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        clip = Path(tmp) / "stage5_loop.mp4"
        _create_synthetic_video(clip, frames=10)
        meta = inspect_video(clip, display_name="stage5_loop.mp4")

        det = _ConflictSpyDetector()
        real_st = srs_app.st
        state = {
            "rm_video_path": str(clip),
            "rm_video_meta": meta,
            "rm_video_sig": (clip.name, clip.stat().st_size),
            "rm_state": srs_app.MONITOR_IDLE,
            "rm_capture": None,
            "rm_next_frame_idx": 0,
            "rm_video_fps": None,
            "rm_session_stats": TrackSessionStats(),
            "rm_risk_engine": RoadRiskEngine(_make_config()),
            "rm_last_risk": default_risk_assessment(),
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
        srs_app.st = _FakeStModule(state)
        try:
            srs_app._handle_start_monitoring(detector=det)
            # 3 frames confirm HIGH RISK inside monitoring loop
            for _ in range(3):
                out = srs_app._run_monitoring_step(det, meta, True, 2, 0.25)
                assert out["status"] == "processed"

            assert state["rm_last_risk"].level == RISK_LEVEL_HIGH
            assert state["rm_last_risk"].pedestrians_in_danger_zone == 1
            assert state["rm_last_risk"].vehicles_in_danger_zone == 1
            assert isinstance(state["rm_last_frame_jpeg"], bytes)
            assert "HIGH RISK" in state["rm_last_frame_caption"]

            # Pause & Resume preserves risk engine state and event count
            events_before_pause = state["rm_last_risk"].risk_event_count
            srs_app._handle_pause_or_resume()
            assert state["rm_state"] == srs_app.MONITOR_PAUSED
            assert state["rm_risk_engine"].current_level == RISK_LEVEL_HIGH
            srs_app._handle_pause_or_resume()
            assert state["rm_state"] == srs_app.MONITOR_RUNNING
            srs_app._run_monitoring_step(det, meta, True, 2, 0.25)
            assert state["rm_last_risk"].level == RISK_LEVEL_HIGH
            assert state["rm_last_risk"].risk_event_count == events_before_pause

            srs_app._handle_stop_monitoring()
            assert state["rm_state"] == srs_app.MONITOR_STOPPED
        finally:
            srs_app._release_active_capture()
            srs_app.st = real_st

        # Verify Streamlit UI renders risk panel cleanly & keeps removed controls absent
        at = AppTest.from_file(str(PROJECT_ROOT / "app.py"))
        at.session_state["rm_video_path"] = str(clip)
        at.session_state["rm_video_meta"] = meta
        at.session_state["rm_state"] = srs_app.MONITOR_IDLE
        at.run(timeout=45)
        assert not at.exception, at.exception
        assert "rm_show_track_ids" not in [t.key for t in at.toggle]
        assert "rm_update_interval" not in [s.key for s in at.slider]
        assert "rm_adaptive_pacing" not in [t.key for t in at.toggle]

        # All 4 navigation pages remain functional
        for page in ("Risk Detection", "Hazard Reporting", "Rider Alerts", "Road Monitoring"):
            at.sidebar.button(key=f"nav_btn_{page}").click().run(timeout=30)
            assert not at.exception, f"Exception on {page}: {at.exception}"


def main() -> None:
    _test_safe_and_empty_scenarios()
    _test_pedestrian_and_vehicle_zones_with_dedup()
    _test_conflict_transitions_and_temporal_confirmation()
    _test_low_confidence_and_zone_drawing()
    _test_monitoring_loop_integration_and_ui()
    print("Stage 5 checks PASSED:")
    print("  - Safe & empty detection scenarios produce SAFE with zero fake events")
    print("  - Pedestrian crossing zone & vehicle approach zone trigger CAUTION cleanly")
    print("  - Simultaneous pedestrian-vehicle danger-zone overlap triggers HIGH RISK")
    print("  - Temporal confirmation & hysteresis reduce false warnings & flicker")
    print("  - Persistent tracking ID deduplication prevents per-frame event inflation")
    print("  - Zone overlay drawing verified (including disjoint non-overlapping zones)")
    print("  - Road Monitoring loop & Pause/Resume integration verified")
    print("  - All 4 navigation pages verified without removed toggle/interval controls")


if __name__ == "__main__":
    main()
