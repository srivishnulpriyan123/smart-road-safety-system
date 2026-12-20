"""Stage 7 verification script for the GPS-Based Rider Alert System.

Run from project root:
    python tests/check_stage7.py

Uses temporary SQLite databases so real data under `data/` is never polluted.
"""

from pathlib import Path
import sys
import tempfile

from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    ALERT_LEVEL_CAUTION,
    ALERT_LEVEL_HIGH,
    ALERT_LEVEL_SAFE,
    ALERT_LEVEL_WARNING,
    HAZARD_STATUS_PENDING,
    HAZARD_STATUS_RESOLVED,
    HAZARD_STATUS_VERIFIED,
)
from src.database import create_hazard_report, list_hazard_reports, update_hazard_status  # noqa: E402
from src.geo_utils import (  # noqa: E402
    GeoValidationError,
    RiderAlertTracker,
    build_rider_alert_map,
    classify_proximity_alert,
    find_nearby_hazards,
    format_distance,
    haversine_distance_meters,
    offset_coordinates_north,
)

BASE_LAT, BASE_LON = 12.9716, 77.5946


def _expect_geo_error(fn, label: str) -> None:
    try:
        fn()
    except GeoValidationError:
        return
    raise AssertionError(f"Expected GeoValidationError for: {label}")


def _test_haversine_and_thresholds() -> None:
    assert haversine_distance_meters(BASE_LAT, BASE_LON, BASE_LAT, BASE_LON) == 0.0

    lat_100, lon_100 = offset_coordinates_north(BASE_LAT, BASE_LON, 100.0)
    dist_100 = haversine_distance_meters(BASE_LAT, BASE_LON, lat_100, lon_100)
    assert 98.0 <= dist_100 <= 102.0, f"Expected ~100 m, got {dist_100}"

    lat_1000, lon_1000 = offset_coordinates_north(BASE_LAT, BASE_LON, 1000.0)
    dist_1000 = haversine_distance_meters(BASE_LAT, BASE_LON, lat_1000, lon_1000)
    assert 990.0 <= dist_1000 <= 1010.0, f"Expected ~1000 m, got {dist_1000}"

    # Invalid coordinates rejected
    _expect_geo_error(lambda: haversine_distance_meters(95.0, 77.0, BASE_LAT, BASE_LON), "lat > 90")
    _expect_geo_error(lambda: haversine_distance_meters(BASE_LAT, 185.0, BASE_LAT, BASE_LON), "lon > 180")
    _expect_geo_error(lambda: haversine_distance_meters(None, BASE_LON, BASE_LAT, BASE_LON), "None lat")
    _expect_geo_error(lambda: haversine_distance_meters(float("nan"), BASE_LON, BASE_LAT, BASE_LON), "NaN lat")

    # Alert thresholds
    assert classify_proximity_alert(50.0) == ALERT_LEVEL_HIGH
    assert classify_proximity_alert(100.0) == ALERT_LEVEL_HIGH
    assert classify_proximity_alert(100.1) == ALERT_LEVEL_WARNING
    assert classify_proximity_alert(300.0) == ALERT_LEVEL_WARNING
    assert classify_proximity_alert(300.1) == ALERT_LEVEL_CAUTION
    assert classify_proximity_alert(500.0) == ALERT_LEVEL_CAUTION
    assert classify_proximity_alert(500.1) == ALERT_LEVEL_SAFE

    assert format_distance(85.4) == "85 m"
    assert format_distance(1250.0) == "1.25 km"


def _test_nearby_filtering_sorting_and_empty_db() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        db_file = Path(tmp) / "stage7.db"

        # Empty DB handled cleanly
        empty_nearby = find_nearby_hazards(BASE_LAT, BASE_LON, list_hazard_reports(db_path=db_file))
        assert empty_nearby == []

        # Create hazards at 60m (Pending), 220m (Verified), 420m (Pending),
        # 20m (Resolved -> MUST be excluded), 800m (too far), and one with NO coordinates.
        def _pt(m):
            return offset_coordinates_north(BASE_LAT, BASE_LON, m)

        id_60 = create_hazard_report(
            "Pothole", "Close pothole", "Near lane", latitude=_pt(60)[0], longitude=_pt(60)[1], db_path=db_file
        )
        id_220 = create_hazard_report(
            "Damaged road", "Cracked tarmac", "Mid range", latitude=_pt(220)[0], longitude=_pt(220)[1], db_path=db_file
        )
        update_hazard_status(id_220, HAZARD_STATUS_VERIFIED, db_path=db_file)
        id_420 = create_hazard_report(
            "Fallen object", "Branch on shoulder", "Caution range", latitude=_pt(420)[0], longitude=_pt(420)[1], db_path=db_file
        )
        id_resolved = create_hazard_report(
            "Road obstruction", "Already cleared", "Should exclude", latitude=_pt(20)[0], longitude=_pt(20)[1], db_path=db_file
        )
        update_hazard_status(id_resolved, HAZARD_STATUS_RESOLVED, db_path=db_file)
        create_hazard_report(
            "Other", "Far hazard", "Outside radius", latitude=_pt(800)[0], longitude=_pt(800)[1], db_path=db_file
        )
        create_hazard_report(
            "Pothole", "No coords", "Must be skipped safely", latitude="", longitude="", db_path=db_file
        )

        reports = list_hazard_reports(db_path=db_file)
        nearby = find_nearby_hazards(BASE_LAT, BASE_LON, reports)

        # Sorted nearest first, Resolved / far / no-coord excluded
        assert [h["id"] for h in nearby] == [id_60, id_220, id_420]
        assert nearby[0]["alert_level"] == ALERT_LEVEL_HIGH
        assert nearby[0]["status"] == HAZARD_STATUS_PENDING
        assert nearby[1]["alert_level"] == ALERT_LEVEL_WARNING
        assert nearby[1]["status"] == HAZARD_STATUS_VERIFIED
        assert nearby[2]["alert_level"] == ALERT_LEVEL_CAUTION
        assert nearby[0]["distance_m"] < nearby[1]["distance_m"] < nearby[2]["distance_m"]

        # Map generation works with nearby hazards & returns None for invalid rider coords
        rmap = build_rider_alert_map(BASE_LAT, BASE_LON, nearby, location_source="Demo Data (Not Real GPS)")
        assert rmap is not None
        assert build_rider_alert_map(999.0, BASE_LON, nearby) is None

        # Invalid rider coords rejected by find_nearby_hazards
        _expect_geo_error(lambda: find_nearby_hazards("bad", BASE_LON, reports), "invalid rider coords")


def _test_duplicate_suppression_escalation_and_reactivation() -> None:
    tracker = RiderAlertTracker(cooldown_seconds=60.0)
    h_caution = [
        {
            "id": 42,
            "hazard_type": "Pothole",
            "title": "Junction pothole",
            "status": HAZARD_STATUS_PENDING,
            "distance_m": 400.0,
            "alert_level": ALERT_LEVEL_CAUTION,
        }
    ]
    h_high = [{**h_caution[0], "distance_m": 70.0, "alert_level": ALERT_LEVEL_HIGH}]

    # 1. First entry emits CAUTION
    em1 = tracker.evaluate(h_caution, now_ts=100.0)
    assert len(em1) == 1 and em1[0].level == ALERT_LEVEL_CAUTION
    assert "within 400 m" in em1[0].message
    assert "approaching" not in em1[0].message.lower()

    # 2. Same hazard within cooldown at same level -> suppressed
    assert tracker.evaluate(h_caution, now_ts=110.0) == []

    # 3. Escalation CAUTION -> HIGH ALERT emits immediately
    em_esc = tracker.evaluate(h_high, now_ts=115.0)
    assert len(em_esc) == 1 and em_esc[0].level == ALERT_LEVEL_HIGH

    # 4. Same HIGH ALERT suppressed during cooldown
    assert tracker.evaluate(h_high, now_ts=120.0) == []

    # 5. Rider moves away -> hazard cleared from active tracking
    assert tracker.evaluate([], now_ts=125.0) == []
    assert tracker.active_hazard_ids == []

    # 6. Rider returns near the same hazard -> REACTIVATES alert immediately (even before 60s!)
    em_ret = tracker.evaluate(h_caution, now_ts=130.0)
    assert len(em_ret) == 1 and em_ret[0].hazard_id == 42

    # 7. After cooldown expires while remaining in range -> re-emits
    assert tracker.evaluate(h_caution, now_ts=150.0) == []
    em_cd = tracker.evaluate(h_caution, now_ts=195.0)
    assert len(em_cd) == 1 and em_cd[0].hazard_id == 42


def _test_streamlit_rider_alerts_ui() -> None:
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py")).run(timeout=45)
    assert not at.exception, at.exception

    # Visit all 4 pages cleanly
    for page in ("Rider Alerts", "Hazard Reporting", "Risk Detection", "Road Monitoring", "Rider Alerts"):
        at.sidebar.button(key=f"nav_btn_{page}").click().run(timeout=30)
        assert not at.exception, f"Exception on {page}: {at.exception}"

    # Switch between Manual, Browser GPS, and Demo Location modes cleanly
    for mode in ("Manual Coordinates", "Browser GPS (Device)", "Demo Location (Test Only)"):
        at.radio(key="ra_loc_mode").set_value(mode).run(timeout=30)
        assert not at.exception, f"Exception in mode {mode}: {at.exception}"

    # Enter invalid manual coordinates -> graceful error banner, no crash
    at.radio(key="ra_loc_mode").set_value("Manual Coordinates").run(timeout=30)
    at.text_input(key="ra_manual_lat").set_value("95.0").run(timeout=30)
    at.text_input(key="ra_manual_lon").set_value("77.5946").run(timeout=30)
    assert not at.exception, at.exception
    assert len(at.error) >= 1, "Expected graceful error for out-of-range latitude."


def main() -> None:
    _test_haversine_and_thresholds()
    _test_nearby_filtering_sorting_and_empty_db()
    _test_duplicate_suppression_escalation_and_reactivation()
    _test_streamlit_rider_alerts_ui()
    print("Stage 7 checks PASSED:")
    print("  - Haversine distance calculations & invalid coordinate rejections verified")
    print("  - All 3 thresholds (100m HIGH ALERT / 300m WARNING / 500m CAUTION) verified")
    print("  - Pending & Verified included; Resolved, far, and coord-less reports excluded")
    print("  - Nearest-first sorting & empty DB handling verified")
    print("  - Duplicate alert suppression, escalation, cooldown & move-away reactivation verified")
    print("  - Folium rider proximity map generation verified")
    print("  - Rider Alerts UI modes (Manual / Browser GPS / Demo) & all 4 pages verified")


if __name__ == "__main__":
    main()
