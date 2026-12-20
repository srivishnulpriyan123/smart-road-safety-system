"""Smart Road Safety System - Stage 4 Streamlit Dashboard.

Run with:
    streamlit run app.py
"""

from datetime import datetime
from pathlib import Path
import time

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src.config import (
    ACTIVE_ALERT_STATUSES,
    ALERT_CAUTION_RADIUS_M,
    ALERT_COOLDOWN_SECONDS,
    ALERT_HIGH_RADIUS_M,
    ALERT_LEVEL_CAUTION,
    ALERT_LEVEL_HIGH,
    ALERT_LEVEL_SAFE,
    ALERT_LEVEL_WARNING,
    ALERT_WARNING_RADIUS_M,
    API_BASE_URL,
    APP_STAGE,
    APP_SUBTITLE,
    APP_TITLE,
    BADGE_AI,
    BADGE_EXPERIMENTAL,
    BADGE_OPENCV,
    BADGE_PLACEHOLDER,
    BADGE_SIMULATED,
    DB_PATH,
    DEFAULT_APPROACH_ZONE,
    DEFAULT_CROSSING_ZONE,
    DEMO_LOCATION_LAT,
    DEMO_LOCATION_LON,
    DISPLAY_JPEG_QUALITY,
    DISPLAY_MAX_WIDTH,
    HAZARD_CATEGORIES,
    HAZARD_STATUS_PENDING,
    HAZARD_STATUSES,
    IS_STREAMLIT_CLOUD,
    MAX_IMAGE_SIZE_MB,
    MAX_VIDEO_UPLOAD_MB,
    NAV_SECTIONS,
    POTHOLE_MODEL_FILENAME,
    PRIMARY_MODEL_PATH,
    PRIMARY_YOLO_MODEL,
    RISK_CAUTION,
    RISK_CLEAR_FRAMES,
    RISK_CONFIRM_FRAMES_CAUTION,
    RISK_CONFIRM_FRAMES_HIGH,
    RISK_DANGER,
    RISK_LEVEL_CAUTION,
    RISK_LEVEL_HIGH,
    RISK_LEVEL_SAFE,
    RISK_META,
    RISK_SAFE,
    STORAGE_BACKEND,
    SUPPORTED_IMAGE_EXTENSIONS,
    SUPPORTED_VIDEO_EXTENSIONS,
    TARGET_TRAFFIC_CLASSES,
    VIDEO_SOURCES,
    YOLO_CONFIDENCE_THRESHOLD,
    ensure_directories,
)
from src.api_client import APIClientError, BackendAPIClient
from src.cloud_runtime import (
    cloud_create_hazard_report,
    cloud_delete_hazard_photo,
    cloud_get_hazard_counts,
    cloud_get_hazard_report,
    cloud_list_hazards,
    cloud_load_hazard_photo_bytes,
    cloud_save_hazard_photo,
    cloud_update_hazard_status,
    is_cloud_db_configured,
    is_cloud_s3_configured,
)
from src.database import (
    HazardValidationError,
    create_hazard_report,
    get_database_status,
    get_hazard_counts,
    get_hazard_report,
    init_database,
    list_hazard_reports,
    resolve_hazard_image_path,
    save_hazard_image,
    update_hazard_status,
)
from src.detector import (
    DetectionError,
    SUPPORTED_DISPLAY_CLASSES,
    TrackSessionStats,
    TrackingError,
    YOLOTrafficDetector,
    annotate_detections,
    get_model_availability,
    get_planned_supported_sources,
)
from src.geo_utils import (
    ALERT_LEVEL_STYLES,
    GeoValidationError,
    RiderAlertTracker,
    build_hazard_map,
    build_map_markers,
    build_rider_alert_map,
    find_nearby_hazards,
    format_distance,
    has_valid_coordinates,
    offset_coordinates_north,
    parse_optional_coordinates,
)
from src.risk_engine import (
    NormalizedZone,
    RISK_LEVEL_STYLES,
    RiskAssessment,
    RiskConfig,
    RoadRiskEngine,
    default_risk_assessment,
    draw_risk_zones,
    get_risk_module_specs,
)
from src.ui_components import (
    badge_html,
    build_kpi_grid_html,
    icon_svg,
    inject_custom_css,
    render_footer_disclaimer,
    render_hero,
    render_kpi_card,
    render_page_header,
    render_placeholder_panel,
)
from src.video_processor import (
    VideoProcessingError,
    cleanup_stale_temp_videos,
    compute_processing_metrics,
    encode_bgr_jpeg,
    format_timestamp,
    inspect_video,
    open_video_capture,
    read_next_stepped_frame_jpeg,
    register_active_video,
    remove_temp_video,
    save_uploaded_video,
    unregister_active_video,
)


def _use_api_backend() -> bool:
    """Return True when Streamlit is configured to use the central FastAPI backend."""
    return bool(API_BASE_URL)


def _use_cloud_db() -> bool:
    """Return True when a non-SQLite DATABASE_URL is configured without API_BASE_URL."""
    return (not _use_api_backend()) and is_cloud_db_configured()


def _get_api_client() -> BackendAPIClient:
    return BackendAPIClient(API_BASE_URL)


def _handle_api_auth_expiry(exc: APIClientError) -> None:
    """Clear stale session credentials when the backend reports 401."""
    if getattr(exc, "status_code", None) == 401:
        st.session_state.pop("auth_token", None)
        st.session_state.pop("auth_user", None)


def bootstrap_runtime() -> dict:
    """Bootstrap runtime cleanly: FastAPI when API_BASE_URL is set, else local SQLite."""
    ensure_directories()
    cleanup_stale_temp_videos()
    if _use_api_backend():
        api = _get_api_client()
        try:
            api.health()
            counts = api.get_hazard_counts()
            return {
                "initialized": True,
                "mode": "api",
                "path": API_BASE_URL,
                "record_count": int(counts["total"]),
                "error": None,
            }
        except APIClientError as exc:
            return {
                "initialized": False,
                "mode": "api",
                "path": API_BASE_URL,
                "record_count": 0,
                "error": str(exc),
            }
    if _use_cloud_db():
        try:
            counts = cloud_get_hazard_counts()
            return {
                "initialized": True,
                "mode": "cloud_db",
                "path": "PostgreSQL",
                "record_count": int(counts["total"]),
                "error": None,
            }
        except Exception as exc:
            return {
                "initialized": False,
                "mode": "cloud_db",
                "path": "PostgreSQL",
                "record_count": 0,
                "error": str(exc),
            }
    init_database(DB_PATH)
    status = get_database_status(DB_PATH)
    status["mode"] = "cloud_demo" if IS_STREAMLIT_CLOUD else "local"
    status["error"] = None
    return status


@st.cache_resource(show_spinner="Loading YOLO11n model (cached once)...")
def get_cached_yolo_detector(model_path_str: str) -> YOLOTrafficDetector:
    """Load the pretrained YOLO11n model once and reuse it across reruns and frames."""
    detector = YOLOTrafficDetector(model_path=Path(model_path_str))
    detector.load_model(allow_download=True)
    return detector


def try_get_yolo_detector() -> tuple:
    """Safely retrieve the cached YOLO detector without crashing the dashboard."""
    try:
        detector = get_cached_yolo_detector(str(PRIMARY_MODEL_PATH))
        return detector, None
    except DetectionError as exc:
        return None, str(exc)
    except Exception as exc:
        return None, f"Unexpected error loading YOLO model: {exc}"


NAV_ICONS = {
    "Road Monitoring": ":material/videocam:",
    "Risk Detection": ":material/warning:",
    "Hazard Reporting": ":material/location_on:",
    "Rider Alerts": ":material/notifications_active:",
}

_BRAND_SHIELD_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" '
    'fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" '
    'stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>'
    '<path d="m9 12 2 2 4-4"/></svg>'
)


def _select_nav_page(target_page: str) -> None:
    """Callback updating the active sidebar page before buttons re-render."""
    if target_page in NAV_SECTIONS:
        st.session_state["nav_section"] = target_page


def render_sidebar(db_status: dict, primary_loaded: bool) -> str:
    """Render clean clickable sidebar navigation (no radio buttons)."""
    st.session_state.setdefault("nav_section", NAV_SECTIONS[0])
    active_page = st.session_state["nav_section"]
    if active_page not in NAV_SECTIONS:
        active_page = NAV_SECTIONS[0]
        st.session_state["nav_section"] = active_page

    with st.sidebar:
        st.markdown(
            f"""
            <div class="srs-brand">
                <div class="srs-brand-icon">{_BRAND_SHIELD_SVG}</div>
                <div>
                    <div style="font-size:0.97rem;font-weight:700;line-height:1.2;">{APP_TITLE}</div>
                    <div style="font-size:0.73rem;opacity:0.72;margin-top:0.1rem;">Safety Dashboard</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.divider()

        st.caption("NAVIGATION")
        for section in NAV_SECTIONS:
            is_active = section == active_page
            st.button(
                section,
                key=f"nav_btn_{section}",
                icon=NAV_ICONS.get(section),
                icon_position="left",
                type="primary" if is_active else "tertiary",
                width="stretch",
                on_click=_select_nav_page,
                args=(section,),
            )

        st.divider()
        st.caption("SYSTEM READINESS")
        models = get_model_availability(primary_loaded=primary_loaded)
        traffic_status = "Loaded + ByteTrack" if models.primary_model_active else "Standby (lazy)"
        db_dot = "#16a34a" if db_status["initialized"] else "#dc2626"
        ai_dot = "#16a34a" if models.primary_model_active else "#d97706"
        pothole_dot = "#d97706" if models.pothole_model_present else "#64748b"
        pothole_text = "File found" if models.pothole_model_present else "Separate"

        mode = db_status.get("mode", "local")
        db_label = (
            "Backend API"
            if mode == "api"
            else ("Cloud DB" if mode == "cloud_db" else ("Demo DB" if mode == "cloud_demo" else "Database"))
        )
        if mode == "api":
            db_text = f"Connected ({db_status['record_count']})" if db_status["initialized"] else "Unreachable"
        elif mode == "cloud_db":
            db_text = f"PostgreSQL ({db_status['record_count']})" if db_status["initialized"] else "Error"
        elif mode == "cloud_demo":
            db_text = f"Ephemeral ({db_status['record_count']})"
        else:
            db_text = f"{'Ready' if db_status['initialized'] else 'Missing'} ({db_status['record_count']})"

        if mode == "api":
            storage_text = "S3 / API"
        elif mode == "cloud_db":
            storage_text = "S3" if is_cloud_s3_configured() else "No S3"
        elif mode == "cloud_demo":
            storage_text = "Ephemeral"
        else:
            storage_text = STORAGE_BACKEND.upper()

        st.markdown(
            f"""
            <div class="srs-sidebar-card">
                <div class="srs-readiness-row">
                    <span><span class="srs-status-dot" style="background:{db_dot};"></span>{db_label}</span>
                    <strong>{db_text}</strong>
                </div>
                <div class="srs-readiness-row">
                    <span><span class="srs-status-dot" style="background:{ai_dot};"></span>{models.primary_model_name}</span>
                    <strong>{traffic_status}</strong>
                </div>
                <div class="srs-readiness-row">
                    <span><span class="srs-status-dot" style="background:#16a34a;"></span>Video</span>
                    <strong>OpenCV Active</strong>
                </div>
                <div class="srs-readiness-row">
                    <span><span class="srs-status-dot" style="background:{pothole_dot};"></span>Pothole AI</span>
                    <strong>{pothole_text}</strong>
                </div>
                <div class="srs-readiness-row">
                    <span><span class="srs-status-dot" style="background:#2563EB;"></span>Storage</span>
                    <strong>{storage_text}</strong>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Stage 8.4/8.5/8.7 account panel (connects to FastAPI when API_BASE_URL is set).
        with st.expander("Account & Security", expanded=False):
            user_info = st.session_state.get("auth_user")
            if user_info:
                st.caption(f"Signed in as **{user_info.get('full_name') or user_info.get('email')}** (`{user_info.get('role')}`)")
                if st.button("Sign out", key="sidebar_logout_btn", width="stretch"):
                    token = st.session_state.get("auth_token")
                    if _use_api_backend() and token:
                        try:
                            _get_api_client().logout(token)
                        except APIClientError:
                            pass
                    st.session_state.pop("auth_token", None)
                    st.session_state.pop("auth_user", None)
                    st.rerun()
            elif _use_api_backend():
                auth_tab_in, auth_tab_reg = st.tabs(["Sign in", "Register"])
                with auth_tab_in:
                    auth_email = st.text_input("Email", key="sidebar_auth_email", placeholder="you@example.com")
                    auth_pw = st.text_input("Password", type="password", key="sidebar_auth_pw")
                    if st.button("Sign in via API", key="sidebar_login_btn", width="stretch"):
                        try:
                            res = _get_api_client().login(auth_email, auth_pw)
                            st.session_state["auth_token"] = res.get("access_token")
                            st.session_state["auth_user"] = res.get("user")
                            st.rerun()
                        except APIClientError as exc:
                            st.error(str(exc))
                with auth_tab_reg:
                    reg_name = st.text_input(
                        "Full name",
                        key="sidebar_reg_name",
                        placeholder="Your name",
                    )
                    reg_email = st.text_input(
                        "Email address",
                        key="sidebar_reg_email",
                        placeholder="you@example.com",
                    )
                    reg_pw = st.text_input(
                        "Password (8+ chars, letters & numbers)",
                        type="password",
                        key="sidebar_reg_pw",
                    )
                    reg_pw_confirm = st.text_input(
                        "Confirm password",
                        type="password",
                        key="sidebar_reg_pw_confirm",
                    )
                    if st.button(
                        "Register",
                        key="sidebar_register_btn",
                        type="primary",
                        width="stretch",
                    ):
                        if not reg_name.strip():
                            st.error("Please enter your full name.")
                        elif not reg_email.strip():
                            st.error("Please enter your email address.")
                        elif reg_pw != reg_pw_confirm:
                            st.error("Password and confirmation password do not match.")
                        else:
                            try:
                                res = _get_api_client().register(
                                    email=reg_email.strip(),
                                    full_name=reg_name.strip(),
                                    password=reg_pw,
                                    confirm_password=reg_pw_confirm,
                                )
                                st.session_state["auth_token"] = res.get("access_token")
                                st.session_state["auth_user"] = res.get("user")
                                for key in ("sidebar_reg_pw", "sidebar_reg_pw_confirm"):
                                    st.session_state.pop(key, None)
                                st.rerun()
                            except APIClientError as exc:
                                st.error(str(exc))
            else:
                if IS_STREAMLIT_CLOUD:
                    st.info(
                        "Running in **Cloud Demo Mode** without a FastAPI backend (`API_BASE_URL`). "
                        "Multi-user login, JWT sessions, and background video workers are disabled."
                    )
                else:
                    st.caption(
                    "Running in **local standalone mode**. Set `API_BASE_URL` to enable "
                    "multi-user JWT login and RBAC via FastAPI."
                )

        st.divider()
        st.caption("LABEL LEGEND")
        st.markdown(
            f"<div style='display:flex;flex-wrap:wrap;gap:0.35rem;'>"
            f"{badge_html(BADGE_OPENCV)}"
            f"{badge_html(BADGE_AI)}"
            f"{badge_html(BADGE_EXPERIMENTAL)}"
            f"{badge_html(BADGE_SIMULATED)}"
            f"{badge_html(BADGE_PLACEHOLDER)}"
            f"</div>",
            unsafe_allow_html=True,
        )

    return active_page


def _empty_class_counts() -> dict:
    """Return zeroed per-class counts for supported COCO classes."""
    return {label: 0 for label in SUPPORTED_DISPLAY_CLASSES}


def _build_counts_html(
    current_tracked: dict,
    unique_by_class: dict,
    source_label: str,
) -> str:
    """Render a lightweight, zero-jitter HTML table for live fragment updates."""
    rows_html = []
    for cls_name in SUPPORTED_DISPLAY_CLASSES:
        cur_val = int(current_tracked.get(cls_name, 0))
        uniq_val = int(unique_by_class.get(cls_name, 0))
        rows_html.append(
            f"<tr>"
            f"<td>{cls_name}</td>"
            f"<td class='srs-counts-num'>{cur_val}</td>"
            f"<td class='srs-counts-num'>{uniq_val}</td>"
            f"<td style='opacity:0.8;font-size:0.8rem;'>{source_label}</td>"
            f"</tr>"
        )
    return (
        "<table class='srs-counts-table'>"
        "<thead><tr>"
        "<th>Class</th>"
        "<th style='text-align:right;'>Tracked Now</th>"
        "<th style='text-align:right;'>Unique IDs*</th>"
        "<th>Source</th>"
        "</tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody>"
        "</table>"
    )


MONITOR_IDLE = "idle"
MONITOR_RUNNING = "running"
MONITOR_PAUSED = "paused"
MONITOR_STOPPED = "stopped"
MONITOR_COMPLETED = "completed"

_MONITOR_LABELS = {
    MONITOR_IDLE: "Idle",
    MONITOR_RUNNING: "Running",
    MONITOR_PAUSED: "Paused",
    MONITOR_STOPPED: "Stopped",
    MONITOR_COMPLETED: "Completed",
}


def get_monitoring_button_states(state: str) -> dict:
    """Return deterministic Start / Pause-Resume / Stop button states."""
    is_running = state == MONITOR_RUNNING
    is_paused = state == MONITOR_PAUSED
    is_active = is_running or is_paused
    return {
        "start_disabled": is_active,
        "pause_disabled": not is_active,
        "pause_label": "Resume Monitoring" if is_paused else "Pause Monitoring",
        "stop_disabled": not is_active,
        "label": _MONITOR_LABELS.get(state, "Idle"),
    }


def _release_active_capture() -> None:
    """Safely release the persistent OpenCV capture handle stored in session state."""
    cap = st.session_state.get("rm_capture")
    if cap is not None:
        try:
            cap.release()
        except Exception:
            pass
    st.session_state["rm_capture"] = None


def _build_risk_banner_html(assessment: RiskAssessment) -> str:
    """Render a crisp, theme-safe risk-status banner with left severity accent."""
    style = RISK_LEVEL_STYLES.get(assessment.level, RISK_LEVEL_STYLES[RISK_LEVEL_SAFE])
    svg_name = "shield" if assessment.level == RISK_LEVEL_SAFE else "alert"
    return (
        f"<div class='srs-risk-banner' style='"
        f"background:linear-gradient(120deg,{style['bg']},var(--secondary-background-color) 76%);"
        f"border:1px solid {style['border']};"
        f"border-left:5px solid {style['color']};'>"
        f"<div style='display:flex;justify-content:space-between;align-items:center;gap:0.5rem;'>"
        f"<span style='display:inline-flex;align-items:center;gap:0.35rem;font-size:0.72rem;"
        f"font-weight:700;text-transform:uppercase;letter-spacing:0.05em;color:{style['color']};'>"
        f"{icon_svg(svg_name, 14)} Road Risk Status</span>"
        f"<span class='srs-pill' style='color:{style['color']};background:{style['bg']};"
        f"border:1px solid {style['border']};'>Image-based zones</span>"
        f"</div>"
        f"<div style='font-size:1.38rem;font-weight:800;color:{style['color']};margin:0.18rem 0;'>"
        f"{assessment.level}</div>"
        f"<div style='font-size:0.86rem;line-height:1.42;opacity:0.92;'>{assessment.reason}</div>"
        f"</div>"
    )


def _ensure_rm_session_defaults() -> None:
    """Initialize all Road Monitoring session state keys once."""
    defaults = {
        "rm_video_path": None,
        "rm_video_meta": None,
        "rm_video_sig": None,
        "rm_state": MONITOR_IDLE,
        "rm_capture": None,
        "rm_next_frame_idx": 0,
        "rm_video_fps": None,
        "rm_session_stats": TrackSessionStats(),
        "rm_risk_engine": RoadRiskEngine(),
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
        "rm_progress_text": "Ready to monitor frames with OpenCV + YOLO11n + ByteTrack.",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _clear_metrics_and_preview() -> None:
    """Reset tracking stats, risk engine, frame cursor, and preview state for a fresh run."""
    stats = st.session_state.get("rm_session_stats")
    if isinstance(stats, TrackSessionStats):
        stats.reset()
    else:
        st.session_state["rm_session_stats"] = TrackSessionStats()
    risk_engine = st.session_state.get("rm_risk_engine")
    if isinstance(risk_engine, RoadRiskEngine):
        risk_engine.reset()
    else:
        st.session_state["rm_risk_engine"] = RoadRiskEngine()
    st.session_state["rm_last_risk"] = default_risk_assessment()
    st.session_state["rm_next_frame_idx"] = 0
    st.session_state["rm_last_summary"] = None
    st.session_state["rm_error"] = None
    st.session_state["rm_last_frame_jpeg"] = None
    st.session_state["rm_last_frame_caption"] = ""
    st.session_state["rm_last_frame_index"] = 0
    st.session_state["rm_last_timestamp"] = 0.0
    st.session_state["rm_last_frame_tracked"] = 0
    st.session_state["rm_last_ms_per_frame"] = 0.0
    st.session_state["rm_last_fps"] = 0.0
    st.session_state["rm_last_timings"] = None
    st.session_state["rm_step_in_progress"] = False
    st.session_state["rm_progress_pct"] = 0
    st.session_state["rm_progress_text"] = "Ready to monitor frames with OpenCV + YOLO11n + ByteTrack."


def _reset_session_tracker(detector: YOLOTrafficDetector | None = None, create_new: bool = False) -> None:
    """Reset only THIS user session's ByteTrack tracker without affecting other users."""
    if detector is not None and hasattr(detector, "create_session_tracker"):
        existing = st.session_state.get("rm_session_tracker")
        if existing is not None:
            existing.reset()
        elif create_new:
            st.session_state["rm_session_tracker"] = detector.create_session_tracker()
        return
    if detector is not None:
        detector.reset_tracker()


def _reset_road_monitoring_video(detector: YOLOTrafficDetector | None = None) -> None:
    """Clean up staged upload, release capture, reset session ByteTrack, and clear metrics."""
    _release_active_capture()
    remove_temp_video(st.session_state.get("rm_video_path"))
    _reset_session_tracker(detector=detector, create_new=False)
    st.session_state["rm_video_path"] = None
    st.session_state["rm_video_meta"] = None
    st.session_state["rm_video_sig"] = None
    st.session_state["rm_video_fps"] = None
    st.session_state["rm_state"] = MONITOR_IDLE
    _clear_metrics_and_preview()


def _handle_start_monitoring(detector: YOLOTrafficDetector | None = None) -> None:
    """Callback: explicitly start a new monitoring session before buttons render."""
    _release_active_capture()
    video_path_str = st.session_state.get("rm_video_path")
    video_meta = st.session_state.get("rm_video_meta")
    if not video_path_str or video_meta is None:
        st.session_state["rm_state"] = MONITOR_IDLE
        st.session_state["rm_error"] = "Please upload a valid video before starting monitoring."
        return

    try:
        register_active_video(video_path_str)
        cap = open_video_capture(Path(video_path_str))
    except VideoProcessingError as exc:
        st.session_state["rm_state"] = MONITOR_IDLE
        st.session_state["rm_error"] = str(exc)
        return
    except Exception as exc:
        st.session_state["rm_state"] = MONITOR_IDLE
        st.session_state["rm_error"] = f"Unexpected error opening video: {exc}"
        return

    # Reset ONLY this session's ByteTrack tracker when starting a new session
    # (never during Pause/Resume and never affecting other users).
    if detector is not None and detector.is_loaded:
        _reset_session_tracker(detector=detector, create_new=True)
    _clear_metrics_and_preview()
    st.session_state["rm_capture"] = cap
    st.session_state["rm_video_fps"] = video_meta.fps
    st.session_state["rm_state"] = MONITOR_RUNNING
    st.session_state["rm_progress_text"] = "Starting video monitoring..."


def _handle_pause_or_resume() -> None:
    """Callback: toggle safely between running and paused without releasing capture."""
    state = st.session_state.get("rm_state")
    st.session_state["rm_step_in_progress"] = False
    if state == MONITOR_RUNNING:
        # Preserve VideoCapture, frame cursor, ByteTrack state, and all metrics.
        st.session_state["rm_state"] = MONITOR_PAUSED
        st.session_state["rm_last_summary"] = (
            f"Monitoring paused at frame `#{st.session_state.get('rm_last_frame_index', 0)}` "
            f"(`{format_timestamp(st.session_state.get('rm_last_timestamp', 0.0))}`). "
            "Click **Resume Monitoring** to continue from the exact next frame."
        )
        st.session_state["rm_progress_text"] = (
            f"Paused at frame {st.session_state.get('rm_last_frame_index', 0)}."
        )
    elif state == MONITOR_PAUSED:
        cap = st.session_state.get("rm_capture")
        if cap is None or not cap.isOpened():
            _release_active_capture()
            st.session_state["rm_state"] = MONITOR_STOPPED
            st.session_state["rm_error"] = (
                "Cannot resume: VideoCapture is no longer open. Click Start Monitoring to begin a new session."
            )
            return
        st.session_state["rm_state"] = MONITOR_RUNNING
        st.session_state["rm_last_summary"] = None
        st.session_state["rm_error"] = None
        st.session_state["rm_progress_text"] = (
            f"Resuming from frame {st.session_state.get('rm_next_frame_idx', 0)}..."
        )


def _handle_stop_monitoring() -> None:
    """Callback: immediately stop monitoring from running OR paused in one click."""
    state = st.session_state.get("rm_state")
    _release_active_capture()
    unregister_active_video(st.session_state.get("rm_video_path"))
    st.session_state["rm_step_in_progress"] = False
    if state in (MONITOR_RUNNING, MONITOR_PAUSED):
        st.session_state["rm_state"] = MONITOR_STOPPED
        st.session_state["rm_last_summary"] = "Monitoring stopped by user."
        st.session_state["rm_progress_text"] = "Monitoring stopped by user."


def _run_monitoring_step(
    detector: YOLOTrafficDetector | None,
    video_meta: object,
    yolo_loaded: bool,
    frame_step: int,
    conf_threshold: float,
    show_track_ids: bool = True,
) -> dict:
    """Advance the open VideoCapture by exactly one stepped frame without reopening it.

    Tracking IDs are always rendered when `yolo_loaded` is True.
    """
    if st.session_state.get("rm_state") != MONITOR_RUNNING:
        return {"status": "skipped"}
    if st.session_state.get("rm_step_in_progress"):
        return {"status": "skipped"}

    cap = st.session_state.get("rm_capture")
    if cap is None or not cap.isOpened():
        _release_active_capture()
        st.session_state["rm_state"] = MONITOR_STOPPED
        st.session_state["rm_error"] = (
            "Monitoring stopped: Video capture is no longer open. Click Start Monitoring to restart."
        )
        return {"status": "error"}

    stats: TrackSessionStats = st.session_state["rm_session_stats"]
    risk_engine = st.session_state.get("rm_risk_engine")
    if not isinstance(risk_engine, RoadRiskEngine):
        risk_engine = RoadRiskEngine()
        st.session_state["rm_risk_engine"] = risk_engine
    total_frames = getattr(video_meta, "frame_count", None) or 0
    video_fps = st.session_state.get("rm_video_fps")

    latest_risk: dict = {"assessment": st.session_state.get("rm_last_risk", default_risk_assessment())}

    if yolo_loaded and detector is not None:
        if hasattr(detector, "create_session_tracker") and hasattr(detector, "track_with_session"):
            session_tracker = st.session_state.get("rm_session_tracker")
            if session_tracker is None:
                session_tracker = detector.create_session_tracker()
                st.session_state["rm_session_tracker"] = session_tracker
            det_hook = lambda frm: detector.track_with_session(
                frm,
                session_tracker=session_tracker,
                conf_threshold=conf_threshold,
            )
        else:
            det_hook = lambda frm: detector.track(
                frm,
                conf_threshold=conf_threshold,
                persist=True,
            )

        def _annotate_with_risk(frm, dets):
            frame_h, frame_w = frm.shape[:2]
            assessment = risk_engine.evaluate(dets, frame_w, frame_h)
            latest_risk["assessment"] = assessment
            # Draw configured zones underneath so bounding boxes & tracking IDs stay sharp on top.
            draw_risk_zones(frm, risk_engine.config, risk_level=assessment.level, inplace=True)
            return annotate_detections(
                frm,
                dets,
                inplace=True,
                show_track_ids=bool(show_track_ids),
            )

        ann_hook = _annotate_with_risk
        mode_label = "YOLO11n + ByteTrack"
    else:
        det_hook = None
        ann_hook = None
        mode_label = None

    st.session_state["rm_step_in_progress"] = True
    try:
        t_start = time.perf_counter()
        result, next_idx = read_next_stepped_frame_jpeg(
            cap=cap,
            next_frame_index=int(st.session_state["rm_next_frame_idx"]),
            frame_step=frame_step,
            fps=video_fps,
            detector_hook=det_hook,
            annotator_hook=ann_hook,
            processing_label=mode_label,
            jpeg_quality=DISPLAY_JPEG_QUALITY,
            max_display_width=DISPLAY_MAX_WIDTH,
        )
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
    except (VideoProcessingError, TrackingError, DetectionError) as exc:
        _release_active_capture()
        st.session_state["rm_state"] = MONITOR_STOPPED
        st.session_state["rm_error"] = f"Monitoring stopped: {exc}"
        return {"status": "error"}
    except Exception as exc:
        _release_active_capture()
        st.session_state["rm_state"] = MONITOR_STOPPED
        st.session_state["rm_error"] = (
            f"Unexpected error while processing video frames: {exc}"
        )
        return {"status": "error"}
    finally:
        st.session_state["rm_step_in_progress"] = False

    if result is None:
        _release_active_capture()
        st.session_state["rm_state"] = MONITOR_COMPLETED
        st.session_state["rm_progress_pct"] = 100
        st.session_state["rm_progress_text"] = "Video processing completed."
        if yolo_loaded:
            st.session_state["rm_last_summary"] = (
                f"Completed YOLO11n + ByteTrack tracking: "
                f"**{stats.frames_processed}** frame(s) processed "
                f"(last frame `#{st.session_state['rm_last_frame_index']}` at "
                f"`{format_timestamp(st.session_state['rm_last_timestamp'])}`), "
                f"**{stats.raw_detection_events}** raw detection event(s), "
                f"**{stats.unique_track_count}** unique track ID(s) observed "
                "(tracker estimate, not a guaranteed physical count)."
            )
        else:
            st.session_state["rm_last_summary"] = (
                f"Completed OpenCV processing: **{stats.frames_processed}** frame(s) read "
                "(YOLO model was not loaded, so no AI detections or tracking were run)."
            )
        return {"status": "eof"}

    ms_per_frame, processing_fps = compute_processing_metrics(elapsed_ms)

    snap = stats.update(result.detections)
    risk_assessment: RiskAssessment = latest_risk["assessment"]
    st.session_state["rm_last_risk"] = risk_assessment
    st.session_state["rm_next_frame_idx"] = next_idx
    st.session_state["rm_last_frame_index"] = result.frame_index
    st.session_state["rm_last_timestamp"] = result.timestamp_seconds
    st.session_state["rm_last_frame_tracked"] = snap["current_tracked_objects"]
    st.session_state["rm_last_frame_jpeg"] = result.frame_jpeg
    st.session_state["rm_last_ms_per_frame"] = ms_per_frame
    st.session_state["rm_last_fps"] = processing_fps
    st.session_state["rm_last_timings"] = result.timings_ms
    st.session_state["rm_last_frame_caption"] = (
        f"{result.processor_mode} | Risk: {risk_assessment.level} | Frame {result.frame_index} "
        f"| Time {format_timestamp(result.timestamp_seconds)} "
        f"| Tracked now: {snap['current_tracked_objects']} "
        f"| Processing: {processing_fps:.1f} FPS ({ms_per_frame:.0f} ms/frame)"
    )

    if total_frames > 0:
        pct = min(99, int(((result.frame_index + 1) / total_frames) * 100))
        progress_text = f"Processing frame {result.frame_index} of ~{total_frames} ({pct}%)"
    else:
        pct = 50
        progress_text = f"Processing frame {result.frame_index} (total frame count unavailable)"

    st.session_state["rm_progress_pct"] = pct
    st.session_state["rm_progress_text"] = progress_text
    return {
        "status": "processed",
        "snapshot": snap,
        "timestamp": result.timestamp_seconds,
        "ms_per_frame": ms_per_frame,
        "processing_fps": processing_fps,
    }


def _render_live_monitoring_stream(
    detector: YOLOTrafficDetector | None,
    video_meta: object,
    yolo_loaded: bool,
    frame_step: int,
    conf_threshold: float,
    source_label: str,
) -> None:
    """Render stable in-place placeholders with large video hero and responsive KPI cards."""
    stats: TrackSessionStats = st.session_state["rm_session_stats"]
    src_fps = getattr(video_meta, "fps", None)
    src_fps_text = f"{src_fps:.1f} FPS" if src_fps else "N/A"

    # --- Main Focus: Full-width Live Annotated Video Canvas ---
    heading = (
        "#### Live Annotated Output"
        if yolo_loaded
        else "#### Live OpenCV Output (YOLO Not Loaded)"
    )
    hdr_col, bdg_col = st.columns([3, 1])
    with hdr_col:
        st.markdown(heading)
    with bdg_col:
        active_badge = (
            badge_html(BADGE_AI, "YOLO11n + ByteTrack")
            if yolo_loaded
            else badge_html(BADGE_OPENCV, "OpenCV Only")
        )
        st.markdown(
            f"<div style='text-align:right;padding-top:0.2rem;'>{active_badge}</div>",
            unsafe_allow_html=True,
        )

    frame_slot = st.empty()
    progress_bar = st.progress(
        int(st.session_state["rm_progress_pct"]),
        text=st.session_state["rm_progress_text"],
    )
    status_slot = st.empty()

    # --- Road Risk Status Banner ---
    risk_slot = st.empty()

    # --- Responsive 5-Card Detection Metrics Row ---
    st.markdown("#### Detection Metrics")
    kpi_slot = st.empty()
    meta_speed_slot = st.empty()

    # --- Clean Detection Class Summary Table + Risk Zone Counts ---
    tbl_col, zone_col = st.columns([1.45, 1])
    with tbl_col:
        st.markdown("#### Detection Class Summary")
        table_slot = st.empty()
    with zone_col:
        st.markdown("#### Danger Zone Counts")
        risk_kpi_slot = st.empty()
        st.caption(
            "*Unique track IDs are **ByteTrack tracker estimates** (one canonical class per ID). "
            "Risk zones are 2D image-space rules — not real-world distance or collision prediction."
        )

    def _paint_state() -> None:
        if st.session_state["rm_last_frame_jpeg"] is not None:
            frame_slot.image(
                st.session_state["rm_last_frame_jpeg"],
                caption=st.session_state["rm_last_frame_caption"],
                width="stretch",
            )
        else:
            frame_slot.markdown(
                """
                <div class="srs-placeholder-frame" style="min-height:340px;display:flex;
                    flex-direction:column;align-items:center;justify-content:center;">
                    <div style="font-size:1.1rem;font-weight:600;margin-bottom:0.35rem;">
                        Live Annotated Frame Canvas Ready
                    </div>
                    <div style="font-size:0.9rem;opacity:0.8;max-width:480px;">
                        Click <strong>Start Monitoring</strong> above to run YOLO11n detection,
                        persistent ByteTrack tracking IDs, and live road risk zone overlays.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        progress_bar.progress(
            int(st.session_state["rm_progress_pct"]),
            text=st.session_state["rm_progress_text"],
        )

        ms_val = float(st.session_state.get("rm_last_ms_per_frame", 0.0))
        fps_val = float(st.session_state.get("rm_last_fps", 0.0))
        timings = st.session_state.get("rm_last_timings")
        fps_display = f"{fps_val:.1f}" if ms_val > 0 else "—"
        ms_help = f"{ms_val:.0f} ms/frame on CPU" if ms_val > 0 else "Waiting for frame"

        cur_state = st.session_state["rm_state"]
        speed_text = f"{fps_val:.1f} FPS ({ms_val:.0f} ms/frame)" if ms_val > 0 else "—"
        if cur_state == MONITOR_RUNNING:
            if yolo_loaded:
                status_slot.info(
                    f"**AI + ByteTrack Active:** Frame `#{st.session_state['rm_last_frame_index']}` · "
                    f"Time `{format_timestamp(st.session_state['rm_last_timestamp'])}` · "
                    f"Processing `{speed_text}` · Source `{src_fps_text}`"
                )
            else:
                status_slot.warning(
                    f"**OpenCV Only (YOLO not loaded):** {stats.frames_processed} frame(s) · "
                    f"Processing `{speed_text}`"
                )
        elif cur_state == MONITOR_PAUSED and st.session_state["rm_last_summary"]:
            status_slot.warning(st.session_state["rm_last_summary"])
        elif cur_state == MONITOR_COMPLETED and st.session_state["rm_last_summary"]:
            status_slot.success(st.session_state["rm_last_summary"])
        elif cur_state == MONITOR_STOPPED and st.session_state["rm_last_summary"]:
            status_slot.info(st.session_state["rm_last_summary"])

        risk_assessment: RiskAssessment = st.session_state.get(
            "rm_last_risk", default_risk_assessment()
        )
        risk_slot.markdown(
            _build_risk_banner_html(risk_assessment),
            unsafe_allow_html=True,
        )

        kpi_slot.markdown(
            build_kpi_grid_html(
                [
                    {
                        "label": "Frames processed",
                        "value": stats.frames_processed,
                        "subtitle": f"Frame #{st.session_state['rm_last_frame_index']}",
                        "accent": "blue",
                        "icon": "film",
                    },
                    {
                        "label": "Processing FPS",
                        "value": fps_display,
                        "subtitle": ms_help,
                        "accent": "green",
                        "icon": "zap",
                    },
                    {
                        "label": "Current tracked objects",
                        "value": stats.current_tracked_objects,
                        "subtitle": "Active in frame",
                        "accent": "indigo",
                        "icon": "radar",
                    },
                    {
                        "label": "Unique track IDs*",
                        "value": stats.unique_track_count,
                        "subtitle": "Tracker estimate",
                        "accent": "amber",
                        "icon": "users",
                    },
                    {
                        "label": "Raw detection events",
                        "value": stats.raw_detection_events,
                        "subtitle": "All frame boxes",
                        "accent": "slate",
                        "icon": "activity",
                    },
                ]
            ),
            unsafe_allow_html=True,
        )

        if ms_val > 0 and timings:
            meta_speed_slot.caption(
                f"Latency: **{ms_val:.0f} ms/frame** (Decode `{timings['decode_ms']:.1f} ms` · "
                f"AI+Track `{timings['detect_track_ms']:.1f} ms` · "
                f"Draw `{timings['annotate_ms']:.1f} ms` · "
                f"JPEG `{timings['jpeg_ms']:.1f} ms`) · "
                f"Source video: **{src_fps_text}** *(CPU speed, not guaranteed real-time)*"
            )
        else:
            meta_speed_slot.caption(
                f"Source video: **{src_fps_text}** · Tracking IDs are always displayed."
            )

        table_slot.markdown(
            _build_counts_html(
                stats.current_tracked_by_class,
                stats.unique_counts_by_class(),
                source_label,
            ),
            unsafe_allow_html=True,
        )

        ped_count = int(risk_assessment.pedestrians_in_danger_zone)
        veh_count = int(risk_assessment.vehicles_in_danger_zone)
        evt_count = int(risk_assessment.risk_event_count)
        risk_kpi_slot.markdown(
            build_kpi_grid_html(
                [
                    {
                        "label": "Peds in danger zone",
                        "value": ped_count,
                        "subtitle": "Overlap region",
                        "accent": "red" if ped_count > 0 else "green",
                        "icon": "person",
                    },
                    {
                        "label": "Vehicles in danger zone",
                        "value": veh_count,
                        "subtitle": "Overlap region",
                        "accent": "amber" if veh_count > 0 else "green",
                        "icon": "car",
                    },
                    {
                        "label": "Risk events",
                        "value": evt_count,
                        "subtitle": "Deduplicated by ID",
                        "accent": "red" if evt_count > 0 else "slate",
                        "icon": "alert",
                    },
                ],
                compact=True,
            ),
            unsafe_allow_html=True,
        )

    # Paint initial / paused / stopped / completed state immediately.
    _paint_state()

    # Stream smoothly in-place while running (no periodic fragment reruns or dimming).
    # Clicking Pause or Stop interrupts this loop immediately and invokes its callback
    # before the next rerun renders buttons.
    if st.session_state["rm_state"] == MONITOR_RUNNING:
        terminal_status = None
        while st.session_state["rm_state"] == MONITOR_RUNNING:
            outcome = _run_monitoring_step(
                detector=detector,
                video_meta=video_meta,
                yolo_loaded=yolo_loaded,
                frame_step=frame_step,
                conf_threshold=conf_threshold,
                show_track_ids=True,
            )
            status = outcome["status"]
            if status == "processed":
                _paint_state()
                # Yield minimally only when YOLO is not loaded so OpenCV-only playback is visible.
                if not yolo_loaded:
                    time.sleep(0.03)
            elif status in ("eof", "error"):
                terminal_status = status
                break
            else:
                break

        # Exactly ONE rerun on EOF or fatal error so outer Start/Pause/Stop buttons update.
        if terminal_status in ("eof", "error"):
            st.rerun()


def render_road_monitoring_page(
    detector: YOLOTrafficDetector | None = None,
    model_error: str | None = None,
) -> None:
    """Section 1: Road Monitoring with clean, video-first SaaS layout."""
    _ensure_rm_session_defaults()
    btn_states = get_monitoring_button_states(st.session_state["rm_state"])
    yolo_loaded = detector is not None and detector.is_loaded
    models = get_model_availability(primary_loaded=yolo_loaded)

    # --- 1. Clean Page Header ---
    hdr_col, stat_col = st.columns([3, 1])
    with hdr_col:
        render_page_header(
            "Road Monitoring",
            "Upload road traffic footage to detect and track pedestrians and vehicles "
            "with YOLO11n + ByteTrack and evaluate image-based crossing risk zones.",
            "video",
        )
    with stat_col:
        state_badge_key = (
            BADGE_AI if st.session_state["rm_state"] == MONITOR_RUNNING else BADGE_PLACEHOLDER
        )
        status_label = f"Status: {btn_states['label']}"
        st.markdown(
            f"<div style='text-align:right;padding-top:0.9rem;'>"
            f"{badge_html(state_badge_key, status_label)}</div>",
            unsafe_allow_html=True,
        )

    if model_error:
        st.error(
            f"**YOLO Model Not Loaded:** {model_error}\n\n"
            "You can still preview uploaded videos with OpenCV, but no AI detections or tracking will run."
        )
    elif detector is None:
        lazy_c1, lazy_c2 = st.columns([3.2, 1.0])
        with lazy_c1:
            st.info(
                "**YOLO11n AI Model (Lazy Standby):** The model loads automatically when you upload a video, "
                "or you can preload it now."
            )
        with lazy_c2:
            if st.button("Load YOLO11n Model", key="rm_load_yolo_btn", width="stretch"):
                st.session_state["rm_yolo_requested"] = True
                st.rerun()

    # --- 2. Video Source & Clean Upload Section ---
    with st.container(border=True):
        source_choice = st.radio(
            "Video input mode",
            options=list(VIDEO_SOURCES),
            horizontal=True,
            label_visibility="collapsed",
        )

        if source_choice == "Uploaded Video":
            uploaded_file = st.file_uploader(
                "Upload a road traffic video (MP4, AVI, MOV)",
                type=list(SUPPORTED_VIDEO_EXTENSIONS),
                accept_multiple_files=False,
                key="rm_video_uploader",
                help="Drag and drop or browse a short MP4, AVI, or MOV road traffic video.",
            )

            if uploaded_file is None:
                if st.session_state["rm_video_sig"] is not None:
                    _reset_road_monitoring_video(detector=detector)
            else:
                file_sig = (uploaded_file.name, uploaded_file.size)
                if file_sig != st.session_state["rm_video_sig"]:
                    _reset_road_monitoring_video(detector=detector)
                    st.session_state["rm_video_sig"] = file_sig
                    try:
                        saved_path = save_uploaded_video(
                            uploaded_file.getvalue(),
                            uploaded_file.name,
                        )
                        meta = inspect_video(saved_path, display_name=uploaded_file.name)
                        st.session_state["rm_video_path"] = str(saved_path)
                        st.session_state["rm_video_meta"] = meta
                    except VideoProcessingError as exc:
                        st.session_state["rm_error"] = str(exc)
                    except Exception as exc:
                        st.session_state["rm_error"] = (
                            f"Unexpected error while reading video: {exc}"
                        )

            if st.session_state["rm_error"]:
                st.error(st.session_state["rm_error"])

    if source_choice == "Uploaded Video":
        video_path_str = st.session_state["rm_video_path"]
        video_meta = st.session_state["rm_video_meta"]
        source_label = "AI + ByteTrack" if yolo_loaded else "AI Not Loaded"

        if video_path_str and video_meta:
            # --- 3. Compact Video Information Cards ---
            display_name = (
                video_meta.filename
                if len(video_meta.filename) <= 24
                else f"{video_meta.filename[:21]}..."
            )
            v1, v2, v3, v4, v5 = st.columns(5)
            with v1:
                render_kpi_card("Filename", display_name, f"{video_meta.file_size_mb:.2f} MB", accent="blue", icon="file")
            with v2:
                render_kpi_card("Duration", video_meta.duration_label, "Video length", accent="indigo", icon="clock")
            with v3:
                render_kpi_card("Resolution", video_meta.resolution_label, "Width × Height", accent="slate", icon="maximize")
            with v4:
                render_kpi_card("Frame Rate", video_meta.fps_label, "Source video FPS", accent="green", icon="gauge")
            with v5:
                render_kpi_card("Total Frames", video_meta.frame_count_label, "Decoded metadata", accent="amber", icon="layers")

            # --- 4. Unified Control Section ---
            current_state = st.session_state["rm_state"]
            btn_states = get_monitoring_button_states(current_state)
            with st.container(border=True):
                ctrl1, ctrl2, ctrl3, ctrl4, ctrl5 = st.columns([1.05, 1.15, 1.0, 1.1, 1.1])
                with ctrl1:
                    st.button(
                        "Start Monitoring",
                        type="primary",
                        width="stretch",
                        key="rm_start_btn",
                        disabled=btn_states["start_disabled"],
                        on_click=_handle_start_monitoring,
                        args=(detector,),
                    )
                with ctrl2:
                    st.button(
                        btn_states["pause_label"],
                        width="stretch",
                        key="rm_pause_btn",
                        disabled=btn_states["pause_disabled"],
                        on_click=_handle_pause_or_resume,
                    )
                with ctrl3:
                    st.button(
                        "Stop Monitoring",
                        width="stretch",
                        key="rm_stop_btn",
                        disabled=btn_states["stop_disabled"],
                        on_click=_handle_stop_monitoring,
                    )
                with ctrl4:
                    frame_step = st.slider(
                        "Frame step",
                        min_value=1,
                        max_value=10,
                        value=2,
                        key="rm_frame_step",
                        help=(
                            "Process every Nth frame. Higher values run faster on CPU, "
                            "but skipping frames can cause ByteTrack ID switches."
                        ),
                    )
                with ctrl5:
                    conf_threshold = st.slider(
                        "YOLO confidence",
                        min_value=0.10,
                        max_value=0.90,
                        value=YOLO_CONFIDENCE_THRESHOLD,
                        step=0.05,
                        key="rm_conf_threshold",
                        disabled=not yolo_loaded,
                        help="Minimum confidence score required to show a YOLO detection box.",
                    )

            # Compact collapsible zone & temporal threshold settings (sensible defaults active).
            risk_engine: RoadRiskEngine = st.session_state["rm_risk_engine"]
            with st.expander("Configure road risk zones & thresholds (Stage 5)", expanded=False):
                zc1, zc2 = st.columns(2)
                with zc1:
                    st.markdown("**Pedestrian Crossing Zone (normalized)**")
                    cx_range = st.slider(
                        "Crossing horizontal bounds (x1–x2)",
                        0.0,
                        1.0,
                        (DEFAULT_CROSSING_ZONE[0], DEFAULT_CROSSING_ZONE[2]),
                        0.05,
                        key="rm_zone_cross_x",
                    )
                    cy_range = st.slider(
                        "Crossing vertical bounds (y1–y2)",
                        0.0,
                        1.0,
                        (DEFAULT_CROSSING_ZONE[1], DEFAULT_CROSSING_ZONE[3]),
                        0.05,
                        key="rm_zone_cross_y",
                    )
                with zc2:
                    st.markdown("**Vehicle Approach Zone (normalized)**")
                    ax_range = st.slider(
                        "Approach horizontal bounds (x1–x2)",
                        0.0,
                        1.0,
                        (DEFAULT_APPROACH_ZONE[0], DEFAULT_APPROACH_ZONE[2]),
                        0.05,
                        key="rm_zone_app_x",
                    )
                    ay_range = st.slider(
                        "Approach vertical bounds (y1–y2)",
                        0.0,
                        1.0,
                        (DEFAULT_APPROACH_ZONE[1], DEFAULT_APPROACH_ZONE[3]),
                        0.05,
                        key="rm_zone_app_y",
                    )
                tc1, tc2, tc3 = st.columns(3)
                with tc1:
                    caution_frames = st.number_input(
                        "Caution confirm frames",
                        min_value=1,
                        max_value=15,
                        value=RISK_CONFIRM_FRAMES_CAUTION,
                        key="rm_risk_caution_frames",
                    )
                with tc2:
                    high_frames = st.number_input(
                        "High risk confirm frames",
                        min_value=1,
                        max_value=15,
                        value=RISK_CONFIRM_FRAMES_HIGH,
                        key="rm_risk_high_frames",
                    )
                with tc3:
                    clear_frames = st.number_input(
                        "Clear confirm frames",
                        min_value=1,
                        max_value=15,
                        value=RISK_CLEAR_FRAMES,
                        key="rm_risk_clear_frames",
                    )

                risk_engine.update_config(
                    RiskConfig(
                        crossing_zone=NormalizedZone(cx_range[0], cy_range[0], cx_range[1], cy_range[1], name="Crossing Zone"),
                        approach_zone=NormalizedZone(ax_range[0], ay_range[0], ax_range[1], ay_range[1], name="Approach Zone"),
                        caution_confirm_frames=int(caution_frames),
                        high_risk_confirm_frames=int(high_frames),
                        clear_confirm_frames=int(clear_frames),
                        min_detection_confidence=float(conf_threshold),
                    )
                )

            # --- 5–8. Large Live Video, Risk Banner, 5 KPI Cards & Class Summary Table ---
            _render_live_monitoring_stream(
                detector=detector,
                video_meta=video_meta,
                yolo_loaded=yolo_loaded,
                frame_step=frame_step,
                conf_threshold=conf_threshold,
                source_label=source_label,
            )

            # --- 9. Raw Video Preview (Collapsed by Default) ---
            with st.expander("Original uploaded video preview (raw file, no AI boxes)", expanded=False):
                st.video(video_path_str)
                if Path(video_path_str).suffix.lower() == ".avi":
                    st.caption(
                        "Tip: Some `.avi` codecs may not play in every browser preview, "
                        "but OpenCV frame monitoring above can still process them."
                    )

        elif not st.session_state["rm_error"]:
            badge_key = BADGE_AI if yolo_loaded else BADGE_OPENCV
            badge_text = (
                f"{models.primary_model_name} + ByteTrack Ready"
                if yolo_loaded
                else "OpenCV Ready — YOLO Not Loaded"
            )
            st.markdown(
                f"""
                <div class="srs-placeholder-frame" style="padding:3rem 1.5rem;">
                    <div style="font-size:1.1rem;font-weight:600;margin-bottom:0.35rem;">
                        Upload a Traffic Video to Begin Monitoring
                    </div>
                    <div style="font-size:0.88rem;opacity:0.8;max-width:520px;margin:0 auto 0.9rem auto;">
                        Drag and drop an <strong>MP4</strong>, <strong>AVI</strong>, or
                        <strong>MOV</strong> file above to view video metadata, live YOLO11n
                        detections, persistent ByteTrack IDs, and Stage 5 road risk warnings.
                    </div>
                    {badge_html(badge_key, badge_text)}
                </div>
                """,
                unsafe_allow_html=True,
            )
            render_placeholder_panel(
                "Model Architecture (Kept Honest & Separate)",
                "Active",
                "Two independent model slots keep AI detections honest and modular.",
                [
                    f"<strong>Traffic AI ({PRIMARY_YOLO_MODEL} + ByteTrack):</strong> {', '.join(TARGET_TRAFFIC_CLASSES)}.",
                    f"<strong>Pothole YOLO ({POTHOLE_MODEL_FILENAME}):</strong> separate custom weights — <em>not implemented yet</em>.",
                ],
                badge_key=BADGE_AI if yolo_loaded else BADGE_PLACEHOLDER,
            )

    else:
        left_col, right_col = st.columns([1.65, 1])
        with left_col:
            if source_choice == "Laptop Webcam":
                source_detail = (
                    "Live feed from your laptop camera via OpenCV (`cv2.VideoCapture(0)`). "
                    "Hardware camera integration is planned for a later stage."
                )
                st.info("Laptop webcam capture is not implemented in Stage 4.")
            else:
                source_detail = (
                    "Live Wi-Fi stream from an Android phone (e.g., IP Webcam or DroidCam). "
                    "Paste an MJPEG/RTSP URL such as `http://192.168.1.25:8080/video`."
                )
                st.text_input(
                    "Android IP camera stream URL (upcoming stage)",
                    value="",
                    placeholder="http://<phone-ip>:8080/video",
                    disabled=True,
                )

            st.markdown(
                f"""
                <div class="srs-placeholder-frame">
                    <div style="font-size:1.08rem;font-weight:600;margin-bottom:0.35rem;">
                        Video Feed Canvas — {source_choice}
                    </div>
                    <div style="font-size:0.88rem;opacity:0.8;max-width:520px;margin:0 auto;">
                        {source_detail}
                    </div>
                    <div style="margin-top:0.85rem;">
                        {badge_html(BADGE_PLACEHOLDER, "Upcoming Stage — Use Uploaded Video Now")}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with right_col:
            render_placeholder_panel(
                "Model Architecture (Kept Honest & Separate)",
                "Stage 4 Active",
                "Two independent model slots keep AI detections honest and modular.",
                [
                    f"<strong>Traffic AI ({PRIMARY_YOLO_MODEL} + ByteTrack):</strong> {', '.join(TARGET_TRAFFIC_CLASSES)}.",
                    f"<strong>Pothole YOLO ({POTHOLE_MODEL_FILENAME}):</strong> separate custom weights.",
                    "Use the <strong>Uploaded Video</strong> source to run Stage 4 tracking.",
                ],
                badge_key=BADGE_AI,
            )

    with st.expander("Planned Supported Video Inputs"):
        for item in get_planned_supported_sources():
            st.write(f"- {item}")


def _get_risk_page_monitoring_status() -> tuple:
    """Return `(status_label, subtitle)` derived from Road Monitoring session state."""
    video_path = st.session_state.get("rm_video_path")
    video_meta = st.session_state.get("rm_video_meta")
    if not video_path or video_meta is None:
        return "No video loaded", "Upload a video in Road Monitoring to run live risk detection."

    rm_state = st.session_state.get("rm_state", MONITOR_IDLE)
    if rm_state == MONITOR_RUNNING:
        return "Monitoring Active", f"Analyzing '{video_meta.filename}' in real time."
    if rm_state == MONITOR_PAUSED:
        return "Monitoring Paused", f"Paused on '{video_meta.filename}' — last assessment preserved."
    if rm_state == MONITOR_STOPPED:
        return "Monitoring Stopped", f"Stopped on '{video_meta.filename}' — final assessment preserved."
    if rm_state == MONITOR_COMPLETED:
        return "Monitoring Completed", f"Completed '{video_meta.filename}' — final assessment shown."
    return "No video analyzed yet", f"'{video_meta.filename}' loaded — click Start Monitoring."


def _build_zone_diagram_jpeg(risk_config: RiskConfig, risk_level: str) -> bytes:
    """Render a crisp road schematic showing the actual configured Stage 5 zones."""
    width, height = 760, 420
    canvas = np.full((height, width, 3), (26, 33, 48), dtype=np.uint8)

    # Subtle asphalt roadway band & outer shoulders for visual clarity.
    cv2.rectangle(canvas, (38, 0), (width - 38, height), (34, 43, 61), -1)
    cv2.line(canvas, (44, 0), (44, height), (78, 92, 114), 2)
    cv2.line(canvas, (width - 44, 0), (width - 44, height), (78, 92, 114), 2)

    # Subtle dashed center lane divider.
    cx = width // 2
    for y in range(14, height, 44):
        cv2.rectangle(canvas, (cx - 2, y), (cx + 2, min(y + 22, height)), (82, 96, 120), -1)

    # Subtle crosswalk stripe pattern inside the configured crossing zone bounds.
    zx1 = int(risk_config.crossing_zone.x1 * width)
    zy1 = int(risk_config.crossing_zone.y1 * height)
    zx2 = int(risk_config.crossing_zone.x2 * width)
    zy2 = int(risk_config.crossing_zone.y2 * height)
    if zx2 > zx1 + 20 and zy2 > zy1 + 12:
        stripe_h = max(8, (zy2 - zy1) // 6)
        for sx in range(zx1 + 14, zx2 - 14, 34):
            cv2.rectangle(
                canvas,
                (sx, zy1 + 10),
                (min(sx + 16, zx2 - 10), min(zy1 + 10 + stripe_h, zy2 - 10)),
                (54, 66, 88),
                -1,
            )

    draw_risk_zones(canvas, risk_config, risk_level=risk_level, inplace=True)
    return encode_bgr_jpeg(canvas, quality=88, max_width=760)


def _format_conflict_pairs(pairs: tuple) -> list:
    """Format active pedestrian-vehicle ByteTrack conflict pairs for display."""
    formatted = []
    for pid, vid in pairs:
        p_label = f"Pedestrian #{pid}" if pid is not None else "Untracked pedestrian"
        v_label = f"Vehicle #{vid}" if vid is not None else "Untracked vehicle"
        formatted.append(f"{p_label} ↔ {v_label}")
    return formatted


def _build_vertical_signal_html(signal_state: str, risk_level: str) -> str:
    """Render a vertical virtual roadside traffic-light UI indicator (not hardware)."""
    meta = RISK_META.get(signal_state, RISK_META[RISK_SAFE])
    red_on = signal_state == RISK_DANGER
    amber_on = signal_state == RISK_CAUTION
    green_on = signal_state == RISK_SAFE

    red_style = (
        "background:#EF4444;box-shadow:0 0 18px rgba(239,68,68,0.85),inset 0 2px 4px rgba(255,255,255,0.35);"
        if red_on
        else "background:#3B1E22;opacity:0.55;"
    )
    amber_style = (
        "background:#F59E0B;box-shadow:0 0 18px rgba(245,158,11,0.82),inset 0 2px 4px rgba(255,255,255,0.35);"
        if amber_on
        else "background:#3A2E16;opacity:0.55;"
    )
    green_style = (
        "background:#22C55E;box-shadow:0 0 18px rgba(34,197,94,0.78),inset 0 2px 4px rgba(255,255,255,0.35);"
        if green_on
        else "background:#163324;opacity:0.55;"
    )

    return (
        f"<div class='srs-card' style='display:flex;flex-direction:column;align-items:center;"
        f"justify-content:center;text-align:center;padding:1.15rem 1rem;"
        f"background:linear-gradient(180deg,{meta['bg']},var(--secondary-background-color) 72%);"
        f"border-color:{meta['border']};border-top:3px solid {meta['color']};margin-bottom:0;'>"
        f"<div style='font-size:0.7rem;font-weight:700;text-transform:uppercase;"
        f"letter-spacing:0.06em;opacity:0.74;margin-bottom:0.7rem;'>Virtual Roadside Signal</div>"
        f"<div style='display:flex;flex-direction:column;align-items:center;gap:0.65rem;"
        f"width:80px;padding:0.78rem 0.55rem;border-radius:22px;background:#111827;"
        f"border:2px solid #334155;box-shadow:inset 0 3px 8px rgba(0,0,0,0.45),0 6px 16px rgba(15,23,42,0.22);'>"
        f"<div class='srs-lamp' style='width:40px;height:40px;{red_style}'></div>"
        f"<div class='srs-lamp' style='width:40px;height:40px;{amber_style}'></div>"
        f"<div class='srs-lamp' style='width:40px;height:40px;{green_style}'></div>"
        f"</div>"
        f"<div style='font-size:1.05rem;font-weight:800;color:{meta['color']};margin-top:0.72rem;'>"
        f"{risk_level}</div>"
        f"<div style='font-size:0.74rem;opacity:0.72;margin-top:0.2rem;line-height:1.35;'>"
        f"Virtual UI indicator — not physical hardware.</div>"
        f"</div>"
    )


def _build_risk_assessment_hero_html(
    assessment: RiskAssessment,
    frames_done: int,
    last_frame: int,
    last_ts: float,
) -> str:
    """Render the prominent Stage 5 live risk assessment panel."""
    style = RISK_LEVEL_STYLES.get(assessment.level, RISK_LEVEL_STYLES[RISK_LEVEL_SAFE])
    svg_name = "shield" if assessment.level == RISK_LEVEL_SAFE else "alert"
    source_tag = (
        f"Frame #{last_frame} · {format_timestamp(last_ts)}"
        if frames_done > 0
        else "Awaiting analyzed frames"
    )
    return (
        f"<div class='srs-card srs-risk-banner' style='margin:0;padding:1.35rem 1.45rem;"
        f"display:flex;flex-direction:column;justify-content:space-between;min-height:248px;"
        f"background:linear-gradient(130deg,{style['bg']} 0%,var(--secondary-background-color) 72%);"
        f"border:1px solid {style['border']};border-left:6px solid {style['color']};'>"
        f"<div>"
        f"<div style='display:flex;justify-content:space-between;align-items:center;"
        f"flex-wrap:wrap;gap:0.5rem;margin-bottom:0.65rem;'>"
        f"<span style='display:inline-flex;align-items:center;gap:0.4rem;font-size:0.74rem;"
        f"font-weight:700;text-transform:uppercase;letter-spacing:0.06em;color:{style['color']};'>"
        f"{icon_svg(svg_name, 15)} Live Stage 5 Risk Assessment</span>"
        f"<span class='srs-pill' style='color:{style['color']};background:{style['bg']};"
        f"border:1px solid {style['border']};'>{source_tag}</span>"
        f"</div>"
        f"<div style='font-size:2.3rem;font-weight:800;letter-spacing:-0.03em;"
        f"color:{style['color']};line-height:1.12;margin:0.15rem 0 0.55rem 0;'>"
        f"{assessment.level}</div>"
        f"<div style='font-size:0.96rem;line-height:1.5;opacity:0.92;max-width:640px;'>"
        f"{assessment.reason}</div>"
        f"</div>"
        f"<div style='display:flex;flex-wrap:wrap;gap:0.5rem;margin-top:1.1rem;"
        f"padding-top:0.75rem;border-top:1px solid rgba(100,116,139,0.18);font-size:0.78rem;opacity:0.82;'>"
        f"<span><strong>Engine:</strong> Shared RoadRiskEngine</span>"
        f"<span>·</span>"
        f"<span><strong>Source:</strong> YOLO11n + ByteTrack (2D image zones)</span>"
        f"<span>·</span>"
        f"<span><strong>Manual Override:</strong> Disabled</span>"
        f"</div>"
        f"</div>"
    )


def _build_conflicts_html(conflict_lines: list, pending_confirmation: bool) -> str:
    """Render actual ByteTrack conflict pair chips or a clean empty state."""
    if conflict_lines:
        chips = "".join(
            f"<div style='display:flex;align-items:center;justify-content:space-between;gap:0.65rem;"
            f"padding:0.72rem 0.92rem;border-radius:11px;"
            f"background:linear-gradient(120deg,rgba(220,38,38,0.095),var(--secondary-background-color) 75%);"
            f"border:1px solid rgba(220,38,38,0.32);border-left:4px solid #DC2626;'>"
            f"<span style='display:inline-flex;align-items:center;gap:0.45rem;"
            f"font-size:0.92rem;font-weight:700;color:var(--text-color);'>"
            f"<span style='color:#DC2626;display:inline-flex;'>{icon_svg('alert', 16)}</span>"
            f"{line}</span>"
            f"<span class='srs-pill' style='color:#DC2626;background:rgba(220,38,38,0.12);"
            f"border:1px solid rgba(220,38,38,0.32);'>Danger Zone</span>"
            f"</div>"
            for line in conflict_lines
        )
        return (
            f"<div class='srs-card' style='border-top:3px solid #DC2626;'>"
            f"<div style='font-size:0.86rem;font-weight:700;color:#DC2626;margin-bottom:0.65rem;'>"
            f"{len(conflict_lines)} active pedestrian–vehicle conflict pair(s) in the latest frame</div>"
            f"<div style='display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:0.6rem;'>"
            f"{chips}</div></div>"
        )

    if pending_confirmation:
        return (
            f"<div class='srs-card' style='border-left:4px solid #D97706;"
            f"background:linear-gradient(120deg,rgba(217,119,6,0.09),var(--secondary-background-color) 76%);"
            f"border-color:rgba(217,119,6,0.30);display:flex;align-items:center;gap:0.85rem;'>"
            f"<span class='srs-kpi-icon' style='width:38px;height:38px;color:#D97706;"
            f"background:rgba(217,119,6,0.14);border:1px solid rgba(217,119,6,0.30);'>"
            f"{icon_svg('clock', 18)}</span>"
            f"<div><div style='font-weight:700;font-size:0.95rem;color:#D97706;'>"
            f"Awaiting Temporal Confirmation</div>"
            f"<div style='font-size:0.85rem;opacity:0.86;'>Candidate condition detected in the latest frame — "
            f"holding status until confirmed across consecutive frames to reduce false warnings.</div>"
            f"</div></div>"
        )

    return (
        f"<div class='srs-placeholder-frame' style='padding:1.55rem 1.25rem;border-color:rgba(22,163,74,0.34);"
        f"background:linear-gradient(135deg,rgba(22,163,74,0.055),var(--secondary-background-color) 70%);'>"
        f"<div style='display:inline-flex;align-items:center;justify-content:center;"
        f"width:42px;height:42px;border-radius:12px;color:#16A34A;background:rgba(22,163,74,0.12);"
        f"border:1px solid rgba(22,163,74,0.28);margin-bottom:0.55rem;'>{icon_svg('shield', 20)}</div>"
        f"<div style='font-size:0.98rem;font-weight:700;margin-bottom:0.2rem;'>No Active Conflicts Detected</div>"
        f"<div style='font-size:0.85rem;opacity:0.78;max-width:480px;margin:0 auto;'>"
        f"No pedestrian and vehicle ByteTrack IDs are simultaneously occupying the configured "
        f"danger zone in the latest analyzed frame.</div></div>"
    )


def _build_zone_legend_html(cfg: RiskConfig, risk_level: str) -> str:
    """Render a crisp legend card for the Approach, Crossing, and Danger zones."""
    danger_color = RISK_LEVEL_STYLES.get(risk_level, RISK_LEVEL_STYLES[RISK_LEVEL_SAFE])["color"]
    return (
        f"<div class='srs-card' style='display:flex;flex-direction:column;justify-content:space-between;"
        f"padding:1.05rem 1.15rem;margin-bottom:0;'>"
        f"<div>"
        f"<div style='font-size:0.74rem;font-weight:700;text-transform:uppercase;"
        f"letter-spacing:0.055em;opacity:0.74;margin-bottom:0.65rem;'>Zone Legend &amp; Bounds</div>"
        f"<div style='display:flex;flex-direction:column;gap:0.6rem;'>"
        f"<div style='display:flex;align-items:flex-start;gap:0.6rem;'>"
        f"<span style='width:14px;height:14px;border-radius:4px;background:rgba(245,158,11,0.35);"
        f"border:2px solid #D97706;margin-top:0.2rem;flex-shrink:0;'></span>"
        f"<div style='font-size:0.84rem;line-height:1.38;'>"
        f"<strong>Approach Zone</strong> — monitors incoming vehicles<br>"
        f"<span style='font-size:0.78rem;opacity:0.76;'>"
        f"x: {cfg.approach_zone.x1:.2f}–{cfg.approach_zone.x2:.2f} · "
        f"y: {cfg.approach_zone.y1:.2f}–{cfg.approach_zone.y2:.2f}</span></div></div>"
        f"<div style='display:flex;align-items:flex-start;gap:0.6rem;'>"
        f"<span style='width:14px;height:14px;border-radius:4px;background:rgba(0,210,255,0.24);"
        f"border:2px solid #00B8E6;margin-top:0.2rem;flex-shrink:0;'></span>"
        f"<div style='font-size:0.84rem;line-height:1.38;'>"
        f"<strong>Crossing Zone</strong> (cyan) — monitors pedestrians<br>"
        f"<span style='font-size:0.78rem;opacity:0.76;'>"
        f"x: {cfg.crossing_zone.x1:.2f}–{cfg.crossing_zone.x2:.2f} · "
        f"y: {cfg.crossing_zone.y1:.2f}–{cfg.crossing_zone.y2:.2f}</span></div></div>"
        f"<div style='display:flex;align-items:flex-start;gap:0.6rem;'>"
        f"<span style='width:14px;height:14px;border-radius:4px;background:{danger_color}33;"
        f"border:2px solid {danger_color};margin-top:0.2rem;flex-shrink:0;'></span>"
        f"<div style='font-size:0.84rem;line-height:1.38;'>"
        f"<strong>Danger Zone (Overlap)</strong> — tinted by live status (<code>{risk_level}</code>)<br>"
        f"<span style='font-size:0.78rem;opacity:0.76;'>Triggers HIGH RISK when both a pedestrian &amp; vehicle overlap.</span>"
        f"</div></div>"
        f"</div>"
        f"<div style='margin-top:0.85rem;padding-top:0.7rem;border-top:1px solid rgba(100,116,139,0.16);'>"
        f"<div style='font-size:0.73rem;font-weight:700;text-transform:uppercase;letter-spacing:0.05em;"
        f"opacity:0.72;margin-bottom:0.4rem;'>Confirmation Thresholds</div>"
        f"<div style='display:flex;flex-wrap:wrap;gap:0.4rem;font-size:0.78rem;'>"
        f"<span class='srs-pill' style='color:#16A34A;background:rgba(22,163,74,0.11);border:1px solid rgba(22,163,74,0.3);'>SAFE: Clear</span>"
        f"<span class='srs-pill' style='color:#D97706;background:rgba(217,119,6,0.11);border:1px solid rgba(217,119,6,0.3);'>CAUTION: {cfg.caution_confirm_frames}f</span>"
        f"<span class='srs-pill' style='color:#DC2626;background:rgba(220,38,38,0.11);border:1px solid rgba(220,38,38,0.3);'>HIGH RISK: {cfg.high_risk_confirm_frames}f</span>"
        f"</div></div></div>"
        f"<div style='font-size:0.75rem;opacity:0.72;margin-top:0.75rem;line-height:1.38;'>"
        f"Zones evaluate 2D bounding-box centers — not real-world distance or collision prediction."
        f"</div></div>"
    )


def render_risk_detection_page() -> None:
    """Section 2: Modern Stage 5 Risk Detection dashboard linked to Road Monitoring."""
    _ensure_rm_session_defaults()
    assessment: RiskAssessment = st.session_state.get("rm_last_risk", default_risk_assessment())
    risk_engine = st.session_state.get("rm_risk_engine")
    if not isinstance(risk_engine, RoadRiskEngine):
        risk_engine = RoadRiskEngine()
        st.session_state["rm_risk_engine"] = risk_engine
    stats: TrackSessionStats = st.session_state["rm_session_stats"]

    mon_status, mon_detail = _get_risk_page_monitoring_status()
    frames_done = stats.frames_processed
    last_frame = int(st.session_state.get("rm_last_frame_index", 0))
    last_ts = float(st.session_state.get("rm_last_timestamp", 0.0))

    # --- 1. Page Header with Clear Monitoring Status Indicator ---
    status_badge_key = (
        BADGE_OPENCV if "Active" in mon_status else (BADGE_SIMULATED if "Paused" in mon_status else BADGE_PLACEHOLDER)
    )
    hdr_col, stat_col = st.columns([2.7, 1.3])
    with hdr_col:
        render_page_header(
            "Risk Detection",
            "AI-powered pedestrian and vehicle conflict monitoring.",
            "alert",
        )
    with stat_col:
        status_pill_color = (
            "#16A34A" if "Active" in mon_status else ("#D97706" if "Paused" in mon_status else "#64748B")
        )
        st.markdown(
            f"<div style='text-align:right;padding-top:0.75rem;'>"
            f"{badge_html(status_badge_key, mon_status)}"
            f"<div style='font-size:0.74rem;color:{status_pill_color};margin-top:0.25rem;opacity:0.9;'>"
            f"{mon_detail}</div></div>",
            unsafe_allow_html=True,
        )

    if frames_done == 0 and st.session_state.get("rm_video_path") is None:
        st.info(
            "**No video loaded.** Open **Road Monitoring**, upload a traffic clip, and click "
            "**Start Monitoring** to stream live Stage 5 risk assessments into this dashboard."
        )

    # Map Stage 5 risk levels directly to the virtual roadside signal light.
    level_to_signal = {
        RISK_LEVEL_SAFE: RISK_SAFE,
        RISK_LEVEL_CAUTION: RISK_CAUTION,
        RISK_LEVEL_HIGH: RISK_DANGER,
    }
    signal_state = level_to_signal.get(assessment.level, RISK_SAFE)

    # --- 2 & 3. Prominent Live Risk Status + Vertical Virtual Roadside Signal ---
    hero_col, sig_col = st.columns([2.35, 1])
    with hero_col:
        st.markdown(
            _build_risk_assessment_hero_html(assessment, frames_done, last_frame, last_ts),
            unsafe_allow_html=True,
        )
    with sig_col:
        st.markdown(
            _build_vertical_signal_html(signal_state, assessment.level),
            unsafe_allow_html=True,
        )

    # --- 4. Responsive Risk Metric Cards (All 6 Requested Metrics) ---
    st.markdown("#### Risk Metrics")
    st.markdown(
        build_kpi_grid_html(
            [
                {
                    "label": "Pedestrians in danger zone",
                    "value": assessment.pedestrians_in_danger_zone,
                    "subtitle": "Overlap region",
                    "accent": "red" if assessment.pedestrians_in_danger_zone > 0 else "green",
                    "icon": "person",
                },
                {
                    "label": "Vehicles in danger zone",
                    "value": assessment.vehicles_in_danger_zone,
                    "subtitle": "Overlap region",
                    "accent": "amber" if assessment.vehicles_in_danger_zone > 0 else "green",
                    "icon": "car",
                },
                {
                    "label": "Risk events",
                    "value": assessment.risk_event_count,
                    "subtitle": "Confirmed by track ID",
                    "accent": "red" if assessment.risk_event_count > 0 else "slate",
                    "icon": "alert",
                },
                {
                    "label": "Pedestrians in crossing zone",
                    "value": assessment.pedestrians_in_crossing,
                    "subtitle": "Crossing area",
                    "accent": "indigo" if assessment.pedestrians_in_crossing > 0 else "blue",
                    "icon": "person",
                },
                {
                    "label": "Vehicles in approach zone",
                    "value": assessment.vehicles_in_approach,
                    "subtitle": "Approach area",
                    "accent": "amber" if assessment.vehicles_in_approach > 0 else "blue",
                    "icon": "car",
                },
                {
                    "label": "Frames analyzed",
                    "value": frames_done,
                    "subtitle": (
                        f"Last #{last_frame} ({format_timestamp(last_ts)})"
                        if frames_done > 0
                        else "Awaiting video"
                    ),
                    "accent": "indigo",
                    "icon": "layers",
                },
            ]
        ),
        unsafe_allow_html=True,
    )

    # --- 5. Active Pedestrian–Vehicle Conflict Pairs ---
    st.markdown("#### Active Conflict Pairs")
    conflict_lines = _format_conflict_pairs(assessment.active_conflict_pairs)
    st.markdown(
        _build_conflicts_html(conflict_lines, assessment.pending_confirmation),
        unsafe_allow_html=True,
    )

    # --- 6. Road-Zone Visualization & Readable Legend ---
    st.markdown("#### Road-Zone Visualization")
    zone_img_col, zone_desc_col = st.columns([1.35, 1])
    with zone_img_col:
        with st.container(border=True):
            try:
                diagram_jpeg = _build_zone_diagram_jpeg(risk_engine.config, assessment.level)
                st.image(
                    diagram_jpeg,
                    caption=(
                        f"Live zone configuration schematic from Road Monitoring "
                        f"(danger zone tinted by current status: {assessment.level})"
                    ),
                    width="stretch",
                )
            except VideoProcessingError:
                st.warning("Could not render zone diagram.")
    with zone_desc_col:
        st.markdown(
            _build_zone_legend_html(risk_engine.config, assessment.level),
            unsafe_allow_html=True,
        )

    # --- 7. Upcoming Modules (Clearly Marked Upcoming / Not Implemented) ---
    st.divider()
    st.markdown("#### Upcoming Risk Detection Modules")
    st.caption(
        "Active Pedestrian Crossing Detection is live above. The modules below are planned "
        "and are **not implemented yet** — no simulated or placeholder alerts are generated."
    )
    upcoming_specs = [
        spec
        for spec in get_risk_module_specs()
        if spec.name != "Pedestrian Crossing Detection"
    ]
    u_cols = st.columns(len(upcoming_specs))
    for col, spec in zip(u_cols, upcoming_specs):
        with col:
            render_placeholder_panel(
                spec.name,
                "Upcoming / Not Implemented",
                spec.description,
                [spec.honest_note],
                badge_key=BADGE_PLACEHOLDER,
            )


def _hazard_status_badge_html(status: str) -> str:
    """Return a consistent Light/Dark-safe pill badge for hazard report statuses."""
    palette = {
        "Pending": ("#D97706", "rgba(217, 119, 6, 0.12)", "rgba(217, 119, 6, 0.34)"),
        "Verified": ("#6366F1", "rgba(99, 102, 241, 0.12)", "rgba(99, 102, 241, 0.34)"),
        "Resolved": ("#16A34A", "rgba(22, 163, 74, 0.12)", "rgba(22, 163, 74, 0.34)"),
    }
    fg, bg, border = palette.get(status, ("#64748B", "rgba(100, 116, 139, 0.12)", "rgba(100, 116, 139, 0.32)"))
    return (
        f"<span class='srs-pill' style='color:{fg};background:{bg};"
        f"border:1px solid {border};'>{status}</span>"
    )


def render_hazard_reporting_page(db_status: dict) -> None:
    """Section 3: Citizen Hazard Reporting (FastAPI backend in multi-user mode, SQLite locally)."""
    import html as _html

    use_api = _use_api_backend()
    use_cloud_db = _use_cloud_db()
    api_client = _get_api_client() if use_api else None
    auth_token = st.session_state.get("auth_token")
    auth_user = st.session_state.get("auth_user") or {}
    auth_role = str(auth_user.get("role") or "")
    is_mod_or_admin = auth_role in ("moderator", "admin")

    st.session_state.setdefault("hr_last_submit_sig", None)
    st.session_state.setdefault("hr_submit_notice", None)
    st.session_state.setdefault("hr_uploader_gen", 0)

    # --- 1. Page Header ---
    if use_api:
        source_badge_text = "FastAPI + Central DB"
        source_kpi_sub = "Central backend API"
    elif use_cloud_db:
        source_badge_text = "Cloud PostgreSQL"
        source_kpi_sub = "Saved in PostgreSQL"
    elif IS_STREAMLIT_CLOUD:
        source_badge_text = "Cloud Demo (Ephemeral)"
        source_kpi_sub = "Session / container SQLite"
    else:
        source_badge_text = "Local SQLite Database"
        source_kpi_sub = "Saved in SQLite"

    if use_api:
        try:
            counts = api_client.get_hazard_counts()
        except APIClientError as exc:
            render_page_header(
                "Hazard Reporting",
                "Report road hazards and help protect other road users.",
                "map_pin",
            )
            st.error(
                f"Central Hazard Backend unavailable: {exc}\n\n"
                "Local SQLite fallback is intentionally disabled in API mode so data is never mixed."
            )
            return
    elif use_cloud_db:
        try:
            counts = cloud_get_hazard_counts()
        except Exception as exc:
            render_page_header(
                "Hazard Reporting",
                "Report road hazards and help protect other road users.",
                "map_pin",
            )
            st.error(f"Cloud PostgreSQL database unavailable: {exc}")
            return
    else:
        counts = get_hazard_counts(DB_PATH)

    hdr_col, info_col = st.columns([2.6, 1.4])
    with hdr_col:
        render_page_header(
            "Hazard Reporting",
            "Report road hazards and help protect other road users.",
            "map_pin",
        )
    with info_col:
        st.markdown(
            f"<div style='text-align:right;padding-top:0.85rem;'>"
            f"{badge_html(BADGE_AI if use_api else BADGE_OPENCV, source_badge_text)}"
            f"<div style='font-size:0.75rem;opacity:0.74;margin-top:0.25rem;'>"
            f"{counts['total']} total report(s) recorded</div></div>",
            unsafe_allow_html=True,
        )

    # --- 2. Statistics KPI Cards ---
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Total Reports", str(counts["total"]), source_kpi_sub, accent="blue", icon="file")
    with c2:
        render_kpi_card("Pending", str(counts["pending"]), "Awaiting verification", accent="amber", icon="clock")
    with c3:
        render_kpi_card("Verified", str(counts["verified"]), "Confirmed hazards", accent="indigo", icon="check")
    with c4:
        render_kpi_card("Resolved", str(counts["resolved"]), "Closed reports", accent="green", icon="shield")

    if st.session_state["hr_submit_notice"]:
        st.success(st.session_state["hr_submit_notice"])
        st.session_state["hr_submit_notice"] = None

    if IS_STREAMLIT_CLOUD and not use_api and not use_cloud_db:
        st.info(
            "**Cloud Demo Mode:** Hazard reports and uploaded photos are stored in ephemeral container "
            "storage and reset when the Streamlit Cloud container sleeps or restarts. Configure "
            "`DATABASE_URL` + `S3_*` (or `API_BASE_URL`) in Streamlit Secrets for permanent persistence."
        )
    elif use_cloud_db and not is_cloud_s3_configured():
        st.warning(
            "**Cloud DB Mode (No S3 Configured):** Reports persist in PostgreSQL, but photo uploads "
            "require S3-compatible object storage (`S3_BUCKET`, `S3_ACCESS_KEY_ID`, `S3_SECRET_ACCESS_KEY`)."
        )

    # --- 3. Filters Pre-read (shared cleanly by Map, Table & Details) ---
    all_reports_count = int(counts["total"])

    # --- 4. Report Submission Form (Left) + Spacious Interactive Map (Right) ---
    form_col, map_col = st.columns([1.05, 1.25])

    with form_col:
        st.markdown("#### Submit a Hazard Report")
        st.caption("Share clear details so authorities and nearby riders can stay informed.")

        # Photo uploader placed right above the form so citizens see a live preview immediately.
        with st.container(border=True):
            st.markdown(
                f"<div style='display:flex;align-items:center;justify-content:space-between;"
                f"flex-wrap:wrap;gap:0.4rem;margin-bottom:0.35rem;'>"
                f"<span style='display:inline-flex;align-items:center;gap:0.4rem;font-weight:700;font-size:0.9rem;'>"
                f"<span style='color:var(--primary-color,#2563EB);display:inline-flex;'>{icon_svg('file', 15)}</span>"
                f"Evidence Photo (Optional)</span>"
                f"<span style='font-size:0.74rem;opacity:0.74;'>"
                f"{', '.join(ext.upper() for ext in SUPPORTED_IMAGE_EXTENSIONS)} · Max {MAX_IMAGE_SIZE_MB} MB</span>"
                f"</div>",
                unsafe_allow_html=True,
            )
            photo_upload = st.file_uploader(
                f"Drag and drop a photo ({', '.join(ext.upper() for ext in SUPPORTED_IMAGE_EXTENSIONS)}, max {MAX_IMAGE_SIZE_MB} MB)",
                type=list(SUPPORTED_IMAGE_EXTENSIONS),
                accept_multiple_files=False,
                key=f"hr_photo_uploader_{st.session_state['hr_uploader_gen']}",
                label_visibility="collapsed",
            )
            if photo_upload is not None:
                size_bytes = len(photo_upload.getvalue())
                size_mb = size_bytes / (1024 * 1024)
                if size_mb > MAX_IMAGE_SIZE_MB:
                    st.error(
                        f"Selected image is {size_mb:.2f} MB — exceeds the {MAX_IMAGE_SIZE_MB} MB limit."
                    )
                else:
                    try:
                        st.image(
                            photo_upload.getvalue(),
                            caption=f"Preview: {photo_upload.name} ({size_mb:.2f} MB)",
                            width="stretch",
                        )
                    except Exception:
                        st.warning("Could not preview this file. Please choose a valid JPG or PNG image.")

        with st.form("hazard_report_form", clear_on_submit=True):
            st.markdown(
                f"<div style='font-size:0.75rem;font-weight:700;text-transform:uppercase;"
                f"letter-spacing:0.055em;color:var(--primary-color,#2563EB);margin-bottom:0.2rem;'>1. Hazard Details</div>",
                unsafe_allow_html=True,
            )
            hazard_category = st.selectbox(
                "Hazard category *",
                options=list(HAZARD_CATEGORIES),
                index=0,
            )
            title = st.text_input(
                "Short title *",
                max_chars=120,
                placeholder="e.g., Deep pothole near bus stop",
            )
            description = st.text_area(
                "Detailed description *",
                placeholder="Describe lane position, size, traffic impact, and lighting/visibility...",
                height=96,
            )

            st.markdown(
                f"<div style='font-size:0.75rem;font-weight:700;text-transform:uppercase;"
                f"letter-spacing:0.055em;color:#6366F1;margin:0.55rem 0 0.2rem 0;'>2. Date, Time &amp; Location</div>",
                unsafe_allow_html=True,
            )
            dt_col, tm_col = st.columns(2)
            now_dt = datetime.now()
            with dt_col:
                report_date = st.date_input("Reported date", value=now_dt.date())
            with tm_col:
                report_time = st.time_input("Reported time", value=now_dt.time().replace(second=0, microsecond=0))

            lat_col, lon_col = st.columns(2)
            with lat_col:
                lat_input = st.text_input(
                    "Latitude (optional)",
                    value="",
                    placeholder="e.g., 12.9716",
                    help="Valid range: -90 to 90. Leave blank if unknown.",
                )
            with lon_col:
                lon_input = st.text_input(
                    "Longitude (optional)",
                    value="",
                    placeholder="e.g., 77.5946",
                    help="Valid range: -180 to 180. Leave blank if unknown.",
                )
            st.caption(
                "Enter decimal coordinates manually or leave blank — no location is ever invented."
            )

            submitted = st.form_submit_button(
                "Submit Hazard Report",
                type="primary",
                width="stretch",
            )

        if use_api and not auth_token:
            st.info(
                "Sign in or register in the sidebar **Account & Security** panel to submit "
                "new hazard reports and attach photographs."
            )

        if submitted:
            reported_at = datetime.combine(report_date, report_time).strftime("%Y-%m-%d %H:%M:%S")
            photo_bytes = photo_upload.getvalue() if photo_upload is not None else b""
            photo_name = photo_upload.name if photo_upload is not None else ""
            submit_sig = (
                hazard_category,
                title.strip(),
                description.strip(),
                lat_input.strip(),
                lon_input.strip(),
                reported_at,
                photo_name,
                len(photo_bytes),
            )

            if submit_sig == st.session_state.get("hr_last_submit_sig"):
                st.warning("Duplicate submission ignored — this report was just saved.")
            elif use_api:
                if not auth_token:
                    st.error("Please sign in via **Account & Security** in the sidebar before submitting a report.")
                else:
                    try:
                        lat_val, lon_val = parse_optional_coordinates(lat_input, lon_input)
                        created = api_client.create_hazard(
                            token=auth_token,
                            hazard_type=hazard_category,
                            title=title,
                            description=description,
                            latitude=lat_val,
                            longitude=lon_val,
                            reported_at=reported_at,
                        )
                        new_id = int(created["id"])
                        photo_warning = None
                        if photo_upload is not None:
                            try:
                                api_client.upload_hazard_photo(
                                    token=auth_token,
                                    hazard_id=new_id,
                                    file_bytes=photo_bytes,
                                    filename=photo_name,
                                )
                            except APIClientError as p_exc:
                                _handle_api_auth_expiry(p_exc)
                                photo_warning = str(p_exc)
                        st.session_state["hr_last_submit_sig"] = submit_sig
                        st.session_state["hr_uploader_gen"] += 1
                        if photo_warning:
                            st.session_state["hr_submit_notice"] = (
                                f"Hazard report **#{new_id}** saved, but photo upload failed: {photo_warning}"
                            )
                        else:
                            st.session_state["hr_submit_notice"] = (
                                f"Hazard report **#{new_id}** ({hazard_category}) saved to the central backend."
                            )
                        st.rerun()
                    except GeoValidationError as exc:
                        st.error(f"Could not save report: {exc}")
                    except APIClientError as exc:
                        _handle_api_auth_expiry(exc)
                        st.error(f"Could not save report: {exc}")
            elif use_cloud_db:
                saved_filename = None
                try:
                    if photo_upload is not None:
                        saved_filename = cloud_save_hazard_photo(photo_bytes, photo_name)

                    new_id = cloud_create_hazard_report(
                        hazard_type=hazard_category,
                        title=title,
                        description=description,
                        photo_path=saved_filename,
                        latitude=lat_input,
                        longitude=lon_input,
                        reported_at=reported_at,
                        status=HAZARD_STATUS_PENDING,
                    )
                    st.session_state["hr_last_submit_sig"] = submit_sig
                    st.session_state["hr_uploader_gen"] += 1
                    st.session_state["hr_submit_notice"] = (
                        f"Hazard report **#{new_id}** ({hazard_category}) saved to Cloud PostgreSQL."
                    )
                    st.rerun()
                except Exception as exc:
                    cloud_delete_hazard_photo(saved_filename)
                    st.error(f"Could not save report: {exc}")
            else:
                saved_filename = None
                try:
                    if photo_upload is not None:
                        saved_filename = save_hazard_image(photo_bytes, photo_name)

                    new_id = create_hazard_report(
                        hazard_type=hazard_category,
                        title=title,
                        description=description,
                        photo_path=saved_filename,
                        latitude=lat_input,
                        longitude=lon_input,
                        reported_at=reported_at,
                        status=HAZARD_STATUS_PENDING,
                        db_path=DB_PATH,
                    )
                    st.session_state["hr_last_submit_sig"] = submit_sig
                    st.session_state["hr_uploader_gen"] += 1
                    st.session_state["hr_submit_notice"] = (
                        f"Hazard report **#{new_id}** ({hazard_category}) saved successfully."
                    )
                    st.rerun()
                except HazardValidationError as exc:
                    if saved_filename:
                        orphan = resolve_hazard_image_path(saved_filename)
                        if orphan:
                            try:
                                orphan.unlink()
                            except OSError:
                                pass
                    st.error(f"Could not save report: {exc}")
                except Exception as exc:
                    if saved_filename:
                        orphan = resolve_hazard_image_path(saved_filename)
                        if orphan:
                            try:
                                orphan.unlink()
                            except OSError:
                                pass
                    st.error(f"Database error while saving report: {exc}")

    # --- 5. Filters & Report Management ---
    st.divider()
    st.markdown("#### Reported Hazards & Filters")
    with st.container(border=True):
        flt1, flt2, flt3 = st.columns([1.2, 1.2, 0.9])
        with flt1:
            category_filter = st.selectbox(
                "Filter by category",
                options=["All"] + list(HAZARD_CATEGORIES),
                key="hr_category_filter",
            )
        with flt2:
            status_filter = st.selectbox(
                "Filter by status",
                options=["All"] + list(HAZARD_STATUSES),
                key="hr_status_filter",
            )
        if use_api:
            try:
                filtered_reports = api_client.list_hazards(
                    category=category_filter,
                    status=status_filter,
                    token=auth_token,
                )
            except APIClientError as exc:
                _handle_api_auth_expiry(exc)
                st.error(f"Could not load hazard reports from backend: {exc}")
                filtered_reports = []
        elif use_cloud_db:
            try:
                filtered_reports = cloud_list_hazards(
                    category=category_filter,
                    status=status_filter,
                )
            except Exception as exc:
                st.error(f"Could not load hazard reports from PostgreSQL: {exc}")
                filtered_reports = []
        else:
            filtered_reports = list_hazard_reports(
                category=category_filter,
                status=status_filter,
                db_path=DB_PATH,
            )
        with flt3:
            st.markdown(
                f"<div style='padding-top:1.75rem;text-align:right;'>"
                f"<span class='srs-pill' style='color:var(--primary-color,#2563EB);background:rgba(37,99,235,0.10);"
                f"border:1px solid rgba(37,99,235,0.28);'>"
                f"Showing {len(filtered_reports)} of {all_reports_count}</span></div>",
                unsafe_allow_html=True,
            )

    # Render spacious interactive map in the right column alongside the form.
    with map_col:
        st.markdown("#### Interactive Hazard Map")
        st.caption("Filtered reports with valid coordinates appear as color-coded markers below.")
        markers = build_map_markers(filtered_reports)
        fmap = build_hazard_map(filtered_reports)
        with st.container(border=True):
            if fmap is not None:
                try:
                    from streamlit_folium import st_folium

                    st_folium(fmap, height=540, width=None, returned_objects=[], key="hr_hazard_map")
                    st.markdown(
                        f"<div style='display:flex;justify-content:space-between;align-items:center;"
                        f"flex-wrap:wrap;gap:0.5rem;margin-top:0.55rem;font-size:0.78rem;'>"
                        f"<span style='opacity:0.82;'>Plotting <strong>{len(markers)}</strong> report(s) with coordinates</span>"
                        f"<span style='display:inline-flex;gap:0.65rem;flex-wrap:wrap;'>"
                        f"<span><span class='srs-status-dot' style='background:#D97706;'></span>Pending</span>"
                        f"<span><span class='srs-status-dot' style='background:#DC2626;'></span>Verified</span>"
                        f"<span><span class='srs-status-dot' style='background:#16A34A;'></span>Resolved</span>"
                        f"</span></div>",
                        unsafe_allow_html=True,
                    )
                except Exception as exc:
                    st.warning(f"Map could not be rendered right now: {exc}")
            else:
                st.markdown(
                    f"""
                    <div class="srs-placeholder-frame" style="padding:5.5rem 1.5rem;margin:0.25rem 0;">
                        <div style="display:inline-flex;align-items:center;justify-content:center;
                            width:46px;height:46px;border-radius:12px;color:#2563EB;
                            background:rgba(37,99,235,0.12);border:1px solid rgba(37,99,235,0.28);
                            margin-bottom:0.65rem;">{icon_svg('map_pin', 22)}</div>
                        <div style="font-size:1.05rem;font-weight:700;margin-bottom:0.35rem;">
                            No Mappable Hazard Coordinates Yet
                        </div>
                        <div style="font-size:0.86rem;opacity:0.8;max-width:420px;margin:0 auto;">
                            Submit a report with valid latitude and longitude to display markers
                            here. Reports without coordinates still appear in the table below.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    if not filtered_reports:
        st.markdown(
            f"""
            <div class="srs-placeholder-frame" style="padding:2rem 1.25rem;">
                <div style="font-size:0.98rem;font-weight:700;margin-bottom:0.25rem;">
                    No Matching Hazard Reports
                </div>
                <div style="font-size:0.85rem;opacity:0.78;">
                    Adjust the category or status filter above, or submit a new hazard report.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    table_rows = []
    for rep in filtered_reports:
        has_coords = has_valid_coordinates(rep.get("latitude"), rep.get("longitude"))
        table_rows.append(
            {
                "ID": int(rep["id"]),
                "Category": rep.get("hazard_type") or "",
                "Title": rep.get("title") or "(No title)",
                "Status": rep.get("status") or HAZARD_STATUS_PENDING,
                "Latitude": f"{float(rep['latitude']):.6f}" if has_coords else "Not provided",
                "Longitude": f"{float(rep['longitude']):.6f}" if has_coords else "Not provided",
                "Reported At": rep.get("created_at") or "",
                "Photo": "Yes" if rep.get("photo_path") else "No",
            }
        )
    st.dataframe(pd.DataFrame(table_rows), width="stretch", hide_index=True)

    st.markdown(
        f"<div style='display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;"
        f"gap:0.4rem;margin:0.85rem 0 0.3rem 0;'>"
        f"<span style='font-size:1.04rem;font-weight:700;'>Report Details &amp; Status Management</span>"
        f"<span style='display:inline-flex;gap:0.35rem;flex-wrap:wrap;'>"
        f"{_hazard_status_badge_html('Pending')}"
        f"{_hazard_status_badge_html('Verified')}"
        f"{_hazard_status_badge_html('Resolved')}"
        f"</span></div>",
        unsafe_allow_html=True,
    )
    id_options = [int(r["id"]) for r in filtered_reports]
    label_map = {
        int(r["id"]): f"#{r['id']} — {r.get('hazard_type')} | {r.get('title') or '(No title)'} ({r.get('status')})"
        for r in filtered_reports
    }
    selected_id = st.selectbox(
        "Select a report to view details",
        options=id_options,
        format_func=lambda rid: label_map.get(rid, f"#{rid}"),
        key="hr_selected_report_id",
    )

    if use_api:
        try:
            selected_report = api_client.get_hazard(int(selected_id), token=auth_token)
        except APIClientError as exc:
            _handle_api_auth_expiry(exc)
            if exc.status_code == 404:
                st.warning("Selected report could not be found in the central backend.")
            else:
                st.error(f"Could not load report details: {exc}")
            return
    elif use_cloud_db:
        try:
            selected_report = cloud_get_hazard_report(int(selected_id))
        except Exception as exc:
            st.error(f"Could not load report details from PostgreSQL: {exc}")
            return
        if selected_report is None:
            st.warning("Selected report could not be found in the database.")
            return
    else:
        selected_report = get_hazard_report(int(selected_id), db_path=DB_PATH)
        if selected_report is None:
            st.warning("Selected report could not be found in the database.")
            return

    detail_col, photo_col = st.columns([1.25, 1])
    with detail_col:
        with st.container(border=True):
            rep_status = str(selected_report.get("status") or HAZARD_STATUS_PENDING)
            rep_title = _html.escape(str(selected_report.get("title") or "(No title)"))
            rep_cat = _html.escape(str(selected_report.get("hazard_type") or ""))
            rep_time = _html.escape(str(selected_report.get("created_at") or ""))
            has_rep_coords = has_valid_coordinates(
                selected_report.get("latitude"),
                selected_report.get("longitude"),
            )
            coords_text = (
                f"{float(selected_report['latitude']):.6f}, {float(selected_report['longitude']):.6f}"
                if has_rep_coords
                else "Not provided"
            )

            st.markdown(
                f"<div style='display:flex;justify-content:space-between;align-items:flex-start;"
                f"flex-wrap:wrap;gap:0.5rem;margin-bottom:0.75rem;'>"
                f"<div>"
                f"<div style='font-size:0.72rem;font-weight:700;text-transform:uppercase;"
                f"letter-spacing:0.055em;opacity:0.68;'>Report #{selected_report['id']}</div>"
                f"<div style='font-size:1.12rem;font-weight:750;margin-top:0.08rem;'>{rep_title}</div>"
                f"</div>"
                f"{_hazard_status_badge_html(rep_status)}</div>"
                f"<div style='display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));"
                f"gap:0.55rem;margin-bottom:0.85rem;'>"
                f"<div style='padding:0.55rem 0.7rem;border-radius:9px;"
                f"background:rgba(37,99,235,0.055);border:1px solid rgba(37,99,235,0.16);'>"
                f"<div style='font-size:0.69rem;font-weight:700;text-transform:uppercase;opacity:0.68;'>Category</div>"
                f"<div style='font-size:0.88rem;font-weight:650;'>{rep_cat}</div></div>"
                f"<div style='padding:0.55rem 0.7rem;border-radius:9px;"
                f"background:rgba(99,102,241,0.055);border:1px solid rgba(99,102,241,0.16);'>"
                f"<div style='font-size:0.69rem;font-weight:700;text-transform:uppercase;opacity:0.68;'>Reported At</div>"
                f"<div style='font-size:0.84rem;font-weight:650;'>{rep_time}</div></div>"
                f"<div style='padding:0.55rem 0.7rem;border-radius:9px;"
                f"background:rgba(100,116,139,0.06);border:1px solid rgba(100,116,139,0.18);'>"
                f"<div style='font-size:0.69rem;font-weight:700;text-transform:uppercase;opacity:0.68;'>Coordinates</div>"
                f"<div style='font-size:0.84rem;font-weight:650;'>{coords_text}</div></div>"
                f"</div>",
                unsafe_allow_html=True,
            )

            st.markdown("**Description**")
            st.write(selected_report.get("description") or "")

            st.divider()
            st.markdown("**Update Status** *(explicit user action required)*")
            status_idx = (
                list(HAZARD_STATUSES).index(rep_status)
                if rep_status in HAZARD_STATUSES
                else 0
            )
            us_col1, us_col2 = st.columns([1.4, 1])
            with us_col1:
                new_status = st.selectbox(
                    "New status",
                    options=list(HAZARD_STATUSES),
                    index=status_idx,
                    key=f"hr_new_status_{selected_report['id']}",
                    label_visibility="collapsed",
                )
            with us_col2:
                update_clicked = st.button(
                    "Update Status",
                    type="primary",
                    width="stretch",
                    key=f"hr_update_status_btn_{selected_report['id']}",
                    disabled=(new_status == rep_status),
                )
            if update_clicked:
                if use_api:
                    if not auth_token:
                        st.error("Please sign in as a Moderator or Administrator to update report status.")
                    else:
                        try:
                            api_client.update_hazard_status(
                                token=auth_token,
                                hazard_id=int(selected_report["id"]),
                                new_status=new_status,
                            )
                            st.session_state["hr_submit_notice"] = (
                                f"Report **#{selected_report['id']}** status updated to **{new_status}**."
                            )
                            st.rerun()
                        except APIClientError as exc:
                            _handle_api_auth_expiry(exc)
                            st.error(str(exc))
                elif use_cloud_db:
                    try:
                        updated = cloud_update_hazard_status(int(selected_report["id"]), new_status)
                        if updated:
                            st.session_state["hr_submit_notice"] = (
                                f"Report **#{selected_report['id']}** status updated to **{new_status}**."
                            )
                            st.rerun()
                        else:
                            st.error("Report could not be updated.")
                    except Exception as exc:
                        st.error(str(exc))
                else:
                    try:
                        updated = update_hazard_status(
                            int(selected_report["id"]),
                            new_status,
                            db_path=DB_PATH,
                        )
                        if updated:
                            st.session_state["hr_submit_notice"] = (
                                f"Report **#{selected_report['id']}** status updated to **{new_status}**."
                            )
                            st.rerun()
                        else:
                            st.error("Report could not be updated.")
                    except HazardValidationError as exc:
                        st.error(str(exc))

            if use_api and is_mod_or_admin:
                if st.button(
                    "Delete Report",
                    key=f"hr_delete_btn_{selected_report['id']}",
                    help="Permanently deletes this hazard report and its stored photo (Moderator/Admin only).",
                ):
                    try:
                        api_client.delete_hazard(token=auth_token, hazard_id=int(selected_report["id"]))
                        st.session_state["hr_submit_notice"] = f"Report **#{selected_report['id']}** deleted."
                        st.rerun()
                    except APIClientError as exc:
                        _handle_api_auth_expiry(exc)
                        st.error(str(exc))

    with photo_col:
        with st.container(border=True):
            st.markdown(
                f"<div style='display:flex;align-items:center;gap:0.4rem;font-weight:700;"
                f"font-size:0.94rem;margin-bottom:0.55rem;'>"
                f"<span style='color:#2563EB;display:inline-flex;'>{icon_svg('file', 16)}</span>"
                f"Uploaded Photograph</div>",
                unsafe_allow_html=True,
            )
            stored_photo = selected_report.get("photo_path")
            if not stored_photo:
                st.markdown(
                    f"<div class='srs-placeholder-frame' style='padding:2.6rem 1rem;margin:0.2rem 0;'>"
                    f"<div style='font-size:0.95rem;font-weight:600;margin-bottom:0.25rem;'>No Photo Attached</div>"
                    f"<div style='font-size:0.82rem;opacity:0.76;'>This report was submitted without an image.</div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
            elif use_api:
                try:
                    img_bytes = api_client.get_hazard_photo_bytes(int(selected_report["id"]))
                    if img_bytes is None:
                        st.warning("Stored image is missing or unavailable in object storage.")
                    else:
                        st.image(img_bytes, width="stretch", caption=f"Report #{selected_report['id']} photo")
                except APIClientError as exc:
                    st.warning(f"Could not retrieve stored image from backend: {exc}")
            elif use_cloud_db:
                img_bytes = cloud_load_hazard_photo_bytes(stored_photo)
                if img_bytes is None:
                    st.warning("Stored image is unavailable in cloud object storage.")
                else:
                    st.image(img_bytes, width="stretch", caption=f"Report #{selected_report['id']} photo")
            else:
                img_path = resolve_hazard_image_path(stored_photo)
                if img_path is None:
                    st.warning("Stored image file is missing or unavailable on disk.")
                else:
                    try:
                        st.image(str(img_path), width="stretch", caption=f"Report #{selected_report['id']} photo")
                    except Exception:
                        st.warning("Stored image could not be decoded for display.")


def _render_browser_gps_helper() -> None:
    """Zero-dependency HTML5 geolocation helper with Light & Dark mode contrast."""
    html_widget = """
    <style>
    body { margin: 0; font-family: system-ui, -apple-system, sans-serif; color: #172033; background: transparent; }
    .box {
        padding: 11px 13px;
        border: 1px solid rgba(37, 99, 235, 0.24);
        border-radius: 11px;
        background: rgba(37, 99, 235, 0.055);
        font-size: 13px;
    }
    .btn {
        background: linear-gradient(135deg, #2563EB, #3B6EF5); color: #FFFFFF; border: none; border-radius: 8px;
        padding: 8px 15px; cursor: pointer; font-weight: 600; font-size: 13px;
        box-shadow: 0 2px 6px rgba(37, 99, 235, 0.28);
    }
    .btn:hover { background: #1D4ED8; }
    .msg { margin-top: 8px; color: #64748B; line-height: 1.4; }
    @media (prefers-color-scheme: dark) {
        body { color: #F1F5F9; }
        .msg { color: #CBD5E1; }
    }
    </style>
    <div class="box">
        <button id="gpsBtn" type="button" class="btn">Capture Device GPS Location</button>
        <div id="gpsStatus" class="msg">
            Click the button above to request browser location permission.
        </div>
    </div>
    <script>
    const btn = document.getElementById('gpsBtn');
    const out = document.getElementById('gpsStatus');
    btn.addEventListener('click', () => {
        if (!navigator.geolocation) {
            out.style.color = '#dc2626';
            out.textContent = 'Browser geolocation is not supported on this device/browser.';
            return;
        }
        out.style.color = '#2563EB';
        out.textContent = 'Requesting location permission...';
        navigator.geolocation.getCurrentPosition(
            (pos) => {
                const lat = pos.coords.latitude.toFixed(6);
                const lon = pos.coords.longitude.toFixed(6);
                const acc = Math.round(pos.coords.accuracy || 0);
                out.style.color = '#16a34a';
                out.innerHTML =
                    '<b>Captured:</b> Latitude <code>' + lat + '</code> | ' +
                    'Longitude <code>' + lon + '</code> (&plusmn;' + acc + ' m)<br>' +
                    '<span style="font-size:12px;">Copy these values into the Latitude/Longitude boxes below.</span>';
            },
            (err) => {
                out.style.color = '#dc2626';
                if (err.code === 1) {
                    out.textContent = 'Location permission denied (or blocked by browser iframe policy). Enter coordinates manually below.';
                } else if (err.code === 2) {
                    out.textContent = 'Device GPS position is unavailable. Enter coordinates manually below.';
                } else {
                    out.textContent = 'Location request timed out. Enter coordinates manually below.';
                }
            },
            { enableHighAccuracy: true, timeout: 10000, maximumAge: 0 }
        );
    });
    </script>
    """
    st.iframe(html_widget, height=112)


def _build_rider_alert_banner_html(level: str, message: str, source_badge: str) -> str:
    style = ALERT_LEVEL_STYLES.get(level, ALERT_LEVEL_STYLES[ALERT_LEVEL_SAFE])
    svg_name = "shield" if level == ALERT_LEVEL_SAFE else "alert"
    return (
        f"<div class='srs-risk-banner' style='"
        f"background:linear-gradient(120deg,{style['bg']},var(--secondary-background-color) 76%);"
        f"border:1px solid {style['border']};"
        f"border-left:5px solid {style['color']};margin:0.55rem 0 0.9rem 0;'>"
        f"<div style='display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.4rem;'>"
        f"<span style='display:inline-flex;align-items:center;gap:0.35rem;font-size:0.72rem;"
        f"font-weight:700;text-transform:uppercase;letter-spacing:0.05em;color:{style['color']};'>"
        f"{icon_svg(svg_name, 14)} Proximity Alert Status</span>"
        f"<span class='srs-pill' style='color:{style['color']};background:{style['bg']};"
        f"border:1px solid {style['border']};'>{source_badge}</span>"
        f"</div>"
        f"<div style='font-size:1.42rem;font-weight:800;color:{style['color']};margin:0.18rem 0;'>"
        f"{level}</div>"
        f"<div style='font-size:0.89rem;line-height:1.45;opacity:0.92;'>{message}</div>"
        f"</div>"
    )


def _rider_severity_colors(level: str) -> tuple:
    """Return `(fg, bg, border)` for Rider Alerts severities (Light/Dark safe)."""
    palette = {
        ALERT_LEVEL_HIGH: ("#DC2626", "rgba(220, 38, 38, 0.11)", "rgba(220, 38, 38, 0.34)"),
        ALERT_LEVEL_WARNING: ("#EA580C", "rgba(234, 88, 12, 0.11)", "rgba(234, 88, 12, 0.34)"),
        ALERT_LEVEL_CAUTION: ("#D97706", "rgba(217, 119, 6, 0.11)", "rgba(217, 119, 6, 0.34)"),
        ALERT_LEVEL_SAFE: ("#16A34A", "rgba(22, 163, 74, 0.11)", "rgba(22, 163, 74, 0.32)"),
    }
    return palette.get(level, palette[ALERT_LEVEL_SAFE])


def _rider_kpi_grid_html(high_val: str, warn_val: str, caut_val: str, total_val: str, radius_label: str) -> str:
    """Render the 4 requested Alert Summary KPI cards (Red, Orange, Amber, Blue)."""
    items = (
        ("High Alerts", high_val, "Critical proximity", "#DC2626", "rgba(220,38,38,0.09)", "rgba(220,38,38,0.14)", "rgba(220,38,38,0.28)", "alert"),
        ("Warnings", warn_val, "Elevated caution", "#EA580C", "rgba(234,88,12,0.09)", "rgba(234,88,12,0.14)", "rgba(234,88,12,0.28)", "alert"),
        ("Cautions", caut_val, "Outer alert ring", "#D97706", "rgba(217,119,6,0.09)", "rgba(217,119,6,0.14)", "rgba(217,119,6,0.28)", "clock"),
        ("Nearby Hazards", total_val, radius_label, "#2563EB", "rgba(37,99,235,0.085)", "rgba(37,99,235,0.13)", "rgba(37,99,235,0.26)", "radar"),
    )
    cards = []
    for label, val, sub, color, bg, icon_bg, border, ico in items:
        cards.append(
            f"<div class='srs-card srs-kpi-card' style='"
            f"background:linear-gradient(135deg,{bg} 0%,var(--secondary-background-color) 68%);"
            f"border-color:{border};border-top:3px solid {color};'>"
            f"<div><div class='srs-kpi-top'>"
            f"<span class='srs-kpi-label'>{label}</span>"
            f"<span class='srs-kpi-icon' style='color:{color};background:{icon_bg};"
            f"border:1px solid {border};'>{icon_svg(ico, 15)}</span>"
            f"</div><div class='srs-kpi-value'>{val}</div></div>"
            f"<div class='srs-kpi-sub'>{sub}</div></div>"
        )
    return f"<div class='srs-kpi-grid'>{''.join(cards)}</div>"


def render_rider_alerts_page() -> None:
    """Section 4: Modern GPS-Based Rider Safety Alerts backed by Stage 6 SQLite."""
    import html as _html

    st.session_state.setdefault("ra_alert_tracker", RiderAlertTracker(ALERT_COOLDOWN_SECONDS))
    st.session_state.setdefault("ra_recent_alerts", [])
    st.session_state.setdefault("ra_alert_history", [])
    st.session_state.setdefault("ra_manual_lat", "")
    st.session_state.setdefault("ra_manual_lon", "")

    use_api = _use_api_backend()
    use_cloud_db = _use_cloud_db()
    api_client = _get_api_client() if use_api else None
    auth_token = st.session_state.get("auth_token")

    # Always read latest active hazard reports (FastAPI, Cloud PostgreSQL, or local SQLite).
    if use_api:
        try:
            all_reports = api_client.list_hazards(token=auth_token)
        except APIClientError as exc:
            _handle_api_auth_expiry(exc)
            render_page_header(
                "Rider Safety Alerts",
                "Stay informed about nearby road hazards and dangerous locations.",
                "shield",
            )
            st.error(
                f"Central Hazard Backend unavailable: {exc}\n\n"
                "Local SQLite fallback is intentionally disabled in API mode so data is never mixed."
            )
            return
    elif use_cloud_db:
        try:
            all_reports = cloud_list_hazards()
        except Exception as exc:
            render_page_header(
                "Rider Safety Alerts",
                "Stay informed about nearby road hazards and dangerous locations.",
                "shield",
            )
            st.error(f"Cloud PostgreSQL database unavailable: {exc}")
            return
    else:
        all_reports = list_hazard_reports(db_path=DB_PATH)
    active_mappable = [
        r
        for r in all_reports
        if str(r.get("status") or HAZARD_STATUS_PENDING) in ACTIVE_ALERT_STATUSES
        and has_valid_coordinates(r.get("latitude"), r.get("longitude"))
    ]

    # --- 1. Page Header with Safety-Themed Icon ---
    hdr_col, stat_col = st.columns([2.7, 1.3])
    with hdr_col:
        render_page_header(
            "Rider Safety Alerts",
            "Stay informed about nearby road hazards and dangerous locations.",
            "shield",
        )
    with stat_col:
        st.markdown(
            f"<div style='text-align:right;padding-top:0.55rem;'>"
            f"{badge_html(BADGE_AI if active_mappable else BADGE_PLACEHOLDER, f'{len(active_mappable)} Active Mappable')}"
            f"<div style='font-size:0.74rem;opacity:0.72;margin-top:0.22rem;'>"
            f"Pending &amp; Verified only · Haversine distance</div></div>",
            unsafe_allow_html=True,
        )

    with st.expander("Configure proximity alert thresholds & cooldown", expanded=False):
        tc1, tc2, tc3, tc4 = st.columns(4)
        with tc1:
            high_r = st.number_input(
                "HIGH ALERT (m)",
                min_value=20,
                max_value=500,
                value=int(ALERT_HIGH_RADIUS_M),
                step=10,
                key="ra_high_radius",
            )
        with tc2:
            warn_r = st.number_input(
                "WARNING (m)",
                min_value=50,
                max_value=1000,
                value=int(ALERT_WARNING_RADIUS_M),
                step=25,
                key="ra_warn_radius",
            )
        with tc3:
            caut_r = st.number_input(
                "CAUTION (m)",
                min_value=100,
                max_value=3000,
                value=int(ALERT_CAUTION_RADIUS_M),
                step=50,
                key="ra_caut_radius",
            )
        with tc4:
            cooldown_s = st.number_input(
                "Alert cooldown (s)",
                min_value=0,
                max_value=600,
                value=int(ALERT_COOLDOWN_SECONDS),
                step=10,
                key="ra_cooldown_s",
            )

    tracker: RiderAlertTracker = st.session_state["ra_alert_tracker"]
    tracker.cooldown_seconds = float(cooldown_s)

    # --- 2. Location Selection Section ---
    with st.container(border=True):
        mode_col, refresh_col = st.columns([3.0, 1.1])
        with mode_col:
            loc_mode = st.radio(
                "Rider location source",
                options=["Manual Coordinates", "Browser GPS (Device)", "Demo Location (Test Only)"],
                horizontal=True,
                key="ra_loc_mode",
            )
        with refresh_col:
            st.markdown("<div style='height:0.35rem;'></div>", unsafe_allow_html=True)
            if st.button("Refresh Hazards / Alert Check", type="primary", width="stretch", key="ra_refresh_btn"):
                pass  # Triggers clean re-read of SQLite & alert evaluation without resetting tracker.

        mode_cards = (
            ("Manual Coordinates", "map_pin", "#2563EB", "Type decimal latitude and longitude directly."),
            ("Browser GPS (Device)", "navigation", "#6366F1", "Request permission and paste captured coordinates."),
            ("Demo Location (Test Only)", "radar", "#D97706", "Simulated offset near a hazard for testing only."),
        )
        mc_html = []
        for m_name, m_ico, m_col, m_desc in mode_cards:
            active = loc_mode == m_name
            card_bg = f"linear-gradient(120deg,{m_col}18,var(--secondary-background-color) 75%)" if active else "transparent"
            card_bd = f"{m_col}66" if active else "rgba(100,116,139,0.20)"
            left_bar = f"3.5px solid {m_col}" if active else "1px solid rgba(100,116,139,0.20)"
            mc_html.append(
                f"<div style='padding:0.58rem 0.78rem;border-radius:10px;border:1px solid {card_bd};"
                f"border-left:{left_bar};background:{card_bg};display:flex;align-items:flex-start;gap:0.55rem;'>"
                f"<span style='color:{m_col};margin-top:0.12rem;display:inline-flex;flex-shrink:0;'>{icon_svg(m_ico, 15)}</span>"
                f"<div><div style='font-size:0.83rem;font-weight:700;line-height:1.25;'>{m_name}</div>"
                f"<div style='font-size:0.75rem;opacity:0.75;line-height:1.3;margin-top:0.08rem;'>{m_desc}</div></div></div>"
            )
        st.markdown(
            f"<div style='display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));"
            f"gap:0.55rem;margin:0.2rem 0 0.75rem 0;'>{''.join(mc_html)}</div>",
            unsafe_allow_html=True,
        )

        rider_lat = None
        rider_lon = None
        location_label = "Not Set"
        coord_error = None

        if loc_mode == "Manual Coordinates":
            c_lat, c_lon = st.columns(2)
            with c_lat:
                raw_lat = st.text_input(
                    "Rider latitude",
                    key="ra_manual_lat",
                    placeholder="e.g., 12.9716",
                    help="Enter decimal degrees (-90 to 90). Left blank by default.",
                )
            with c_lon:
                raw_lon = st.text_input(
                    "Rider longitude",
                    key="ra_manual_lon",
                    placeholder="e.g., 77.5946",
                    help="Enter decimal degrees (-180 to 180). Left blank by default.",
                )
            try:
                rider_lat, rider_lon = parse_optional_coordinates(raw_lat, raw_lon)
                if rider_lat is not None and rider_lon is not None:
                    location_label = "Manual Entry"
            except GeoValidationError as exc:
                coord_error = str(exc)

        elif loc_mode == "Browser GPS (Device)":
            gps_consent = st.checkbox(
                "I consent to requesting my browser location for one-time hazard distance checking (never stored on server).",
                value=False,
                key="ra_gps_consent",
            )
            if gps_consent:
                _render_browser_gps_helper()
            else:
                st.info("Enable location consent above before requesting device GPS permission.")
            st.caption(
                "Copy and paste the captured latitude and longitude below to check nearby hazards. "
                "Automatic background GPS sync is not used in this prototype."
            )
            c_lat, c_lon = st.columns(2)
            with c_lat:
                gps_lat_in = st.text_input("Captured latitude", key="ra_gps_lat", placeholder="Paste latitude")
            with c_lon:
                gps_lon_in = st.text_input("Captured longitude", key="ra_gps_lon", placeholder="Paste longitude")
            try:
                rider_lat, rider_lon = parse_optional_coordinates(gps_lat_in, gps_lon_in)
                if rider_lat is not None and rider_lon is not None:
                    location_label = "Live GPS (Browser)"
            except GeoValidationError as exc:
                coord_error = str(exc)

        else:
            st.warning(
                "**DEMO DATA — Not Real GPS:** Coordinates below are explicitly simulated "
                "for testing proximity alerts and alert reactivation."
            )
            if active_mappable:
                ref_options = {
                    int(r["id"]): f"#{r['id']} {r.get('hazard_type')} — {r.get('title') or '(No title)'}"
                    for r in active_mappable
                }
                d1, d2 = st.columns([1.3, 1])
                with d1:
                    ref_id = st.selectbox(
                        "Demo reference hazard",
                        options=list(ref_options.keys()),
                        format_func=lambda rid: ref_options[rid],
                        key="ra_demo_ref_hazard",
                    )
                with d2:
                    offset_m = st.slider(
                        "Demo offset north of hazard (metres)",
                        min_value=0,
                        max_value=1000,
                        value=200,
                        step=20,
                        key="ra_demo_offset_m",
                    )
                ref_rep = next(r for r in active_mappable if int(r["id"]) == int(ref_id))
                rider_lat, rider_lon = offset_coordinates_north(
                    float(ref_rep["latitude"]),
                    float(ref_rep["longitude"]),
                    float(offset_m),
                )
            else:
                rider_lat, rider_lon = DEMO_LOCATION_LAT, DEMO_LOCATION_LON
            location_label = "Demo Data (Not Real GPS)"

        if coord_error:
            st.error(coord_error)
        elif rider_lat is not None and rider_lon is not None:
            st.markdown(
                f"<div style='display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;"
                f"gap:0.4rem;margin-top:0.4rem;padding:0.48rem 0.78rem;border-radius:9px;"
                f"background:rgba(37,99,235,0.065);border:1px solid rgba(37,99,235,0.20);font-size:0.82rem;'>"
                f"<span style='display:inline-flex;align-items:center;gap:0.4rem;'>"
                f"<span style='color:var(--primary-color,#2563EB);display:inline-flex;'>{icon_svg('map_pin', 14)}</span>"
                f"<strong>Selected location:</strong> <code>{rider_lat:.6f}, {rider_lon:.6f}</code></span>"
                f"<span class='srs-pill' style='color:var(--primary-color,#2563EB);background:rgba(37,99,235,0.11);"
                f"border:1px solid rgba(37,99,235,0.28);'>{location_label}</span></div>",
                unsafe_allow_html=True,
            )

    # Guard monotonic radii cleanly.
    high_r_f = float(high_r)
    warn_r_f = max(high_r_f, float(warn_r))
    caut_r_f = max(warn_r_f, float(caut_r))

    if rider_lat is None or rider_lon is None:
        st.markdown(
            _rider_kpi_grid_html("—", "—", "—", "—", f"Within {caut_r_f:.0f} m"),
            unsafe_allow_html=True,
        )
        st.markdown(
            f"<div class='srs-placeholder-frame' style='padding:2.4rem 1.35rem;'>"
            f"<div style='display:inline-flex;align-items:center;justify-content:center;"
            f"width:44px;height:44px;border-radius:12px;color:#2563EB;background:rgba(37,99,235,0.12);"
            f"border:1px solid rgba(37,99,235,0.28);margin-bottom:0.6rem;'>{icon_svg('navigation', 20)}</div>"
            f"<div style='font-size:1.02rem;font-weight:700;margin-bottom:0.28rem;'>"
            f"Waiting for Rider Coordinates</div>"
            f"<div style='font-size:0.86rem;opacity:0.78;max-width:480px;margin:0 auto;'>"
            f"Enter valid manual/browser GPS coordinates above, or choose "
            f"<strong>Demo Location (Test Only)</strong> to check nearby reported hazards.</div></div>",
            unsafe_allow_html=True,
        )
        return

    if use_api:
        try:
            nearby = api_client.nearby_hazards(
                lat=rider_lat,
                lon=rider_lon,
                high_radius_m=high_r_f,
                warning_radius_m=warn_r_f,
                caution_radius_m=caut_r_f,
                token=auth_token,
            )
        except APIClientError as exc:
            _handle_api_auth_expiry(exc)
            st.error(f"Could not fetch nearby hazards from backend: {exc}")
            return
    else:
        nearby = find_nearby_hazards(
            rider_lat=rider_lat,
            rider_lon=rider_lon,
            reports=all_reports,
            high_radius_m=high_r_f,
            warning_radius_m=warn_r_f,
            caution_radius_m=caut_r_f,
            included_statuses=ACTIVE_ALERT_STATUSES,
        )

    new_alerts = tracker.evaluate(nearby)
    if new_alerts:
        now_label = datetime.now().strftime("%H:%M:%S")
        st.session_state["ra_recent_alerts"] = (
            [a.message for a in new_alerts] + st.session_state["ra_recent_alerts"]
        )[:8]
        new_hist = [
            {
                "level": a.level,
                "hazard_id": a.hazard_id,
                "hazard_type": a.hazard_type,
                "title": a.title,
                "distance_m": float(a.distance_m),
                "message": a.message,
                "time": now_label,
            }
            for a in new_alerts
        ]
        st.session_state["ra_alert_history"] = (
            new_hist + st.session_state["ra_alert_history"]
        )[:12]

    high_count = sum(1 for h in nearby if h["alert_level"] == ALERT_LEVEL_HIGH)
    warn_count = sum(1 for h in nearby if h["alert_level"] == ALERT_LEVEL_WARNING)
    caut_count = sum(1 for h in nearby if h["alert_level"] == ALERT_LEVEL_CAUTION)
    overall_level = nearby[0]["alert_level"] if nearby else ALERT_LEVEL_SAFE
    nearest = nearby[0] if nearby else None

    # --- 3. Alert Summary KPI Cards (Red, Orange, Amber, Blue) ---
    st.markdown(
        _rider_kpi_grid_html(
            str(high_count),
            str(warn_count),
            str(caut_count),
            str(len(nearby)),
            f"Within {caut_r_f:.0f} m (Pending/Verified)",
        ),
        unsafe_allow_html=True,
    )

    if nearest is not None:
        banner_msg = (
            f"Nearest reported hazard: <strong>#{nearest['id']} {_html.escape(str(nearest['hazard_type']))} — "
            f"{_html.escape(str(nearest['title']))}</strong> ({_html.escape(str(nearest['status']))}) located "
            f"<strong>{format_distance(float(nearest['distance_m']))}</strong> from selected rider location. "
            f"<span style='opacity:0.82;'>(Does not indicate direction of travel or speed.)</span>"
        )
    else:
        banner_msg = (
            f"No Pending or Verified reported hazards found within <strong>{caut_r_f:.0f} m</strong> "
            "of the selected rider location."
        )

    st.markdown(
        _build_rider_alert_banner_html(overall_level, banner_msg, location_label),
        unsafe_allow_html=True,
    )

    if new_alerts:
        st.warning(
            "**New / Escalated Alert(s):**\n" + "\n".join(f"- {a.message}" for a in new_alerts)
        )

    # --- 4. Interactive Rider Map (Main Focus) + 5. Nearby Hazard Cards ---
    map_col, list_col = st.columns([1.35, 1])
    with map_col:
        st.markdown("#### Interactive Rider Proximity Map")
        rmap = build_rider_alert_map(
            rider_lat=rider_lat,
            rider_lon=rider_lon,
            nearby_hazards=nearby,
            high_radius_m=high_r_f,
            warning_radius_m=warn_r_f,
            caution_radius_m=caut_r_f,
            location_source=location_label,
        )
        with st.container(border=True):
            if rmap is not None:
                try:
                    from streamlit_folium import st_folium

                    st_folium(rmap, height=520, width=None, returned_objects=[], key="ra_proximity_map")
                    st.markdown(
                        f"<div style='display:flex;justify-content:space-between;align-items:center;"
                        f"flex-wrap:wrap;gap:0.5rem;margin-top:0.55rem;font-size:0.78rem;'>"
                        f"<span style='display:inline-flex;gap:0.7rem;flex-wrap:wrap;'>"
                        f"<span><span class='srs-status-dot' style='background:#2563EB;'></span>Rider Location</span>"
                        f"<span><span class='srs-status-dot' style='background:#DC2626;'></span>High Alert (≤{high_r_f:.0f} m)</span>"
                        f"<span><span class='srs-status-dot' style='background:#EA580C;'></span>Warning (≤{warn_r_f:.0f} m)</span>"
                        f"<span><span class='srs-status-dot' style='background:#CA8A04;'></span>Caution (≤{caut_r_f:.0f} m)</span>"
                        f"</span>"
                        f"<span style='opacity:0.76;'>{len(nearby)} hazard(s) plotted</span></div>",
                        unsafe_allow_html=True,
                    )
                except Exception as exc:
                    st.warning(f"Map could not be rendered right now: {exc}")

    with list_col:
        st.markdown("#### Nearby Hazard Details")
        if not nearby:
            st.markdown(
                f"<div class='srs-placeholder-frame' style='padding:3rem 1.25rem;"
                f"border-color:rgba(22,163,74,0.34);background:linear-gradient(135deg,"
                f"rgba(22,163,74,0.055),var(--secondary-background-color) 70%);'>"
                f"<div style='display:inline-flex;align-items:center;justify-content:center;"
                f"width:42px;height:42px;border-radius:12px;color:#16A34A;background:rgba(22,163,74,0.12);"
                f"border:1px solid rgba(22,163,74,0.28);margin-bottom:0.55rem;'>{icon_svg('shield', 20)}</div>"
                f"<div style='font-size:0.98rem;font-weight:700;margin-bottom:0.2rem;'>Clear Within {caut_r_f:.0f} m</div>"
                f"<div style='font-size:0.83rem;opacity:0.78;'>"
                f"No active hazards nearby. ({len(active_mappable)} active mappable report(s) in {'central backend' if use_api else 'SQLite'}.)"
                f"</div></div>",
                unsafe_allow_html=True,
            )
        else:
            for h in nearby:
                sev_fg, sev_bg, sev_bd = _rider_severity_colors(h["alert_level"])
                is_high = h["alert_level"] == ALERT_LEVEL_HIGH
                h_title = _html.escape(str(h.get("title") or "(No title)"))
                h_cat = _html.escape(str(h.get("hazard_type") or "Other"))
                h_status = _html.escape(str(h.get("status") or HAZARD_STATUS_PENDING))
                h_time = _html.escape(str(h.get("created_at") or ""))
                h_dist = format_distance(float(h["distance_m"]))
                with st.container(border=True):
                    st.markdown(
                        f"<div style='border-left:{'5px' if is_high else '4px'} solid {sev_fg};"
                        f"padding-left:0.7rem;'>"
                        f"<div style='display:flex;justify-content:space-between;align-items:center;"
                        f"flex-wrap:wrap;gap:0.4rem;margin-bottom:0.32rem;'>"
                        f"<span class='srs-pill' style='color:{sev_fg};background:{sev_bg};"
                        f"border:1px solid {sev_bd};font-weight:700;'>{h['alert_level']}</span>"
                        f"<span style='font-size:0.9rem;font-weight:800;color:{sev_fg};"
                        f"font-variant-numeric:tabular-nums;'>{h_dist}</span></div>"
                        f"<div style='font-size:0.95rem;font-weight:700;margin-bottom:0.25rem;'>"
                        f"#{h['id']} {h_cat} — {h_title}</div>"
                        f"<div style='display:flex;align-items:center;gap:0.45rem;flex-wrap:wrap;"
                        f"font-size:0.78rem;opacity:0.82;'>"
                        f"{_hazard_status_badge_html(h_status)}"
                        f"<span>· Reported: <code>{h_time}</code></span></div></div>",
                        unsafe_allow_html=True,
                    )
                    photo = h.get("photo_path")
                    if photo:
                        if use_api:
                            try:
                                img_bytes = api_client.get_hazard_photo_bytes(int(h["id"]))
                                if img_bytes is not None:
                                    st.image(img_bytes, width="stretch", caption=f"Report #{h['id']} photo")
                                else:
                                    st.caption("Attached photo is unavailable in storage.")
                            except APIClientError:
                                st.caption("Photo unavailable from backend.")
                        elif use_cloud_db:
                            img_bytes = cloud_load_hazard_photo_bytes(photo)
                            if img_bytes is not None:
                                st.image(img_bytes, width="stretch", caption=f"Report #{h['id']} photo")
                            else:
                                st.caption("Attached photo is unavailable in cloud storage.")
                        else:
                            img_path = resolve_hazard_image_path(photo)
                            if img_path is not None:
                                try:
                                    st.image(str(img_path), width="stretch", caption=f"Report #{h['id']} photo")
                                except Exception:
                                    st.caption("Photo unavailable.")
                            else:
                                st.caption("Attached photo file is missing.")

    # --- 6. Session-Based Alert History ---
    st.divider()
    hist_hdr, hist_btn = st.columns([3.0, 1.0])
    with hist_hdr:
        st.markdown("#### Alert History (This Session)")
        st.caption(
            "Duplicate-suppressed emissions recorded during this session. "
            "Moving out of range reactivates a hazard if you return later."
        )
    with hist_btn:
        if st.button("Reset alert cooldown memory", width="stretch", key="ra_reset_tracker_btn"):
            tracker.reset()
            st.session_state["ra_recent_alerts"] = []
            st.session_state["ra_alert_history"] = []
            st.info("Alert memory cleared.")

    history_items = st.session_state.get("ra_alert_history", [])
    if not history_items:
        st.markdown(
            f"<div class='srs-placeholder-frame' style='padding:1.45rem 1.2rem;'>"
            f"<div style='font-size:0.94rem;font-weight:650;margin-bottom:0.18rem;'>No Alert History Yet</div>"
            f"<div style='font-size:0.82rem;opacity:0.76;'>Proximity alerts triggered in this session will appear here.</div>"
            f"</div>",
            unsafe_allow_html=True,
        )
    else:
        hist_rows = []
        for entry in history_items:
            fg, bg, bd = _rider_severity_colors(entry["level"])
            e_title = _html.escape(str(entry.get("title") or "(No title)"))
            e_cat = _html.escape(str(entry.get("hazard_type") or ""))
            e_msg = _html.escape(str(entry.get("message") or ""))
            e_dist = format_distance(float(entry.get("distance_m", 0.0)))
            hist_rows.append(
                f"<div style='display:flex;align-items:flex-start;justify-content:space-between;"
                f"flex-wrap:wrap;gap:0.55rem;padding:0.65rem 0.85rem;border-radius:10px;"
                f"border:1px solid {bd};border-left:4px solid {fg};"
                f"background:linear-gradient(120deg,{bg},var(--secondary-background-color) 78%);'>"
                f"<div style='flex:1;min-width:220px;'>"
                f"<div style='display:flex;align-items:center;gap:0.45rem;flex-wrap:wrap;margin-bottom:0.18rem;'>"
                f"<span class='srs-pill' style='color:{fg};background:{bg};border:1px solid {bd};'>"
                f"{entry['level']}</span>"
                f"<strong style='font-size:0.88rem;'>#{entry['hazard_id']} {e_cat} — {e_title}</strong></div>"
                f"<div style='font-size:0.8rem;opacity:0.84;'>{e_msg}</div></div>"
                f"<div style='text-align:right;font-size:0.8rem;white-space:nowrap;'>"
                f"<div style='font-weight:800;color:{fg};font-variant-numeric:tabular-nums;'>{e_dist}</div>"
                f"<div style='font-size:0.72rem;opacity:0.7;'>{entry.get('time', '')}</div></div></div>"
            )
        st.markdown(
            f"<div style='display:flex;flex-direction:column;gap:0.5rem;'>{''.join(hist_rows)}</div>",
            unsafe_allow_html=True,
        )


def main() -> None:
    """Configure page, bootstrap DB/folders, and route to selected section."""
    st.set_page_config(
        page_title=APP_TITLE,
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_css()
    db_status = bootstrap_runtime()

    render_hero(APP_TITLE, APP_SUBTITLE, APP_STAGE)
    active_nav = st.session_state.get("nav_section", NAV_SECTIONS[0])
    detector, model_error = None, None
    if active_nav == "Road Monitoring" and (
        st.session_state.get("rm_yolo_requested")
        or st.session_state.get("rm_video_sig") is not None
        or st.session_state.get("rm_state") in (MONITOR_RUNNING, MONITOR_PAUSED)
    ):
        detector, model_error = try_get_yolo_detector()
    selected_page = render_sidebar(db_status, primary_loaded=detector is not None and detector.is_loaded)

    if selected_page == "Road Monitoring":
        render_road_monitoring_page(detector=detector, model_error=model_error)
    elif selected_page == "Risk Detection":
        render_risk_detection_page()
    elif selected_page == "Hazard Reporting":
        render_hazard_reporting_page(db_status)
    elif selected_page == "Rider Alerts":
        render_rider_alerts_page()

    render_footer_disclaimer()


if __name__ == "__main__":
    main()
