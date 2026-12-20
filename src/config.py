"""Central configuration for paths, UI labels, and planned AI model settings.

Stage 1 note:
This file defines paths and constants only. No YOLO model is loaded and no
GPS calculations are performed in Stage 1.
"""

import os
from pathlib import Path

# --- Project Directories ---
BASE_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = BASE_DIR / "data"
UPLOADS_DIR: Path = DATA_DIR / "uploads"
SAMPLE_VIDEOS_DIR: Path = DATA_DIR / "sample_videos"
MODELS_DIR: Path = DATA_DIR / "models"
JOB_VIDEOS_DIR: Path = DATA_DIR / "job_videos"
DB_PATH: Path = DATA_DIR / "road_safety.db"

REQUIRED_DIRS = (
    DATA_DIR,
    UPLOADS_DIR,
    SAMPLE_VIDEOS_DIR,
    MODELS_DIR,
    JOB_VIDEOS_DIR,
)

# --- App Metadata ---
APP_TITLE = "Smart Road Safety System"
APP_SUBTITLE = "Software prototype for two-wheeler rider and pedestrian safety"
APP_STAGE = "Stage 8 — Cloud-Ready Multi-User Platform"

NAV_SECTIONS = (
    "Road Monitoring",
    "Risk Detection",
    "Hazard Reporting",
    "Rider Alerts",
)

# --- Supported Video Uploads (Stage 2) ---
SUPPORTED_VIDEO_EXTENSIONS = ("mp4", "avi", "mov")

# --- Planned Video Input Sources (Webcam & Android IP in later stages) ---
VIDEO_SOURCES = (
    "Uploaded Video",
    "Laptop Webcam",
    "Android IP Camera",
)

# --- Planned AI Model Configuration (Not loaded in Stage 1) ---
# Lightweight general-purpose YOLO model for pedestrians & vehicles only.
PRIMARY_YOLO_MODEL = "yolo11n.pt"
PRIMARY_MODEL_PATH: Path = MODELS_DIR / PRIMARY_YOLO_MODEL
TARGET_TRAFFIC_CLASSES = (
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "bus",
    "truck",
)

# Standard COCO class IDs matching TARGET_TRAFFIC_CLASSES above.
TARGET_TRAFFIC_CLASS_IDS = (0, 1, 2, 3, 5, 7)

YOLO_CONFIDENCE_THRESHOLD = 0.25
BYTETRACK_CONFIG = "bytetrack.yaml"
MONITOR_UPDATE_INTERVAL_DEFAULT = 0.25
MONITOR_ADAPTIVE_MIN_INTERVAL = 0.15
MONITOR_ADAPTIVE_MAX_INTERVAL = 1.50
MONITOR_ADAPTIVE_HEADROOM = 2.2
DISPLAY_JPEG_QUALITY = 80
DISPLAY_MAX_WIDTH = 1280

# BGR colors used by OpenCV when drawing bounding boxes per detected class.
CLASS_COLORS_BGR = {
    "person": (0, 215, 255),      # Amber/yellow for vulnerable road users
    "bicycle": (255, 191, 0),     # Cyan-blue
    "car": (74, 222, 128),        # Green
    "motorcycle": (0, 128, 255),  # Orange for two-wheelers
    "bus": (255, 105, 180),       # Pink/magenta
    "truck": (196, 132, 252),     # Soft purple
}

# Pothole detection is kept SEPARATE because standard COCO YOLO weights
# do not include a 'pothole' class.
POTHOLE_MODEL_FILENAME = "pothole.pt"
POTHOLE_MODEL_PATH: Path = MODELS_DIR / POTHOLE_MODEL_FILENAME

# --- Risk Levels (Stage 1 UI preview labels preserved) ---
RISK_SAFE = "Safe"
RISK_CAUTION = "Caution"
RISK_DANGER = "Danger"

# --- Stage 5 Image-Based Road Risk Engine Defaults ---
RISK_LEVEL_SAFE = "SAFE"
RISK_LEVEL_CAUTION = "CAUTION"
RISK_LEVEL_HIGH = "HIGH RISK"

# Normalized (x1, y1, x2, y2) image-space rectangles in [0.0, 1.0].
DEFAULT_CROSSING_ZONE = (0.20, 0.45, 0.80, 0.85)
DEFAULT_APPROACH_ZONE = (0.05, 0.35, 0.95, 0.95)

# Temporal confirmation thresholds (in consecutive processed frames).
RISK_CONFIRM_FRAMES_CAUTION = 2
RISK_CONFIRM_FRAMES_HIGH = 3
RISK_CLEAR_FRAMES = 3

RISK_META = {
    RISK_SAFE: {
        "color": "#16a34a",
        "bg": "rgba(22, 163, 74, 0.12)",
        "border": "rgba(22, 163, 74, 0.35)",
        "summary": "Clear roadway — no active hazards detected.",
    },
    RISK_CAUTION: {
        "color": "#d97706",
        "bg": "rgba(217, 119, 6, 0.12)",
        "border": "rgba(217, 119, 6, 0.35)",
        "summary": "Reduced margin — slow down and stay alert.",
    },
    RISK_DANGER: {
        "color": "#dc2626",
        "bg": "rgba(220, 38, 38, 0.12)",
        "border": "rgba(220, 38, 38, 0.35)",
        "summary": "Immediate risk — virtual roadside warning triggered.",
    },
}

# --- Honest Source Badges (Distinguish real AI from simulations) ---
BADGE_AI = "ai"
BADGE_OPENCV = "opencv"
BADGE_EXPERIMENTAL = "experimental"
BADGE_SIMULATED = "simulated"
BADGE_PLACEHOLDER = "placeholder"

BADGE_STYLES = {
    BADGE_AI: {
        "label": "AI Detection",
        "color": "#2563EB",
        "bg": "rgba(37, 99, 235, 0.11)",
        "border": "rgba(37, 99, 235, 0.30)",
    },
    BADGE_OPENCV: {
        "label": "OpenCV Active",
        "color": "#16a34a",
        "bg": "rgba(22, 163, 74, 0.12)",
        "border": "rgba(22, 163, 74, 0.35)",
    },
    BADGE_EXPERIMENTAL: {
        "label": "Experimental Heuristic",
        "color": "#6366F1",
        "bg": "rgba(99, 102, 241, 0.11)",
        "border": "rgba(99, 102, 241, 0.30)",
    },
    BADGE_SIMULATED: {
        "label": "Simulated Scenario",
        "color": "#d97706",
        "bg": "rgba(217, 119, 6, 0.12)",
        "border": "rgba(217, 119, 6, 0.35)",
    },
    BADGE_PLACEHOLDER: {
        "label": "Placeholder — Upcoming Stage",
        "color": "#64748b",
        "bg": "rgba(100, 116, 139, 0.12)",
        "border": "rgba(100, 116, 139, 0.35)",
    },
}

# --- Stage 6 Citizen Hazard Reporting Configuration ---
HAZARD_CATEGORIES = (
    "Pothole",
    "Damaged road",
    "Fallen object",
    "Road obstruction",
    "Other",
)
HAZARD_STATUS_PENDING = "Pending"
HAZARD_STATUS_VERIFIED = "Verified"
HAZARD_STATUS_RESOLVED = "Resolved"
HAZARD_STATUSES = (
    HAZARD_STATUS_PENDING,
    HAZARD_STATUS_VERIFIED,
    HAZARD_STATUS_RESOLVED,
)
SUPPORTED_IMAGE_EXTENSIONS = ("jpg", "jpeg", "png")
MAX_IMAGE_SIZE_MB = 5

# --- Stage 7 GPS-Based Rider Alerts Configuration ---
ALERT_LEVEL_SAFE = "SAFE"
ALERT_LEVEL_CAUTION = "CAUTION"
ALERT_LEVEL_WARNING = "WARNING"
ALERT_LEVEL_HIGH = "HIGH ALERT"

ALERT_HIGH_RADIUS_M = 100.0
ALERT_WARNING_RADIUS_M = 300.0
ALERT_CAUTION_RADIUS_M = 500.0
ALERT_COOLDOWN_SECONDS = 60.0

ACTIVE_ALERT_STATUSES = (
    HAZARD_STATUS_PENDING,
    HAZARD_STATUS_VERIFIED,
)

# Explicitly labeled demo location (never treated as live GPS).
DEMO_LOCATION_LAT = 12.971600
DEMO_LOCATION_LON = 77.594600

# --- Stage 8: Multi-User, Security, Storage & Deployment Configuration ---
APP_ENV = os.getenv("APP_ENV", "development").strip().lower()

# Stage 8.1: Upload limits & temp video TTL
MAX_VIDEO_UPLOAD_MB = float(os.getenv("MAX_VIDEO_UPLOAD_MB", "100"))
TEMP_VIDEO_TTL_SECONDS = int(os.getenv("TEMP_VIDEO_TTL_SECONDS", "3600"))
MAX_IMAGE_PIXELS = int(os.getenv("MAX_IMAGE_PIXELS", "25000000"))
SQLITE_BUSY_TIMEOUT_MS = int(os.getenv("SQLITE_BUSY_TIMEOUT_MS", "5000"))

# Stage 8.2: Database URL (SQLite default for dev/tests; PostgreSQL in production)
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{DB_PATH.as_posix()}").strip()
DB_POOL_SIZE = int(os.getenv("DB_POOL_SIZE", "5"))
DB_MAX_OVERFLOW = int(os.getenv("DB_MAX_OVERFLOW", "10"))

# Stage 8.3: Centralized Object Storage (local | s3)
STORAGE_BACKEND = os.getenv("STORAGE_BACKEND", "local").strip().lower()
S3_BUCKET = os.getenv("S3_BUCKET", "smart-road-safety").strip()
S3_REGION = os.getenv("S3_REGION", "us-east-1").strip()
S3_ENDPOINT_URL = os.getenv("S3_ENDPOINT_URL", "").strip() or None
S3_ACCESS_KEY_ID = os.getenv("S3_ACCESS_KEY_ID", "").strip() or None
S3_SECRET_ACCESS_KEY = os.getenv("S3_SECRET_ACCESS_KEY", "").strip() or None
S3_HAZARD_PREFIX = os.getenv("S3_HAZARD_PREFIX", "hazards/").strip()
S3_VIDEO_PREFIX = os.getenv("S3_VIDEO_PREFIX", "videos/").strip()
S3_PRESIGN_EXPIRES_S = int(os.getenv("S3_PRESIGN_EXPIRES_S", "300"))

# Stage 8.4: Authentication, RBAC & Privacy
ROLE_CITIZEN = "citizen"
ROLE_MODERATOR = "moderator"
ROLE_ADMIN = "admin"
USER_ROLES = (ROLE_CITIZEN, ROLE_MODERATOR, ROLE_ADMIN)

# Never ship a hardcoded production secret; generate ephemeral dev secret if unset.
AUTH_SECRET_KEY = os.getenv("AUTH_SECRET_KEY", "").strip()
JWT_ALGORITHM = os.getenv("JWT_ALGORITHM", "HS256").strip()
JWT_EXPIRE_MINUTES = int(os.getenv("JWT_EXPIRE_MINUTES", "60"))
MIN_PASSWORD_LENGTH = int(os.getenv("MIN_PASSWORD_LENGTH", "8"))
PUBLIC_COORD_DECIMALS = int(os.getenv("PUBLIC_COORD_DECIMALS", "3"))

# Stage 8.5: FastAPI Backend & Security Headers
API_BASE_URL = os.getenv("API_BASE_URL", "").strip().rstrip("/")
CORS_ORIGINS = tuple(
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", "http://localhost:8501,http://127.0.0.1:8501").split(",")
    if origin.strip()
)
API_RATE_LIMIT = os.getenv("API_RATE_LIMIT", "120/minute").strip()
API_AUTH_RATE_LIMIT = os.getenv("API_AUTH_RATE_LIMIT", "20/minute").strip()
API_MAX_REQUEST_MB = float(os.getenv("API_MAX_REQUEST_MB", "110"))
FORCE_HTTPS = os.getenv("FORCE_HTTPS", "false").strip().lower() in ("1", "true", "yes")

# Stage 8.6: Redis / RQ Decoupled AI Worker
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0").strip()
RQ_QUEUE_NAME = os.getenv("RQ_QUEUE_NAME", "srs_video_jobs").strip()
WORKER_MAX_CONCURRENT_JOBS = int(os.getenv("WORKER_MAX_CONCURRENT_JOBS", "2"))
JOB_TTL_SECONDS = int(os.getenv("JOB_TTL_SECONDS", "86400"))

# --- Disclaimer ---
DISCLAIMER_TEXT = (
    "College Hackathon Prototype Disclaimer: This software demonstrates decision-support "
    "concepts for road safety awareness. It is not a certified safety system and does not "
    "guarantee accident prevention. All simulated scenarios and experimental heuristics are "
    "explicitly labeled and kept separate from real AI detections."
)


def ensure_directories() -> None:
    """Create all required runtime directories if they do not exist yet."""
    for directory in REQUIRED_DIRS:
        directory.mkdir(parents=True, exist_ok=True)
