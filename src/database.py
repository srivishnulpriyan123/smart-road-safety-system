"""SQLite database schema, safe migration, image validation, and CRUD helpers (Stage 6).

Preserves Stage 1 initialization helpers and performs non-destructive schema
migration so existing records are never deleted.
"""

from datetime import datetime
from pathlib import Path
import sqlite3
import threading
import time
from typing import Callable, Dict, List, Optional, Set, TypeVar
from uuid import uuid4

from src.config import (
    DB_PATH,
    HAZARD_CATEGORIES,
    HAZARD_STATUS_PENDING,
    HAZARD_STATUSES,
    MAX_IMAGE_SIZE_MB,
    SQLITE_BUSY_TIMEOUT_MS,
    UPLOADS_DIR,
    ensure_directories,
)
from src.geo_utils import GeoValidationError, parse_optional_coordinates
from src.storage import StorageValidationError, sanitize_hazard_image

_T = TypeVar("_T")
_INIT_LOCK = threading.Lock()
_INITIALIZED_DB_PATHS: Set[Path] = set()
_SQLITE_LOCK_RETRIES = 4
_SQLITE_RETRY_DELAY_S = 0.08

CREATE_HAZARDS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS hazards (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    hazard_type TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT '',
    description TEXT NOT NULL,
    photo_path TEXT,
    location_text TEXT,
    latitude REAL,
    longitude REAL,
    severity TEXT NOT NULL DEFAULT 'Caution',
    status TEXT NOT NULL DEFAULT 'Pending',
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
"""


class HazardValidationError(ValueError):
    """Raised when a hazard report submission or image upload is invalid."""


def get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    """Open a WAL-enabled SQLite connection with busy timeout & foreign keys."""
    ensure_directories()
    conn = sqlite3.connect(
        str(db_path),
        timeout=max(1.0, SQLITE_BUSY_TIMEOUT_MS / 1000.0),
        check_same_thread=False,
    )
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute(f"PRAGMA busy_timeout={int(SQLITE_BUSY_TIMEOUT_MS)};")
    conn.execute("PRAGMA foreign_keys=ON;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    return conn


def _run_with_lock_retry(operation: Callable[[], _T]) -> _T:
    """Retry brief SQLite lock contention without swallowing real errors."""
    last_exc: Optional[sqlite3.OperationalError] = None
    for attempt in range(_SQLITE_LOCK_RETRIES):
        try:
            return operation()
        except sqlite3.OperationalError as exc:
            msg = str(exc).lower()
            if "locked" not in msg and "busy" not in msg:
                raise
            last_exc = exc
            time.sleep(_SQLITE_RETRY_DELAY_S * (attempt + 1))
    assert last_exc is not None
    raise last_exc


def _migrate_hazards_table(conn: sqlite3.Connection) -> List[str]:
    """Safely add Stage 6 columns to existing `hazards` tables without data loss."""
    rows = conn.execute("PRAGMA table_info(hazards);").fetchall()
    existing_cols = {str(row["name"]) for row in rows}
    added: List[str] = []

    if "title" not in existing_cols:
        conn.execute("ALTER TABLE hazards ADD COLUMN title TEXT NOT NULL DEFAULT '';")
        added.append("title")
    if "status" not in existing_cols:
        conn.execute(
            "ALTER TABLE hazards ADD COLUMN status TEXT NOT NULL DEFAULT 'Pending';"
        )
        added.append("status")

    return added


def init_database(db_path: Path = DB_PATH) -> Path:
    """Ensure required directories exist, create table if needed, and safely migrate."""
    ensure_directories()
    resolved = Path(db_path).resolve()

    def _init() -> None:
        with get_connection(db_path) as conn:
            conn.execute(CREATE_HAZARDS_TABLE_SQL)
            _migrate_hazards_table(conn)
            conn.commit()

    with _INIT_LOCK:
        _run_with_lock_retry(_init)
        _INITIALIZED_DB_PATHS.add(resolved)
    return db_path


def _ensure_db_ready(db_path: Path = DB_PATH) -> None:
    """Avoid running DDL on every CRUD call once a DB path is initialized."""
    target = Path(db_path)
    resolved = target.resolve()
    if resolved in _INITIALIZED_DB_PATHS and target.exists():
        return
    init_database(target)


def get_database_status(db_path: Path = DB_PATH) -> Dict[str, object]:
    """Return lightweight status metadata for the dashboard sidebar/cards."""
    exists = db_path.exists()
    record_count = 0
    if exists:
        with get_connection(db_path) as conn:
            row = conn.execute("SELECT COUNT(*) AS total FROM hazards;").fetchone()
            record_count = int(row["total"]) if row else 0
    return {
        "initialized": exists,
        "path": str(db_path),
        "record_count": record_count,
    }


def save_hazard_image(
    file_bytes: bytes,
    original_name: str,
    uploads_dir: Path = UPLOADS_DIR,
    max_size_mb: float = MAX_IMAGE_SIZE_MB,
) -> str:
    """Validate, strip EXIF/metadata, preserve orientation, and save inside `uploads_dir`.

    Returns the generated unique filename (relative to `uploads_dir`) so stored
    database values never expose arbitrary filesystem paths.
    """
    ensure_directories()
    uploads_dir.mkdir(parents=True, exist_ok=True)

    try:
        clean_bytes, norm_suffix, _ = sanitize_hazard_image(
            file_bytes=file_bytes,
            original_name=original_name,
            max_size_mb=max_size_mb,
        )
    except StorageValidationError as exc:
        raise HazardValidationError(str(exc)) from exc

    unique_name = f"hazard_{uuid4().hex}{norm_suffix}"
    target_dir = uploads_dir.resolve()
    target_path = (target_dir / unique_name).resolve()
    if target_path.parent != target_dir:
        raise HazardValidationError("Unsafe image destination path rejected.")

    target_path.write_bytes(clean_bytes)
    return unique_name


def resolve_hazard_image_path(
    stored_path: Optional[str],
    uploads_dir: Path = UPLOADS_DIR,
) -> Optional[Path]:
    """Safely resolve a stored photo filename inside `uploads_dir`, or return None."""
    if not stored_path:
        return None
    raw = str(stored_path).strip()
    if not raw:
        return None
    # Reject traversal or absolute paths outside uploads_dir.
    if "/" in raw or "\\" in raw or ".." in raw:
        return None
    target_dir = uploads_dir.resolve()
    candidate = (target_dir / raw).resolve()
    if candidate.parent != target_dir or not candidate.is_file():
        return None
    return candidate


def _normalize_timestamp(reported_at: Optional[str]) -> str:
    if reported_at is None:
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cleaned = str(reported_at).strip()
    return cleaned or datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def create_hazard_report(
    hazard_type: str,
    title: str,
    description: str,
    photo_path: Optional[str] = None,
    latitude: Optional[object] = None,
    longitude: Optional[object] = None,
    reported_at: Optional[str] = None,
    status: str = HAZARD_STATUS_PENDING,
    location_text: Optional[str] = None,
    severity: str = "Caution",
    db_path: Path = DB_PATH,
) -> int:
    """Validate and insert a new citizen hazard report using parameterized SQL."""
    category = str(hazard_type or "").strip()
    if category not in HAZARD_CATEGORIES:
        raise HazardValidationError(
            f"Unsupported hazard category '{category}'. Allowed: {', '.join(HAZARD_CATEGORIES)}."
        )

    clean_title = str(title or "").strip()
    if not clean_title:
        raise HazardValidationError("Short title is required.")
    if len(clean_title) > 120:
        raise HazardValidationError("Short title must be 120 characters or fewer.")

    clean_desc = str(description or "").strip()
    if not clean_desc:
        raise HazardValidationError("Detailed description is required.")

    clean_status = str(status or HAZARD_STATUS_PENDING).strip()
    if clean_status not in HAZARD_STATUSES:
        raise HazardValidationError(
            f"Invalid status '{clean_status}'. Allowed: {', '.join(HAZARD_STATUSES)}."
        )

    try:
        lat_val, lon_val = parse_optional_coordinates(latitude, longitude)
    except GeoValidationError as exc:
        raise HazardValidationError(str(exc)) from exc

    clean_photo = str(photo_path).strip() if photo_path else None
    if clean_photo and ("/" in clean_photo or "\\" in clean_photo or ".." in clean_photo):
        raise HazardValidationError("Unsafe photo path rejected.")

    timestamp_str = _normalize_timestamp(reported_at)
    clean_loc = str(location_text).strip() if location_text else None

    _ensure_db_ready(db_path)

    def _insert() -> int:
        with get_connection(db_path) as conn:
            cursor = conn.execute(
                """
                INSERT INTO hazards (
                    hazard_type,
                    title,
                    description,
                    photo_path,
                    location_text,
                    latitude,
                    longitude,
                    severity,
                    status,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    category,
                    clean_title,
                    clean_desc,
                    clean_photo,
                    clean_loc,
                    lat_val,
                    lon_val,
                    str(severity or "Caution"),
                    clean_status,
                    timestamp_str,
                ),
            )
            conn.commit()
            return int(cursor.lastrowid)

    return _run_with_lock_retry(_insert)


def list_hazard_reports(
    category: Optional[str] = None,
    status: Optional[str] = None,
    db_path: Path = DB_PATH,
) -> List[Dict[str, object]]:
    """List saved hazard reports (newest first) with optional parameterized filters."""
    _ensure_db_ready(db_path)
    clauses: List[str] = []
    params: List[object] = []

    if category and category != "All":
        clauses.append("hazard_type = ?")
        params.append(str(category))
    if status and status != "All":
        clauses.append("status = ?")
        params.append(str(status))

    where_sql = f" WHERE {' AND '.join(clauses)}" if clauses else ""
    query = (
        "SELECT id, hazard_type, title, description, photo_path, location_text, "
        "latitude, longitude, severity, status, created_at "
        f"FROM hazards{where_sql} ORDER BY id DESC;"
    )

    def _query() -> List[Dict[str, object]]:
        with get_connection(db_path) as conn:
            rows = conn.execute(query, params).fetchall()
        return [dict(row) for row in rows]

    return _run_with_lock_retry(_query)


def get_hazard_report(
    report_id: int,
    db_path: Path = DB_PATH,
) -> Optional[Dict[str, object]]:
    """Fetch one hazard report by ID using a parameterized query."""
    _ensure_db_ready(db_path)

    def _fetch() -> Optional[Dict[str, object]]:
        with get_connection(db_path) as conn:
            row = conn.execute(
                """
                SELECT id, hazard_type, title, description, photo_path, location_text,
                       latitude, longitude, severity, status, created_at
                FROM hazards
                WHERE id = ?;
                """,
                (int(report_id),),
            ).fetchone()
        return dict(row) if row else None

    return _run_with_lock_retry(_fetch)


def get_hazard_counts(db_path: Path = DB_PATH) -> Dict[str, int]:
    """Return total, pending, verified, and resolved report counts."""
    _ensure_db_ready(db_path)

    def _counts() -> Dict[str, int]:
        with get_connection(db_path) as conn:
            rows = conn.execute(
                "SELECT status, COUNT(*) AS cnt FROM hazards GROUP BY status;"
            ).fetchall()
        counts_by_status = {str(r["status"]): int(r["cnt"]) for r in rows}
        total = sum(counts_by_status.values())
        return {
            "total": total,
            "pending": counts_by_status.get("Pending", 0),
            "verified": counts_by_status.get("Verified", 0),
            "resolved": counts_by_status.get("Resolved", 0),
        }

    return _run_with_lock_retry(_counts)


def update_hazard_status(
    report_id: int,
    new_status: str,
    db_path: Path = DB_PATH,
) -> bool:
    """Update a report's status explicitly using parameterized SQL."""
    clean_status = str(new_status or "").strip()
    if clean_status not in HAZARD_STATUSES:
        raise HazardValidationError(
            f"Invalid status '{clean_status}'. Allowed: {', '.join(HAZARD_STATUSES)}."
        )

    _ensure_db_ready(db_path)

    def _update() -> bool:
        with get_connection(db_path) as conn:
            cursor = conn.execute(
                "UPDATE hazards SET status = ? WHERE id = ?;",
                (clean_status, int(report_id)),
            )
            conn.commit()
            return cursor.rowcount > 0

    return _run_with_lock_retry(_update)
