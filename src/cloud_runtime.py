"""Cloud-compatible persistence helpers for Streamlit Community Cloud deployments.

Supports three modes without breaking Docker Compose or local SQLite tests:
1. API Mode (API_BASE_URL set) -> handled by BackendAPIClient in app.py.
2. Cloud DB Mode (non-SQLite DATABASE_URL set, e.g. Neon/Supabase PostgreSQL) ->
   uses SQLAlchemy DatabaseManager + HazardRepository, plus S3StorageProvider when
   S3 credentials are configured.
3. Local / Cloud Demo Mode -> uses local SQLite + data/uploads/.
"""

from datetime import datetime
from typing import Dict, List, Optional, Tuple

from src.config import (
    API_BASE_URL,
    DATABASE_URL,
    HAZARD_STATUS_PENDING,
    S3_ACCESS_KEY_ID,
    S3_BUCKET,
    S3_ENDPOINT_URL,
    S3_HAZARD_PREFIX,
    S3_PRESIGN_EXPIRES_S,
    S3_REGION,
    S3_SECRET_ACCESS_KEY,
    S3_VIDEO_PREFIX,
    STORAGE_BACKEND,
)
from src.repository import DatabaseManager, HazardRepository
from src.storage import S3StorageProvider, StorageValidationError, sanitize_hazard_image

_CLOUD_DB_MANAGER: Optional[DatabaseManager] = None
_CLOUD_S3_PROVIDER: Optional[S3StorageProvider] = None


def is_cloud_db_configured() -> bool:
    """Return True when a non-SQLite DATABASE_URL is configured without API_BASE_URL."""
    if API_BASE_URL:
        return False
    url = str(DATABASE_URL or "").strip().lower()
    return bool(url) and not url.startswith("sqlite")


def is_cloud_s3_configured() -> bool:
    """Return True when S3-compatible object storage credentials are configured."""
    if STORAGE_BACKEND == "s3" and S3_BUCKET and S3_ACCESS_KEY_ID and S3_SECRET_ACCESS_KEY:
        return True
    return bool(S3_BUCKET and S3_ACCESS_KEY_ID and S3_SECRET_ACCESS_KEY and S3_ENDPOINT_URL)


def get_cloud_repository() -> HazardRepository:
    """Return a cached PostgreSQL-backed HazardRepository, creating tables if needed."""
    global _CLOUD_DB_MANAGER
    if _CLOUD_DB_MANAGER is None:
        mgr = DatabaseManager(database_url=DATABASE_URL)
        mgr.create_tables()
        _CLOUD_DB_MANAGER = mgr
    return HazardRepository(_CLOUD_DB_MANAGER)


def get_cloud_s3_storage() -> Optional[S3StorageProvider]:
    """Return a cached S3StorageProvider when S3 credentials are configured."""
    global _CLOUD_S3_PROVIDER
    if not is_cloud_s3_configured():
        return None
    if _CLOUD_S3_PROVIDER is None:
        _CLOUD_S3_PROVIDER = S3StorageProvider(
            bucket=S3_BUCKET,
            region=S3_REGION,
            endpoint_url=S3_ENDPOINT_URL,
            access_key_id=S3_ACCESS_KEY_ID,
            secret_access_key=S3_SECRET_ACCESS_KEY,
            prefix=S3_HAZARD_PREFIX,
            video_prefix=S3_VIDEO_PREFIX,
            presign_expires_s=S3_PRESIGN_EXPIRES_S,
        )
    return _CLOUD_S3_PROVIDER


def cloud_get_hazard_counts() -> Dict[str, int]:
    return get_cloud_repository().get_counts()


def cloud_list_hazards(category: str = "All", status: str = "All") -> List[dict]:
    return get_cloud_repository().list_hazards(category=category, status=status)


def cloud_save_hazard_photo(photo_bytes: bytes, original_name: str) -> str:
    """Sanitize and store a hazard photo in S3-compatible object storage."""
    s3 = get_cloud_s3_storage()
    if s3 is None:
        raise StorageValidationError(
            "Persistent object storage (S3) is not configured. "
            "Configure S3_BUCKET, S3_ACCESS_KEY_ID, and S3_SECRET_ACCESS_KEY in Streamlit Secrets, "
            "or submit the report without a photo."
        )
    clean_bytes, _ext = sanitize_hazard_image(photo_bytes, original_name)
    return s3.save_hazard_photo(clean_bytes, original_name)


def cloud_delete_hazard_photo(photo_key: Optional[str]) -> None:
    if not photo_key:
        return
    s3 = get_cloud_s3_storage()
    if s3 is not None:
        try:
            s3.delete_object(photo_key)
        except Exception:
            pass


def cloud_load_hazard_photo_bytes(photo_key: Optional[str]) -> Optional[bytes]:
    if not photo_key:
        return None
    s3 = get_cloud_s3_storage()
    if s3 is None:
        return None
    try:
        return s3.read_hazard_photo(photo_key)
    except Exception:
        return None


def cloud_create_hazard_report(
    hazard_type: str,
    title: str,
    description: str,
    photo_path: Optional[str] = None,
    latitude: Optional[float] = None,
    longitude: Optional[float] = None,
    reported_at: Optional[datetime] = None,
    status: str = HAZARD_STATUS_PENDING,
) -> int:
    created = get_cloud_repository().create(
        hazard_type=hazard_type,
        title=title,
        description=description,
        photo_path=photo_path,
        latitude=latitude,
        longitude=longitude,
        reported_at=reported_at,
        status=status,
    )
    return int(created["id"])


def cloud_update_hazard_status(hazard_id: int, new_status: str) -> bool:
    return bool(get_cloud_repository().update_status(hazard_id, new_status))
